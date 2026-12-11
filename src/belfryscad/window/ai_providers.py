"""Streaming chat clients for the AI pane: one OpenAI-protocol, one
Anthropic. Both translate a shared ChatMessage list to/from their own wire
format and yield the same StreamEvent stream, so callers never branch on
which provider is active.

HTTP is stdlib urllib (matching library_manager.py -- this project has no
`requests` dependency); SSE is read line-by-line off the file-like response.

Each provider's SSE decoding is split into a pure `_parse_*_sse_lines`
generator taking an iterable of already-decoded lines, so the fiddly part
-- accumulating tool-call arguments that arrive as JSON fragments across
many chunks -- is unit-testable with canned text, no network involved.

The two wire formats are different enough that sharing the accumulator
itself would be an abstraction with no payoff; only the *output* is shared:
  OpenAI    delta.tool_calls[] keyed by array index; id/name arrive once,
            function.arguments streams as JSON string fragments; the call
            is complete at finish_reason == "tool_calls".
  Anthropic content_block_start carries a tool_use block's id/name up
            front; only input_json_delta/partial_json fragments accumulate,
            keyed by content-block index, parsed at content_block_stop.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Iterable, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ANTHROPIC_VERSION = "2023-06-01"
MAX_TOKENS = 32768
_TIMEOUT = 120


@dataclass(frozen=True)
class Preset:
    """A known service, so the user picks a name instead of typing a URL.

    `protocol` selects the wire format ("openai" or "anthropic"); every
    non-Anthropic service here speaks the OpenAI protocol. `base_url` is a
    starting value the user can still edit -- "custom" exists precisely for
    anything not listed. `model_hint` is only placeholder text: model IDs
    change far too often to hard-code as defaults.
    """
    id: str
    label: str
    protocol: str
    base_url: str
    model_hint: str
    needs_key: bool = True
    # Distinct from needs_key. Anthropic does not *need* one (the CLI or
    # ANTHROPIC_API_KEY may cover it) but can still use a key; Ollama serves
    # locally with no auth at all, so the field is dead space there.
    accepts_key: bool = True


# Base URLs verified reachable (an auth/validation error rather than a 404).
PRESETS: list[Preset] = [
    Preset("anthropic", "Claude (Anthropic)", "anthropic",
           "https://api.anthropic.com/v1", "e.g. claude-sonnet-5-5, or press Fetch", needs_key=False),
    Preset("openai", "ChatGPT (OpenAI)", "openai",
           "https://api.openai.com/v1", "e.g. gpt-4o"),
    Preset("google", "Gemma / Gemini (Google AI)", "openai",
           "https://generativelanguage.googleapis.com/v1beta/openai",
           "e.g. gemma-3-27b-it"),
    Preset("moonshot", "Kimi (Moonshot)", "openai",
           "https://api.moonshot.ai/v1", "e.g. kimi-k2-0711-preview"),
    Preset("ollama", "Ollama (local)", "openai",
           "http://localhost:11434/v1", "a model with the 'tools' capability",
           needs_key=False, accepts_key=False),
    # CLI-only: Copilot authenticates through the CLI's own GitHub login,
    # so there is no base URL or key for it. protocol is nominal -- the
    # chat pane routes on the id before it ever looks at the protocol.
    Preset("copilot", "GitHub Copilot (CLI)", "openai",
           "", "use 'auto' to let Copilot pick",
           needs_key=False, accepts_key=False),
    Preset("custom", "Custom (OpenAI-protocol)", "openai",
           "", "any model the server offers"),
]

PRESETS_BY_ID = {p.id: p for p in PRESETS}


def preset_for(preset_id: str) -> Preset:
    return PRESETS_BY_ID.get(preset_id, PRESETS_BY_ID["openai"])


# Per-preset settings keys. Kept here (not in preferences.py) so the chat
# pane and the Preferences dialog can't drift apart on where a value lives.
def model_key(preset_id: str) -> str:
    return f"ai/model/{preset_id}"


def base_url_key(preset_id: str) -> str:
    return f"ai/baseUrl/{preset_id}"


def list_model_capabilities(base_url: str) -> dict[str, set[str]]:
    """{model id: capabilities} from an Ollama server's native /api/tags.

    The OpenAI-protocol /models endpoint reports ids only, so this is the
    one place capability data is actually available -- and it matters:
    a model without "tools" fails the whole request, since the chat pane
    always sends tools. Returns {} for any server that isn't Ollama.
    """
    root = _normalize_openai_base(base_url)
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    try:
        with urlopen(Request(root + "/api/tags"), timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:      # noqa: BLE001 -- not Ollama, or not reachable
        return {}
    caps = {}
    for m in data.get("models", []):
        name = m.get("name") or m.get("model")
        if name:
            caps[name] = set(m.get("capabilities") or [])
    return caps


def list_models(base_url: str, api_key: str = "") -> list[str]:
    """Model IDs from an OpenAI-protocol server's /models endpoint, for the
    Preferences model dropdown. Raises on failure -- the caller reports it
    and leaves the field free-text, since not every server implements this
    (Anthropic doesn't use this protocol at all)."""
    url = _normalize_openai_base(base_url) + "/models"
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, headers=headers)
    with urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
    return sorted(ids)


# In-memory cache of fetched (label, model_id) entries per preset id so the
# AI chat pane's model selector and Preferences → AI stay in sync without
# redundant /models fetches.
_CACHED_MODELS: dict[str, list[tuple[str, str]]] = {}


def get_cached_models(preset_id: str) -> list[tuple[str, str]]:
    return list(_CACHED_MODELS.get(preset_id, ()))


def set_cached_models(preset_id: str, items: list[tuple[str, str]]) -> None:
    _CACHED_MODELS[preset_id] = list(items)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    # Opaque provider metadata on tool calls (e.g. Gemini 4's
    # extra_content.google.thought_signature) that must be echoed back.
    extra_content: dict | None = None
    # Non-empty when streamed JSON arguments were malformed or truncated at
    # max_tokens, so the caller can report it clearly instead of running `{}`.
    parse_error: str = ""


@dataclass
class ChatMessage:
    role: str                                   # "user" | "assistant" | "tool"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None             # set when role == "tool"
    tool_name: str | None = None                # OpenAI wants this on tool results
    # (base64, mime) images carried by a user message. Tool results can't
    # hold images in the OpenAI protocol, so a viewport grab is delivered
    # as a follow-up user message instead -- see ai_chat's worker.
    images: list[tuple[str, str]] = field(default_factory=list)
    # Chain-of-thought streamed in delta.reasoning_content / delta.reasoning
    # by reasoning models (DeepSeek, GLM, Kimi, etc.). Preserved across turns
    # so KV-cache prefixes and multi-step tool reasoning stay intact.
    reasoning: str = ""
    # OpenRouter's normalized cross-provider reasoning array (Gemini/Claude/GPT-6).
    reasoning_details: list[dict] = field(default_factory=list)
    # Anthropic native thinking / redacted_thinking blocks (with signature).
    thinking_blocks: list[dict] = field(default_factory=list)
    # True for synthetic user messages created to deliver tool-returned images
    # (OpenAI/Anthropic chat APIs don't allow images inside tool results).
    synthetic: bool = False


@dataclass
class StreamEvent:
    kind: str                                   # "text_delta"|"reasoning_delta"|"reasoning_details"|"thinking_block"|"tool_calls"|"usage"|"done"|"error"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    error: str | None = None
    usage: dict | None = None
    data: object = None


def estimate_context_tokens(
    messages: list[ChatMessage],
    system: str = "",
    tools: list[dict] | None = None,
) -> int:
    """Rough token estimate (~4 chars/token, ~1k tokens/image) for live
    context-usage display before or without server-reported `usage`."""
    chars = len(system)
    if tools:
        # Exclude non-wire keys such as `handler` (Python callables).
        chars += len(json.dumps([
            {k: v for k, v in t.items() if k != "handler"}
            for t in tools
        ], default=str))
    images = 0
    for m in messages:
        chars += _message_chars(m)
        images += len(m.images)
    return max(1, chars // 4 + images * 1000)


def format_token_count(tokens: int, exact: bool = False) -> str:
    prefix = "" if exact else "~"
    if tokens >= 1000:
        return f"{prefix}{tokens / 1000:.1f}k tok"
    return f"{prefix}{tokens} tok"


# Keep base64 viewport images bounded so HTTP payloads don't grow to tens of
# megabytes over a long visual session. Text and tool outputs are NOT
# silently truncated by default -- modern models handle large contexts
# natively, and blind mid-turn truncation causes hallucinations.
MAX_CONTEXT_IMAGES = 8
_OLD_TOOL_STUB = "[earlier tool output omitted to save context — re-read if needed]"
_OLD_IMAGE_STUB = "[earlier image omitted to save context]"


def _message_chars(m: ChatMessage) -> int:
    total = len(m.text) + len(m.reasoning)
    for c in m.tool_calls:
        total += len(c.name) + len(json.dumps(c.arguments))
    return total


def _is_synthetic_image_msg(messages: list[ChatMessage], idx: int) -> bool:
    m = messages[idx]
    if m.role != "user":
        return False
    if m.synthetic:
        return True
    return bool(m.images and not m.text and idx > 0 and messages[idx - 1].role == "tool")


def _active_turn_start(messages: list[ChatMessage]) -> int:
    """Index of the latest user message that started a turn (not a synthetic
    image-delivery user message immediately following a tool result)."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "user" and not _is_synthetic_image_msg(messages, i):
            return i
    return 0


def trim_messages_for_context(
    messages: list[ChatMessage],
    max_chars: int | None = None,
    max_images: int = MAX_CONTEXT_IMAGES,
) -> list[ChatMessage]:
    """Return a copy of `messages` with old base64 images pruned (beyond
    `max_images`). Text and tool outputs are kept intact unless an explicit
    `max_chars` ceiling is passed."""
    out = [
        ChatMessage(
            role=m.role, text=m.text, tool_calls=list(m.tool_calls),
            tool_call_id=m.tool_call_id, tool_name=m.tool_name,
            images=list(m.images), reasoning=m.reasoning,
            reasoning_details=list(m.reasoning_details),
            thinking_blocks=list(m.thinking_blocks),
            synthetic=m.synthetic,
        )
        for m in messages
    ]

    # Keep images only on the most recent `max_images` image-bearing
    # messages so old viewport captures don't bloat HTTP request payloads.
    img_indices = [i for i, m in enumerate(out) if m.images]
    if len(img_indices) > max_images:
        for i in img_indices[:-max_images]:
            m = out[i]
            m.images = []
            m.text = f"{m.text}\n{_OLD_IMAGE_STUB}".strip() if m.text else _OLD_IMAGE_STUB

    if max_chars is None or sum(_message_chars(m) for m in out) <= max_chars:
        return out

    # 2. Compact tool results from earlier rounds (anything before the most
    # recent assistant tool_calls message).
    last_tc_idx = -1
    for i in range(len(out) - 1, -1, -1):
        if out[i].role == "assistant" and out[i].tool_calls:
            last_tc_idx = i
            break
    for i, m in enumerate(out):
        if sum(_message_chars(x) for x in out) <= max_chars:
            return out
        if m.role == "tool" and (last_tc_idx < 0 or i < last_tc_idx) and len(m.text) > 500:
            m.text = _OLD_TOOL_STUB

    # 3. Drop oldest completed turns before the active turn.
    active_start = _active_turn_start(out)
    while active_start > 0 and sum(_message_chars(x) for x in out) > max_chars:
        # Advance to the next user turn boundary (or active_start).
        next_turn = active_start
        for j in range(1, active_start):
            if out[j].role == "user" and not _is_synthetic_image_msg(out, j):
                next_turn = j
                break
        out = out[next_turn:]
        active_start -= next_turn

    # 4. If even the active turn alone is still over budget, drop reasoning
    # from *earlier* tool rounds first (keeping the most recent tool round's
    # reasoning and outputs completely intact).
    last_tc_idx = -1
    for i in range(len(out) - 1, -1, -1):
        if out[i].role == "assistant" and out[i].tool_calls:
            last_tc_idx = i
            break
    if sum(_message_chars(x) for x in out) > max_chars:
        for i, m in enumerate(out):
            if sum(_message_chars(x) for x in out) <= max_chars:
                break
            if m.role == "assistant" and m.reasoning and (last_tc_idx < 0 or i < last_tc_idx):
                m.reasoning = ""

    # 5. Last resort: trim oversized tool outputs from *earlier* rounds only;
    # never truncate the most recent tool round's results (the model just
    # asked for them).
    if sum(_message_chars(x) for x in out) > max_chars:
        for i, m in enumerate(out):
            if sum(_message_chars(x) for x in out) <= max_chars:
                break
            if m.role == "tool" and (last_tc_idx < 0 or i < last_tc_idx) and len(m.text) > 8_000:
                m.text = (
                    m.text[:8_000]
                    + "\n... [output truncated to fit context budget]"
                )

    return out


COMPACT_SYSTEM_PROMPT = """\
You are compacting a BelfrySCAD CAD design conversation so work can continue \
in a fresh context window without losing important details.

Write a concise, dense engineering handoff in Markdown covering:
1. **Goal & Decisions**: What the user is building, constraints, and any \
explicit decisions or preferences they gave (including `ask_user` answers).
2. **Files & Current State**: Exact `.scad` filenames modified or created, \
key modules/parameters/values, and how the parts fit together.
3. **Findings & Gotchas**: Geometry, visual, or render observations — what \
already works, what failed or was rejected, and any pitfalls discovered.
4. **Next Steps / Open Tweaks**: What remains to be adjusted or verified.

Rules:
- Be concrete and accurate; preserve exact file names, module names, and \
parameter values.
- Do not invent facts or copy entire source files (the assistant can re-read \
open tabs as needed).
- Output only the handoff summary, no preamble or meta-commentary."""


def _truncate_middle(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n… [{omitted} chars omitted] …\n{text[-tail:]}"


def format_messages_for_compaction(
    messages: list[ChatMessage],
    max_tool_chars: int = 2000,
) -> str:
    """Flatten a conversation into a compact plain-text transcript for
    summarization. Strips base64 images and chain-of-thought reasoning so
    even a nearly-full context fits comfortably, and avoids sending tool_use /
    tool_result blocks when calling the model with `tools=[]`."""
    blocks: list[str] = []
    for idx, m in enumerate(messages):
        if _is_synthetic_image_msg(messages, idx):
            if m.images:
                blocks.append(f"[Tool returned {len(m.images)} image(s)]")
            continue
        if m.role == "user":
            text = m.text.strip()
            img_note = f" [{len(m.images)} image(s) attached]" if m.images else ""
            if text or img_note:
                blocks.append(f"USER:{img_note}\n{text}" if text else f"USER:{img_note}")
        elif m.role == "assistant":
            parts: list[str] = []
            if m.text.strip():
                parts.append(m.text.strip())
            for tc in m.tool_calls:
                args = _truncate_middle(json.dumps(tc.arguments, default=str), 400)
                parts.append(f"[called {tc.name}({args})]")
            if parts:
                blocks.append("ASSISTANT:\n" + "\n".join(parts))
        elif m.role == "tool":
            name = m.tool_name or "tool"
            body = _truncate_middle(m.text.strip(), max_tool_chars)
            if body:
                blocks.append(f"TOOL ({name}):\n{body}")
    transcript = "\n\n".join(blocks)
    return (
        "Summarize the following BelfrySCAD conversation into a compact "
        "handoff for continuing the work:\n\n"
        f"{transcript}"
    )


def build_compacted_messages(summary: str) -> list[ChatMessage]:
    """Build a fresh message list from a compaction summary, using a strict
    user -> assistant pair so the next user message alternates cleanly on
    every provider."""
    clean = (summary or "").strip()
    return [
        ChatMessage(
            role="user",
            text=(
                "[Compacted conversation summary — earlier turns were "
                "summarized to free context]\n\n"
                f"{clean}"
            ),
        ),
        ChatMessage(
            role="assistant",
            text=(
                "Understood. I have the summary of our work so far and will "
                "re-read any open tabs before making further edits."
            ),
        ),
    ]


def _decoded_lines(resp) -> Iterator[str]:
    for raw in resp:
        yield raw.decode("utf-8", errors="replace").rstrip("\r\n")


def _finish(acc: dict, truncated: bool = False) -> list[ToolCall]:
    """Turn an accumulator of {index: {id, name, json_parts, extra_content}}
    into ToolCalls, ordered by index. Malformed/truncated JSON records
    `parse_error` so the caller can tell the model its output was cut off
    instead of silently invoking the tool with `{}`."""
    calls = []
    for _idx, slot in sorted(acc.items()):
        raw = "".join(slot["json_parts"]).strip()
        parse_err = ""
        try:
            args = json.loads(raw) if raw else {}
        except json.JSONDecodeError as e:
            args = {}
            parse_err = (
                "truncated at output token limit" if truncated
                else f"invalid JSON ({e.msg})"
            )
        calls.append(ToolCall(
            id=slot["id"],
            name=slot["name"],
            arguments=args,
            extra_content=slot.get("extra_content"),
            parse_error=parse_err,
        ))
    return calls


# --------------------------------------------------------------------------
# OpenAI protocol
# --------------------------------------------------------------------------

def _openai_messages(messages: list[ChatMessage]) -> list[dict]:
    out = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id,
                        "content": m.text})
        elif m.role == "assistant" and m.tool_calls:
            wire_calls = []
            for c in m.tool_calls:
                tc_dict = {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name,
                                 "arguments": json.dumps(c.arguments)},
                }
                if c.extra_content:
                    tc_dict["extra_content"] = c.extra_content
                wire_calls.append(tc_dict)
            msg = {
                "role": "assistant",
                "content": m.text or None,
                "tool_calls": wire_calls,
            }
            if m.reasoning:
                msg["reasoning_content"] = m.reasoning
            if m.reasoning_details:
                msg["reasoning_details"] = m.reasoning_details
            out.append(msg)
        elif m.images:
            content = ([{"type": "text", "text": m.text}] if m.text else []) + [
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}}
                for b64, mime in m.images
            ]
            out.append({"role": m.role, "content": content})
        else:
            msg = {"role": m.role, "content": m.text}
            if m.role == "assistant":
                if m.reasoning:
                    msg["reasoning_content"] = m.reasoning
                if m.reasoning_details:
                    msg["reasoning_details"] = m.reasoning_details
            out.append(msg)
    return out


def _parse_openai_sse_lines(lines: Iterable[str]) -> Iterator[StreamEvent]:
    acc: dict[int, dict] = {}
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        usage = chunk.get("usage")
        if isinstance(usage, dict) and (
            usage.get("total_tokens") or usage.get("prompt_tokens")
        ):
            yield StreamEvent(kind="usage", usage=usage)
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                yield StreamEvent(kind="reasoning_delta", text=reasoning)
            if isinstance(delta.get("reasoning_details"), list) and delta["reasoning_details"]:
                yield StreamEvent(kind="reasoning_details", data=delta["reasoning_details"])
            if delta.get("content"):
                yield StreamEvent(kind="text_delta", text=delta["content"])
            for tc in delta.get("tool_calls") or []:
                slot = acc.setdefault(tc.get("index", 0),
                                      {"id": "", "name": "", "json_parts": [],
                                       "extra_content": None})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("extra_content"):
                    slot["extra_content"] = tc["extra_content"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["json_parts"].append(fn["arguments"])
            finish_reason = choice.get("finish_reason")
            if finish_reason == "tool_calls" and acc:
                yield StreamEvent(kind="tool_calls", tool_calls=_finish(acc))
                acc = {}
            elif finish_reason == "length" and acc:
                yield StreamEvent(kind="tool_calls", tool_calls=_finish(acc, truncated=True))
                acc = {}
    if acc:
        yield StreamEvent(kind="tool_calls", tool_calls=_finish(acc))
    yield StreamEvent(kind="done")


def _normalize_openai_base(base_url: str) -> str:
    """Add the conventional /v1 when the URL is a bare host.

    The OpenAI convention is that the base URL already includes the version
    segment, but a bare "http://localhost:11434" is the natural thing to
    type for a local server, and it fails with an unhelpful router-level
    "404 page not found" rather than anything naming the real problem. A
    URL that already carries a path (/v1, /openai/v1, ...) is left alone.
    """
    url = base_url.strip().rstrip("/")
    path = urlsplit(url).path
    return url if path else url + "/v1"


def stream_openai(base_url: str, api_key: str, model: str,
                  messages: list[ChatMessage], tools: list[dict],
                  system: str = "",
                  cancel: threading.Event | None = None) -> Iterator[StreamEvent]:
    wire = _openai_messages(messages)
    if system:
        wire = [{"role": "system", "content": system}] + wire
    body = {
        "model": model,
        "messages": wire,
        "stream": True,
    }
    if tools:
        body["tools"] = [
            {"type": "function",
             "function": {"name": t["name"], "description": t["description"],
                          "parameters": t["json_schema"]}}
            for t in tools
        ]
    headers = {"Content-Type": "application/json"}
    if api_key:
        # Omitted entirely when unset, rather than sent empty: local
        # OpenAI-protocol servers (Ollama, LM Studio, llama.cpp) need no
        # key, and some reject a malformed Bearer header outright.
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(
        _normalize_openai_base(base_url) + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    yield from _stream_request(req, _parse_openai_sse_lines, cancel)


# --------------------------------------------------------------------------
# Anthropic
# --------------------------------------------------------------------------

def _anthropic_messages(messages: list[ChatMessage]) -> list[dict]:
    """Anthropic wants tool results as a user-role content block, and an
    assistant's tool calls as tool_use blocks alongside any text."""
    out = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": m.tool_call_id,
                 "content": m.text},
            ]})
        elif m.role == "assistant" and (m.tool_calls or m.thinking_blocks):
            blocks = list(m.thinking_blocks)
            if m.text:
                blocks.append({"type": "text", "text": m.text})
            blocks += [{"type": "tool_use", "id": c.id, "name": c.name,
                        "input": c.arguments} for c in m.tool_calls]
            out.append({"role": "assistant", "content": blocks})
        elif m.images:
            blocks = [{"type": "image", "source": {
                "type": "base64", "media_type": mime, "data": b64}}
                for b64, mime in m.images]
            if m.text:
                blocks.append({"type": "text", "text": m.text})
            out.append({"role": m.role, "content": blocks})
        else:
            out.append({"role": m.role, "content": m.text})
    return out


def _parse_anthropic_sse_lines(lines: Iterable[str]) -> Iterator[StreamEvent]:
    acc: dict[int, dict] = {}
    thinking_acc: dict[int, dict] = {}
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        try:
            ev = json.loads(payload)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "content_block_start":
            block = ev.get("content_block") or {}
            btype = block.get("type")
            idx = ev.get("index", 0)
            if btype == "tool_use":
                acc[idx] = {"id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "json_parts": []}
            elif btype == "thinking":
                thinking_acc[idx] = {
                    "type": "thinking",
                    "thinking": block.get("thinking", ""),
                    "signature": block.get("signature", ""),
                }
            elif btype == "redacted_thinking":
                thinking_acc[idx] = {
                    "type": "redacted_thinking",
                    "data": block.get("data", ""),
                }
        elif etype == "content_block_delta":
            delta = ev.get("delta") or {}
            dtype = delta.get("type")
            idx = ev.get("index", 0)
            if dtype == "text_delta" and delta.get("text"):
                yield StreamEvent(kind="text_delta", text=delta["text"])
            elif dtype == "thinking_delta" and delta.get("thinking"):
                slot = thinking_acc.get(idx)
                if slot is not None:
                    slot["thinking"] += delta["thinking"]
                yield StreamEvent(kind="reasoning_delta", text=delta["thinking"])
            elif dtype == "signature_delta" and delta.get("signature"):
                slot = thinking_acc.get(idx)
                if slot is not None:
                    slot["signature"] += delta["signature"]
            elif dtype == "input_json_delta":
                slot = acc.get(idx)
                if slot is not None and delta.get("partial_json"):
                    slot["json_parts"].append(delta["partial_json"])
        elif etype == "content_block_stop":
            idx = ev.get("index", 0)
            tblock = thinking_acc.pop(idx, None)
            if tblock is not None:
                yield StreamEvent(kind="thinking_block", data=tblock)
        elif etype == "message_start":
            usage = (ev.get("message") or {}).get("usage")
            if isinstance(usage, dict) and usage.get("input_tokens"):
                yield StreamEvent(kind="usage", usage=usage)
        elif etype == "message_delta":
            usage = ev.get("usage")
            if isinstance(usage, dict) and usage.get("output_tokens"):
                yield StreamEvent(kind="usage", usage=usage)
            stop_reason = (ev.get("delta") or {}).get("stop_reason")
            if stop_reason == "tool_use" and acc:
                yield StreamEvent(kind="tool_calls", tool_calls=_finish(acc))
                acc = {}
            elif stop_reason == "max_tokens" and acc:
                yield StreamEvent(kind="tool_calls", tool_calls=_finish(acc, truncated=True))
                acc = {}
        elif etype == "error":
            msg = (ev.get("error") or {}).get("message", "unknown error")
            yield StreamEvent(kind="error", error=msg)
            return
    if acc:
        yield StreamEvent(kind="tool_calls", tool_calls=_finish(acc))
    yield StreamEvent(kind="done")


def _mark_anthropic_cache_breakpoint(messages: list[dict]) -> list[dict]:
    """Attach an ephemeral cache_control breakpoint to the last user/tool
    message so multi-round Opus/Sonnet loops get prefix caching."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            content = messages[i].get("content")
            if isinstance(content, str):
                messages[i] = {
                    "role": "user",
                    "content": [{"type": "text", "text": content,
                                 "cache_control": {"type": "ephemeral"}}],
                }
            elif isinstance(content, list) and content:
                blocks = [dict(b) for b in content]
                blocks[-1]["cache_control"] = {"type": "ephemeral"}
                messages[i] = {"role": "user", "content": blocks}
            break
    return messages


def stream_anthropic(base_url: str, api_key: str, model: str,
                     messages: list[ChatMessage], tools: list[dict],
                     system: str = "",
                     cancel: threading.Event | None = None) -> Iterator[StreamEvent]:
    wire_msgs = _mark_anthropic_cache_breakpoint(_anthropic_messages(messages))
    body = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": wire_msgs,
        "stream": True,
    }
    if system:
        body["system"] = [{
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral"},
        }]
    if tools:
        wire_tools = [
            {"name": t["name"], "description": t["description"],
             "input_schema": t["json_schema"]}
            for t in tools
        ]
        wire_tools[-1]["cache_control"] = {"type": "ephemeral"}
        body["tools"] = wire_tools
    req = Request(
        (base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "x-api-key": api_key,
                 "anthropic-version": ANTHROPIC_VERSION},
    )
    yield from _stream_request(req, _parse_anthropic_sse_lines, cancel)


# --------------------------------------------------------------------------

def _http_error_message(e, req, detail: str) -> str:
    """Lead with a plain-language cause where the server's own wording is
    unhelpful, then the raw detail. Both of the substrings matched here are
    how Ollama reports "this model can't do tool calling" -- the second is a
    Jinja traceback from its tool-parser generation, which names nothing a
    user could act on."""
    if ("does not support tools" in detail
            or "generate parser for this template" in detail):
        return ("This model can't do tool calling, which the chat pane needs "
                "in order to read your scripts and propose edits. Choose a "
                "model that advertises the \"tools\" capability — for Ollama, "
                "`ollama show <model>` lists it.\n\n"
                f"Server said: HTTP {e.code}: {detail[:300]}")
    msg = f"HTTP {e.code}: {detail[:500]}"
    if e.code == 404:
        msg += (f"\n(Requested {req.full_url} — check the Base URL in "
                f"Preferences → AI.)")
    if e.code in (401, 403):
        msg += "\n(Check the API key in Preferences → AI.)"
    return msg


def _stream_request(req, parser, cancel: threading.Event | None) -> Iterator[StreamEvent]:
    """Shared transport: run `req`, feed its decoded lines through `parser`,
    and turn network/HTTP failures into an error StreamEvent rather than an
    exception (the worker thread has nowhere useful to raise to)."""
    try:
        with urlopen(req, timeout=_TIMEOUT) as resp:
            for event in parser(_cancellable(_decoded_lines(resp), cancel)):
                yield event
    except HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        yield StreamEvent(kind="error", error=_http_error_message(e, req, detail))
    except URLError as e:
        yield StreamEvent(kind="error", error=f"Connection failed: {e.reason}")
    except Exception as e:  # noqa: BLE001 -- surfaced in the chat pane
        yield StreamEvent(kind="error", error=str(e))


def _cancellable(lines: Iterable[str], cancel: threading.Event | None) -> Iterator[str]:
    for line in lines:
        if cancel is not None and cancel.is_set():
            return
        yield line


PROVIDERS = {"openai": stream_openai, "anthropic": stream_anthropic}
