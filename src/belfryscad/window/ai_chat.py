"""The AI chat dock pane: transcript, input box, and the review queue for
changes the model proposes.

Threading follows library_manager.py's worker pattern -- one _AIWorker per
user turn, moved to its own QThread, reporting back only through signals.
The worker runs the whole agentic loop (stream, run any tool calls, feed
results back, repeat) without touching a Qt widget: it operates on the
frozen AIToolContext snapshot MainWindow builds on the GUI thread before
each turn (see ai_tools' module docstring).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from html import escape

from PySide6.QtCore import QObject, QThread, QTimer, QUrl, Qt, Signal, Slot
from belfryscad.settings import app_settings
from PySide6.QtGui import QColor, QDesktopServices, QFont, QKeyEvent, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel,
    QPlainTextEdit, QPushButton, QSizePolicy, QTabWidget, QTextBrowser,
    QVBoxLayout, QWidget,
)

from belfryscad.window.ai_providers import (
    COMPACT_SYSTEM_PROMPT, PRESETS, PROVIDERS, ChatMessage, ToolCall,
    base_url_key, build_compacted_messages, estimate_context_tokens,
    format_messages_for_compaction, format_token_count, get_cached_models,
    list_model_capabilities, list_models, model_key, preset_for,
    set_cached_models, trim_messages_for_context,
)
from belfryscad.window.ai_setup import list_anthropic_models
from belfryscad.window.ai_cli import ClaudeCliSession, find_claude_cli
from belfryscad.window.ai_copilot_cli import CopilotCliSession, find_copilot_cli
from belfryscad.window.ai_log import AISessionLogger
from belfryscad.window.ai_mcp import McpToolServer
from belfryscad.window.ai_sandbox import (
    MINIMAL_SYSTEM_PROMPT, MINIMAL_TOOLS, PythonScratchpad,
    build_minimal_system_prompt,
)
from belfryscad.window.ai_secrets import get_api_key
from belfryscad.window.ai_tools import (
    MODE_ACCEPT, MODE_AUTO, MODE_LABELS, MODE_MANUAL, MODE_PLAN, MODES,
    TRIGGER_RENDER,
    SYSTEM_PROMPT, TOOLS, AIToolContext, Followup, HistoryTracker, Proposal,
    SteerChannel, ToolImage, TurnSnapshot, run_tool,
)
from belfryscad.window.console import ConsoleWidget


def escape_md(text: str) -> str:
    """Neutralise Markdown in our own status lines (file names can contain
    underscores and asterisks). Model output is deliberately NOT escaped --
    rendering its Markdown is the point."""
    out = []
    for ch in text:
        out.append("\\" + ch if ch in "\\`*_{}[]()#+-.!" else ch)
    return "".join(out)


@dataclass
class _ThinkingTrace:
    """One reasoning round shown inline in the transcript as a collapsible row."""
    text: str = ""
    started_at: float = 0.0
    duration_s: int | None = None
    expanded: bool = False


def format_thinking_markdown(trace_id: str, trace: _ThinkingTrace) -> str:
    """Render a thinking trace as a clickable Markdown link (with arrow) and,
    when expanded, an escaped blockquote of the reasoning text."""
    arrow = "▾" if trace.expanded else "▸"
    if trace.duration_s is None:
        label = "Thinking…"
    else:
        unit = "second" if trace.duration_s == 1 else "seconds"
        label = f"Thought for {trace.duration_s} {unit}"
    header = f"[{arrow} {label}](thinking://{trace_id})"
    if not trace.expanded:
        return header
    body = trace.text.strip()
    if not body:
        return f"{header}\n\n> *(thinking…)*"
    quoted = "\n".join(
        f"> {escape_md(line)}" if line.strip() else ">"
        for line in body.splitlines()
    )
    return f"{header}\n\n{quoted}"

# What to show in the activity line while each tool runs -- the raw tool
# name is an implementation detail the user shouldn't have to read.
_TOOL_ACTIVITY = {
    "list_library_files": "Looking through your libraries",
    "read_library_file": "Reading a library file",
    "search_library": "Searching your libraries",
    "list_project_files": "Looking through your project",
    "read_project_file": "Reading a project file",
    "read_profile": "Reading the profile",
    "debug_start": "Starting the debugger",
    "debug_resume": "Stepping through the script",
    "debug_state": "Checking the debugger",
    "debug_stop": "Stopping the debugger",
    "evaluate_expression": "Evaluating an expression",
    "check_geometry": "Checking the geometry",
    "list_open_scripts": "Checking your open scripts",
    "read_open_script": "Reading your script",
    "propose_script_edit": "Preparing an edit",
    "propose_script_replace": "Preparing an edit",
    "list_parameters": "Reading the parameters",
    "propose_parameter_change": "Preparing a parameter change",
    "propose_new_script": "Preparing a new script",
    "view_viewport": "Looking at the model",
    "describe_geometry": "Measuring the geometry",
    "read_console": "Reading the console",
    "render": "Rendering",
    "schedule_followup": "Scheduling a follow-up",
    "ask_user": "Asking you a question",
    "run_python": "Running Python",
}

# A model can schedule itself, so cap how many turns can chain
# without the user saying anything -- an unattended loop against a
# paid API is the failure mode worth designing against. Reset by
# any message the user types.
_MAX_CHAINED_FOLLOWUPS = 5

# A render-triggered follow-up that never sees a render would sit
# there forever; give up rather than leave a zombie in the bar.
_RENDER_WAIT_TIMEOUT = 900

# Once the render lands, still pause before firing: it gives the viewport a
# moment to settle and, more importantly, leaves a visible window in which
# the user can cancel rather than the next turn starting the instant a
# render finishes.
_RENDER_SETTLE_DELAY = 5


def _build_turn_meter(ctx: AIToolContext, mode: str,
                      context_tokens: int = 0, exact: bool = False) -> str:
    """Compact one-line live environment meter prepended to each user turn."""
    tabs = ctx.open_tabs or []
    cur = next((t for t in tabs if t.active), tabs[0] if tabs else None)
    if tabs:
        shown = list(tabs[:4])
        if cur is not None and cur not in shown:
            shown = [cur, *tabs[:3]]
        tab_bits = ", ".join(
            f"#{t.id} {t.name}"
            + (" [active]" if t is cur else "")
            + f" ({len(t.text.splitlines())}L"
            + (", unsaved)" if t.modified else ")")
            for t in shown
        )
        if len(tabs) > len(shown):
            tab_bits += f", +{len(tabs) - len(shown)} more"
    else:
        tab_bits = "none"
    if ctx.render_error:
        render_state = "FAILED"
    elif ctx.geometry_summary:
        render_state = "OK"
    else:
        render_state = "none"
    parts = []
    if cur is not None:
        parts.append(f"active: #{cur.id} {cur.name}")
        if cur.overrides:
            ov_bits = ", ".join(f"{k}={v!r}" for k, v in list(cur.overrides.items())[:6])
            if len(cur.overrides) > 6:
                ov_bits += f", +{len(cur.overrides) - 6} more"
            parts.append(f"customizer overrides: {ov_bits}")
    parts.extend([
        f"tabs: {tab_bits}",
        f"render: {render_state}",
        f"mode: {MODE_LABELS.get(mode, mode)}",
    ])
    if context_tokens > 0:
        parts.append(f"context: {format_token_count(context_tokens, exact=exact)}")
    return "[BelfrySCAD | " + " | ".join(parts) + "]"


def _clean_tool_description(arguments: dict | None) -> str:
    if not arguments:
        return ""
    desc = " ".join(str(arguments.get("description") or "").split())
    if len(desc) > 60:
        desc = desc[:57] + "…"
    return desc


def _format_tool_call_note(name: str, arguments: dict | None) -> str:
    """Compact one-line summary of a tool call for the transcript log."""
    if name == "run_python":
        desc = _clean_tool_description(arguments)
        if desc:
            return f"python: {desc}"
        code = (arguments or {}).get("code")
        if isinstance(code, str):
            n_lines = sum(1 for ln in code.splitlines() if ln.strip()) or len(code.splitlines())
        else:
            n_lines = 0
        unit = "line" if n_lines == 1 else "lines"
        return f"python: {n_lines} {unit}"
    if not arguments:
        return f"{name}()"
    parts = []
    for k, v in arguments.items():
        if isinstance(v, str):
            val = v.replace("\n", " ")
            if len(val) > 32:
                val = val[:32] + "…"
            parts.append(f"{k}={val!r}")
        else:
            s = repr(v)
            if len(s) > 32:
                s = s[:32] + "…"
            parts.append(f"{k}={s}")
        if len(parts) >= 4:
            if len(arguments) > 4:
                parts.append("…")
            break
    return f"{name}({', '.join(parts)})"


class _ProposalGate:
    """Blocks _AIWorker in Manual mode until every proposal queued in the
    current tool round has been accepted or rejected (or canceled)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._pending: set[int] = set()
        self._outcomes: dict[int, str] = {}

    def track(self, proposal: Proposal):
        with self._cond:
            self._pending.add(id(proposal))

    def resolve(self, proposal: Proposal, choice: str):
        with self._cond:
            pid = id(proposal)
            self._outcomes[pid] = choice
            self._pending.discard(pid)
            if not self._pending:
                self._cond.notify_all()

    def wake(self):
        with self._cond:
            self._cond.notify_all()

    def wait_all(self, cancel: threading.Event) -> dict[int, str]:
        with self._cond:
            while self._pending and not cancel.is_set():
                self._cond.wait(timeout=0.1)
            return dict(self._outcomes)


class _AIWorker(QObject):
    """Runs one user turn -- including as many tool round trips as the model
    asks for -- on a background thread."""

    text_delta = Signal(str)
    reasoning_delta = Signal(str)
    context_updated = Signal(int, bool)  # (tokens, exact)
    thinking = Signal()              # waiting on the model, nothing to show yet
    waiting_for_review = Signal(bool)    # paused waiting for user Accept/Reject
    tool_started = Signal(str, str, str)  # (tool name, compact call summary, description)
    steer_consumed = Signal(str)          # shown text of a steered message injected mid-turn
    proposal_ready = Signal(object)  # Proposal
    followup_ready = Signal(object)  # Followup, or None to cancel
    errored = Signal(str)
    done = Signal()

    def __init__(self, provider: str, base_url: str, api_key: str, model: str,
                 messages: list[ChatMessage], ctx: AIToolContext,
                 cancel: threading.Event, cli_session=None, user_text: str = "",
                 images: "list[tuple[str, str]] | None" = None,
                 logger: AISessionLogger | None = None,
                 proposal_gate: _ProposalGate | None = None,
                 scratchpad: PythonScratchpad | None = None,
                 system_prompt: str = MINIMAL_SYSTEM_PROMPT,
                 steer_channel: SteerChannel | None = None):
        super().__init__()
        self._provider = provider
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._messages = list(messages)
        self._ctx = ctx
        self._cancel = cancel
        # When set, talk to the claude CLI coprocess instead of an HTTP
        # provider; it keeps its own conversation state, so only this
        # turn's text is sent.
        self._cli_session = cli_session
        self._user_text = user_text
        # Only the CLI transports need these separately; the HTTP path reads
        # them off the ChatMessage it was handed.
        self._images = list(images or [])
        self._logger = logger
        self._proposal_gate = proposal_gate
        self._scratchpad = scratchpad or PythonScratchpad()
        self._system_prompt = system_prompt
        self._steer_channel = steer_channel
        self._final_assistant_text = ""
        self._final_assistant_reasoning = ""
        self._final_assistant_reasoning_details: list[dict] = []
        self._final_assistant_thinking_blocks: list[dict] = []

    def final_messages(self) -> list[ChatMessage]:
        """Full turn history (including tool calls, results, and preserved
        reasoning/signatures) so KV-cache prefixes and reasoning continuity
        stay intact across turns."""
        out = [
            ChatMessage(
                role=m.role, text=m.text, tool_calls=list(m.tool_calls),
                tool_call_id=m.tool_call_id, tool_name=m.tool_name,
                images=list(m.images), reasoning=m.reasoning,
                reasoning_details=list(m.reasoning_details),
                thinking_blocks=list(m.thinking_blocks),
                synthetic=m.synthetic,
            )
            for m in self._messages
        ]
        if (self._final_assistant_text or self._final_assistant_reasoning
                or self._final_assistant_reasoning_details
                or self._final_assistant_thinking_blocks):
            out.append(ChatMessage(
                role="assistant",
                text=self._final_assistant_text,
                reasoning=self._final_assistant_reasoning,
                reasoning_details=list(self._final_assistant_reasoning_details),
                thinking_blocks=list(self._final_assistant_thinking_blocks),
            ))
        return out

    @Slot()
    def run(self):
        try:
            self._run_loop()
        except Exception as e:  # noqa: BLE001 -- last resort; surfaced in the pane
            self.errored.emit(str(e))
        finally:
            self.done.emit()

    def _run_loop(self):
        if self._cli_session is not None:
            self._run_cli_turn()
            return
        stream = PROVIDERS[self._provider]
        _round = 0
        while not self._cancel.is_set():
            assistant_text = ""
            assistant_reasoning = ""
            assistant_reasoning_details: list[dict] = []
            assistant_thinking_blocks: list[dict] = []
            pending: list[ToolCall] = []
            self.thinking.emit()
            wire_messages = trim_messages_for_context(self._messages)
            base_tokens = estimate_context_tokens(
                wire_messages, self._system_prompt, MINIMAL_TOOLS)
            self.context_updated.emit(base_tokens, False)
            streamed_chars = 0
            last_reported_chars = 0
            anth_input_tokens = 0
            round_usage: dict | None = None
            for ev in stream(self._base_url, self._api_key, self._model,
                             wire_messages, MINIMAL_TOOLS, self._system_prompt,
                             self._cancel):
                if self._cancel.is_set():
                    return
                if ev.kind == "text_delta":
                    assistant_text += ev.text
                    streamed_chars += len(ev.text)
                    self.text_delta.emit(ev.text)
                    if streamed_chars - last_reported_chars >= 200:
                        last_reported_chars = streamed_chars
                        self.context_updated.emit(base_tokens + streamed_chars // 4, False)
                elif ev.kind == "reasoning_delta":
                    assistant_reasoning += ev.text
                    streamed_chars += len(ev.text)
                    self.reasoning_delta.emit(ev.text)
                    if streamed_chars - last_reported_chars >= 200:
                        last_reported_chars = streamed_chars
                        self.context_updated.emit(base_tokens + streamed_chars // 4, False)
                elif ev.kind == "reasoning_details" and isinstance(ev.data, list):
                    assistant_reasoning_details.extend(ev.data)
                elif ev.kind == "thinking_block" and isinstance(ev.data, dict):
                    assistant_thinking_blocks.append(ev.data)
                elif ev.kind == "usage" and ev.usage:
                    round_usage = ev.usage
                    u = ev.usage
                    if u.get("total_tokens"):
                        self.context_updated.emit(int(u["total_tokens"]), True)
                    elif u.get("prompt_tokens"):
                        total = int(u["prompt_tokens"]) + int(u.get("completion_tokens") or 0)
                        self.context_updated.emit(total, True)
                    elif u.get("input_tokens"):
                        anth_input_tokens = int(u["input_tokens"])
                        self.context_updated.emit(anth_input_tokens, True)
                    elif u.get("output_tokens") and anth_input_tokens:
                        self.context_updated.emit(anth_input_tokens + int(u["output_tokens"]), True)
                elif ev.kind == "tool_calls":
                    pending.extend(ev.tool_calls)
                elif ev.kind == "error":
                    self.errored.emit(ev.error or "unknown error")
                    return

            if self._logger is not None:
                self._logger.log(
                    "assistant_round",
                    round=_round,
                    text=assistant_text,
                    reasoning=assistant_reasoning,
                    tool_calls=[{"id": c.id, "name": c.name, "arguments": c.arguments}
                                for c in pending],
                    usage=round_usage,
                    estimated_tokens=base_tokens + streamed_chars // 4,
                )

            if not pending:
                self._final_assistant_text = assistant_text
                self._final_assistant_reasoning = assistant_reasoning
                self._final_assistant_reasoning_details = assistant_reasoning_details
                self._final_assistant_thinking_blocks = assistant_thinking_blocks
                return

            self._messages.append(ChatMessage(
                role="assistant", text=assistant_text,
                reasoning=assistant_reasoning,
                reasoning_details=assistant_reasoning_details,
                thinking_blocks=assistant_thinking_blocks,
                tool_calls=pending))
            # Neither chat protocol allows images inside a tool result, AND
            # OpenAI requires all role="tool" messages for an assistant turn
            # to be contiguous before any following role="user" message.
            # Collect images across the round and attach them together once
            # every tool call in this round has been answered.
            pending_images: list[tuple[str, str, str]] = []
            round_proposals: list[tuple[Proposal, ChatMessage, bool]] = []
            orig_on_proposal = self._ctx.on_proposal
            for call in pending:
                if self._cancel.is_set():
                    return
                summary = _format_tool_call_note(call.name, call.arguments)
                desc = _clean_tool_description(call.arguments) if call.name == "run_python" else ""
                self.tool_started.emit(call.name, summary, desc)
                if self._logger is not None:
                    self._logger.log("tool_call", name=call.name,
                                     call_id=call.id, arguments=call.arguments)
                if call.parse_error:
                    err_text = (
                        f"Error: tool call arguments for {call.name} could not "
                        f"be parsed ({call.parse_error}). Split the step into "
                        f"smaller pieces and retry."
                    )
                    if self._logger is not None:
                        self._logger.log_tool_result(call.name, call.id, err_text)
                    self._messages.append(ChatMessage(
                        role="tool", text=err_text,
                        tool_call_id=call.id, tool_name=call.name))
                    continue

                call_proposals: list[Proposal] = []
                if self._ctx.mode == MODE_MANUAL and self._proposal_gate is not None:
                    def _track_and_forward(prop: Proposal, _orig=orig_on_proposal,
                                           _bag=call_proposals):
                        self._proposal_gate.track(prop)
                        _bag.append(prop)
                        if _orig is not None:
                            _orig(prop)
                    self._ctx.on_proposal = _track_and_forward
                try:
                    if call.name == "run_python":
                        sp_res = self._scratchpad.run(
                            str((call.arguments or {}).get("code") or ""),
                            self._ctx, cancel=self._cancel)
                        result = sp_res
                    else:
                        result = run_tool(self._ctx, call.name, call.arguments)
                finally:
                    self._ctx.on_proposal = orig_on_proposal

                if call.name == "run_python":
                    if self._logger is not None:
                        self._logger.log_tool_result(call.name, call.id, result.text)
                        for img in result.images:
                            self._logger.log_tool_result("cad.view", call.id, img)
                    for img in result.images:
                        pending_images.append((img.caption, img.data_b64, img.mime))
                    tool_msg = ChatMessage(
                        role="tool", text=result.text,
                        tool_call_id=call.id, tool_name=call.name)
                    self._messages.append(tool_msg)
                    for prop in call_proposals:
                        round_proposals.append((prop, tool_msg, True))
                else:
                    if self._logger is not None:
                        self._logger.log_tool_result(call.name, call.id, result)
                    if isinstance(result, ToolImage):
                        idx = len(pending_images) + 1
                        pending_images.append((result.caption, result.data_b64, result.mime))
                        self._messages.append(ChatMessage(
                            role="tool",
                            text=f"{result.caption} (see attached image #{idx} below)",
                            tool_call_id=call.id, tool_name=call.name))
                    else:
                        tool_msg = ChatMessage(
                            role="tool", text=result,
                            tool_call_id=call.id, tool_name=call.name)
                        self._messages.append(tool_msg)
                        for prop in call_proposals:
                            round_proposals.append((prop, tool_msg, False))

            # In Manual mode, pause here until the user accepts or rejects
            # every proposal from this round so the model never keeps working
            # against stale un-accepted edits.
            if round_proposals and self._proposal_gate is not None:
                self.waiting_for_review.emit(True)
                outcomes = self._proposal_gate.wait_all(self._cancel)
                self.waiting_for_review.emit(False)
                if self._cancel.is_set():
                    return
                # Group by tool_msg so a single run_python call that proposed
                # multiple edits gets one clean appended review summary.
                by_msg: dict[int, tuple[ChatMessage, bool, list[str]]] = {}
                for prop, tool_msg, is_py in round_proposals:
                    choice = outcomes.get(id(prop))
                    if self._logger is not None:
                        self._logger.log("proposal_decision",
                                         summary=prop.summary, choice=choice)
                    line = (f"ACCEPTED: {prop.summary}" if choice == "accept"
                            else f"REJECTED: {prop.summary}")
                    slot = by_msg.setdefault(id(tool_msg), (tool_msg, is_py, []))
                    slot[2].append(line)
                for tool_msg, is_py, lines in by_msg.values():
                    if is_py:
                        tool_msg.text += (
                            "\n\n[User review completed:\n"
                            + "\n".join(f"- {ln}" for ln in lines)
                            + "\nAccepted changes are now applied in the live script.]"
                        )
                    elif len(lines) == 1 and lines[0].startswith("ACCEPTED:"):
                        tool_msg.text = (
                            "User ACCEPTED this change. It has been applied "
                            "to the script and a render has started."
                        )
                    else:
                        tool_msg.text = (
                            "User REJECTED this change. It was NOT applied."
                        )
            if pending_images:
                if len(pending_images) == 1:
                    label_text = f"Attached viewport image #1: {pending_images[0][0]}"
                else:
                    lines = ["Attached viewport images (in order):"]
                    for idx, (cap, _b64, _mime) in enumerate(pending_images, start=1):
                        lines.append(f"{idx}. {cap}")
                    label_text = "\n".join(lines)
                self._messages.append(ChatMessage(
                    role="user",
                    text=label_text,
                    images=[(b64, mime) for _cap, b64, mime in pending_images],
                    synthetic=True,
                ))
            if self._steer_channel is not None and not self._cancel.is_set():
                steered = self._steer_channel.pop_steer()
                if steered is not None:
                    s_shown, s_sent, s_imgs = steered
                    self._messages.append(ChatMessage(
                        role="user", text=s_sent, images=s_imgs))
                    if self._logger is not None:
                        self._logger.log(
                            "user_steer", text=s_sent, image_count=len(s_imgs))
                    self.steer_consumed.emit(s_shown)
            _round += 1

    def _run_cli_turn(self):
        """The claude-CLI transport runs its own tool loop (against our MCP
        server), so there's exactly one pass here and no tool dispatch --
        tool_running events are report-only, for the activity line."""
        self.thinking.emit()
        for ev in self._cli_session.send_turn(self._user_text, self._cancel,
                                               images=self._images):
            if self._cancel.is_set():
                return
            if ev.kind == "text_delta":
                self.text_delta.emit(ev.text)
            elif ev.kind == "tool_running":
                self.tool_started.emit(ev.text, f"{ev.text}()", "")
            elif ev.kind == "error":
                self.errored.emit(ev.error or "unknown error")
                return


class _CompactWorker(QObject):
    """Runs a single tool-free summarization call on a background thread to
    compact the conversation history."""

    summary_ready = Signal(str)
    errored = Signal(str)
    done = Signal()

    def __init__(self, provider: str, base_url: str, api_key: str, model: str,
                 transcript_text: str, cancel: threading.Event):
        super().__init__()
        self._provider = provider
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._transcript_text = transcript_text
        self._cancel = cancel

    @Slot()
    def run(self):
        try:
            stream = PROVIDERS[self._provider]
            parts: list[str] = []
            for ev in stream(
                self._base_url, self._api_key, self._model,
                [ChatMessage(role="user", text=self._transcript_text)],
                [],
                COMPACT_SYSTEM_PROMPT,
                self._cancel,
            ):
                if self._cancel.is_set():
                    return
                if ev.kind == "text_delta" and ev.text:
                    parts.append(ev.text)
                elif ev.kind == "error":
                    self.errored.emit(ev.error or "unknown error")
                    return
            if not self._cancel.is_set():
                self.summary_ready.emit("".join(parts).strip())
        except Exception as e:  # noqa: BLE001 -- surfaced in the pane
            self.errored.emit(str(e))
        finally:
            self.done.emit()


def resolve_anthropic_transport() -> tuple[str, str]:
    """How to reach Claude, in the order the user asked for:

    1. ANTHROPIC_API_KEY in the environment -> direct HTTP with that key.
    2. a `claude` CLI on PATH -> coprocess, which carries its own
       subscription auth and needs no key at all.
    3. a key entered in Preferences (the OS keychain) -> direct HTTP.

    Returns (transport, api_key) where transport is "http", "cli" or
    "none"; api_key is empty for "cli".
    """
    env_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_key:
        return "http", env_key
    if find_claude_cli():
        return "cli", ""
    stored = get_api_key("anthropic") or ""
    if stored:
        return "http", stored
    return "none", ""


# Accent colours the added/removed/hunk bands are tinted with, and the text
# drawn on each. Two sets, because one cannot serve both themes: dark green
# on a dark background is unreadable, and light green on a light one is too.
_DIFF_ACCENT = {"add": (0x2E, 0xA0, 0x43), "rem": (0xCF, 0x22, 0x2E),
                "hunk": (0x54, 0xAE, 0xFF)}
_DIFF_LIGHT = {"add": "#0B4A1F", "rem": "#6E0512", "hunk": "#0A3069",
               "head": "#4B535D"}
_DIFF_DARK = {"add": "#B7F0C2", "rem": "#FFC4BD", "hunk": "#CAE4FF",
              "head": "#9AA4AF"}


def _tint(accent, base, alpha):
    """Blend `accent` over `base` ourselves and return a solid colour.

    Qt's rich-text engine drops the alpha in `rgba(...)` backgrounds: what
    was written as a 20% wash rendered as the accent at full strength, so
    the diff was dark text on a saturated band -- around 2:1, whichever
    theme was in use. Blending here keeps the band subtle and, more to the
    point, makes the colour the text is actually drawn against knowable.
    """
    return "#%02X%02X%02X" % tuple(
        round(alpha * a + (1 - alpha) * b) for a, b in zip(accent, base))


def diff_to_html(diff_text: str, base_color=None) -> str:
    """Render a unified diff as colour-coded HTML, legible on `base_color`.

    Order matters: the "---"/"+++" file headers must be matched before the
    single-character "-"/"+" line tests, or they'd render as a giant
    deletion and addition.

    Pass the background the result will be shown on -- the widget's own,
    not the application's, since only the widget knows what it inherited.
    Every combination this produces clears WCAG AA (4.5:1); the worst is
    5.07:1 and most are past 7:1. See scripts/verify_diff_contrast.py.
    """
    if base_color is None:
        app = QApplication.instance()
        base_color = app.palette().base().color() if app else QColor("#FFFFFF")
    base = (base_color.red(), base_color.green(), base_color.blue())
    dark = base_color.lightness() < 128
    fg = _DIFF_DARK if dark else _DIFF_LIGHT
    # A dark theme needs a touch more tint to read as a band at all.
    alpha = 0.25 if dark else 0.18

    def band(kind):
        return (f"color:{fg[kind]};"
                f"background-color:{_tint(_DIFF_ACCENT[kind], base, alpha)};")

    rows = []
    for line in diff_text.splitlines():
        text = escape(line) or "&nbsp;"
        if line.startswith(("---", "+++")):
            style = f"color:{fg['head']};"
        elif line.startswith("@@"):
            style = band("hunk")
        elif line.startswith("+"):
            style = band("add")
        elif line.startswith("-"):
            style = band("rem")
        else:
            style = ""
        rows.append(f'<div style="white-space:pre;{style}">{text}</div>')
    return (f'<div style="font-family:Menlo,monospace;font-size:11pt;">'
            f'{"".join(rows)}</div>')


class DiffReviewDialog(QDialog):
    """Accept/Reject a single proposed change, showing its diff in colour.

    Non-modal on purpose: the worker may still be streaming (and may queue
    further proposals) while this is open, and this project has repeatedly
    hit Qt modality suppressing the main window's shortcuts -- see
    feedback_qt_modal_vs_menubar_shortcuts. Closing the window without
    choosing leaves the proposal pending rather than silently discarding it.
    """

    def __init__(self, proposal: Proposal, parent=None):
        super().__init__(parent)
        self.proposal = proposal
        self.result_choice: str | None = None   # "accept" | "reject" | None
        self.setWindowTitle("Review Proposed Change")
        self.resize(760, 520)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        target = proposal.filename or "script"
        what = {"new_file": "New file", "test_edit": "Test suite"}.get(proposal.kind, "Edit")
        if proposal.kind == "test_edit":
            target = os.path.basename(target)   # the full path is noise in a one-line header
        header = QLabel(f"<b>{escape(proposal.summary)}</b><br>"
                        f"{what} — {escape(target)}")
        header.setWordWrap(True)
        layout.addWidget(header)

        view = QTextBrowser()
        # This widget's own background, not the application's: it is
        # what the diff is actually drawn on.
        view.setHtml(diff_to_html(proposal.diff_text,
                                  view.palette().base().color()))
        view.setLineWrapMode(QTextBrowser.LineWrapMode.NoWrap)
        layout.addWidget(view, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        reject = QPushButton("Reject")
        reject.clicked.connect(self._reject)
        buttons.addWidget(reject)
        accept = QPushButton("Accept")
        accept.setDefault(True)
        accept.clicked.connect(self._accept)
        buttons.addWidget(accept)
        layout.addLayout(buttons)

    def _accept(self):
        self.result_choice = "accept"
        self.close()

    def _reject(self):
        self.result_choice = "reject"
        self.close()


class HistoryRewindDialog(QDialog):
    """Non-modal turn-by-turn diff & rewind viewer for AI edits, manual edits,
    and disk reloads. Lets the user inspect changes per turn (or cumulative
    from baseline), revert files to any prior turn, or rewind both AI
    conversation state and files to that turn."""

    revert_files_requested = Signal(int)     # turn_index
    rewind_all_requested = Signal(int)       # turn_index

    def __init__(self, history: HistoryTracker, parent=None):
        super().__init__(parent)
        self._history = history
        self.setWindowTitle("AI History — Diff & Rewind")
        self.resize(840, 580)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(QLabel("Point in history:"))
        self._turn_combo = QComboBox()
        self._turn_combo.currentIndexChanged.connect(self._render_selected_turn)
        top.addWidget(self._turn_combo, 1)

        self._cumulative = QCheckBox("Compare against initial baseline")
        self._cumulative.toggled.connect(self._render_selected_turn)
        top.addWidget(self._cumulative)
        layout.addLayout(top)

        self._meta_label = QLabel()
        self._meta_label.setWordWrap(True)
        layout.addWidget(self._meta_label)

        self._tabs = QTabWidget()
        self._tab_ids: list[int] = []
        layout.addWidget(self._tabs, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self._revert_btn = QPushButton("Revert Files to Here")
        self._revert_btn.setToolTip(
            "Restore the tracked editor buffers to this snapshot (leaves AI chat intact).")
        self._revert_btn.clicked.connect(self._on_revert_files)
        buttons.addWidget(self._revert_btn)

        self._rewind_btn = QPushButton("Rewind AI && Files to Here")
        self._rewind_btn.setToolTip(
            "Restore the tracked editor buffers AND rewind the AI conversation back to this point.")
        self._rewind_btn.clicked.connect(self._on_rewind_all)
        buttons.addWidget(self._rewind_btn)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

        self.refresh(select_latest=True)

    def _selected_turn_index(self) -> int:
        data = self._turn_combo.currentData()
        return int(data) if data is not None else 0

    def refresh(self, *, select_latest: bool = False):
        turns = self._history.turns()
        if len(turns) <= 1:
            self.close()
            return
        prev_idx = self._selected_turn_index() if self._turn_combo.count() else None
        self._turn_combo.blockSignals(True)
        self._turn_combo.clear()
        for t in turns:
            self._turn_combo.addItem(f"{t.index}. {t.label}", t.index)
        if select_latest or prev_idx is None or prev_idx >= len(turns):
            self._turn_combo.setCurrentIndex(len(turns) - 1)
        else:
            self._turn_combo.setCurrentIndex(prev_idx)
        self._turn_combo.blockSignals(False)
        self._render_selected_turn()

    def _current_tab_id(self) -> int | None:
        idx = self._tabs.currentIndex()
        if 0 <= idx < len(self._tab_ids):
            return self._tab_ids[idx]
        return None

    def _restore_tab_selection(self, prev_tab_id: int | None,
                               preferred_ids: list[int] | None = None):
        if prev_tab_id is not None and prev_tab_id in self._tab_ids:
            self._tabs.setCurrentIndex(self._tab_ids.index(prev_tab_id))
            return
        if preferred_ids:
            for tid in preferred_ids:
                if tid in self._tab_ids:
                    self._tabs.setCurrentIndex(self._tab_ids.index(tid))
                    return
        if self._tab_ids:
            self._tabs.setCurrentIndex(0)

    def _render_selected_turn(self):
        prev_tab_id = self._current_tab_id()
        turn_idx = self._selected_turn_index()
        snap = self._history.snapshot_at(turn_idx)
        self._tabs.clear()
        self._tab_ids.clear()
        if snap is None:
            return
        turns = self._history.turns()
        is_latest = (turn_idx == len(turns) - 1)
        self._revert_btn.setEnabled(not is_latest)
        self._rewind_btn.setEnabled(not is_latest)

        if turn_idx == 0:
            self._meta_label.setText(
                "<b>Initial (pre-AI)</b> — original buffer state before any AI edits. "
                "Choose Revert or Rewind below to restore everything to this baseline."
            )
            for tab_id, (name, text, _opened) in snap.files.items():
                view = QTextBrowser()
                if text is None:
                    view.setPlainText("(This file did not exist before the AI created it.)")
                else:
                    view.setPlainText(text)
                view.setLineWrapMode(QTextBrowser.LineWrapMode.NoWrap)
                self._tabs.addTab(view, name or "script")
                self._tab_ids.append(tab_id)
            self._restore_tab_selection(prev_tab_id)
            return

        cum = self._cumulative.isChecked()
        summaries = "; ".join(snap.summaries) if snap.summaries else ""
        mode_note = "cumulative from Initial" if cum else f"changes from step {turn_idx - 1}"
        self._meta_label.setText(
            f"<b>{escape(snap.label)}</b> ({mode_note})"
            + (f"<br><i>{escape(summaries)}</i>" if summaries else "")
        )

        changed_ids = self._history.files_changed_in_turn(turn_idx, cumulative=cum)
        changed_set = set(changed_ids)
        base_idx = 0 if cum else turn_idx - 1
        base_snap = self._history.snapshot_at(base_idx)
        for tab_id, (name, cur_text, _opened) in snap.files.items():
            prev_text = base_snap.files.get(tab_id, ("", None, False))[1] if base_snap else None
            is_changed = tab_id in changed_set
            view = QTextBrowser()
            if is_changed:
                diff_text = self._history.diff_for(turn_idx, tab_id, cumulative=cum)
                if diff_text:
                    view.setHtml(diff_to_html(diff_text, view.palette().base().color()))
                elif cur_text is None:
                    view.setPlainText("(Tab removed / closed at this point.)")
                else:
                    view.setPlainText("(No textual diff.)")
            else:
                view.setPlainText("(No changes to this file in this comparison.)")
            view.setLineWrapMode(QTextBrowser.LineWrapMode.NoWrap)
            tab_label = name or "script"
            if is_changed:
                if prev_text is None and cur_text is not None:
                    tab_label = f"* {tab_label} (new)"
                elif cur_text is None:
                    tab_label = f"* {tab_label} (removed)"
                else:
                    tab_label = f"* {tab_label}"
            self._tabs.addTab(view, tab_label)
            self._tab_ids.append(tab_id)
        self._restore_tab_selection(prev_tab_id, preferred_ids=changed_ids)

    def _on_revert_files(self):
        self.revert_files_requested.emit(self._selected_turn_index())

    def _on_rewind_all(self):
        self.rewind_all_requested.emit(self._selected_turn_index())


# Text-ish files are inlined into the message rather than attached: no
# provider takes arbitrary bytes, but every one of them reads text. The
# extension decides how the fence is labelled, nothing more.
_TEXT_SUFFIXES = {
    ".scad": "openscad", ".txt": "", ".md": "markdown", ".csv": "csv",
    ".json": "json", ".log": "", ".py": "python", ".yaml": "yaml",
    ".yml": "yaml", ".toml": "toml", ".ini": "", ".cfg": "", ".sh": "bash",
    ".dat": "", ".xml": "xml", ".html": "html", ".css": "css", ".js": "javascript",
}
# A dropped file bigger than this is truncated rather than sent whole: a
# multi-megabyte log would swallow the context window and the answer with it.
_TEXT_MAX_CHARS = 60_000

# What a dropped or pasted image is re-encoded to. Anthropic resizes
# anything larger than this anyway, and an unscaled phone photo is several
# megabytes of request for no extra detail.
_IMAGE_MAX_EDGE = 1568


def _encode_image(img) -> "tuple[str, str] | None":
    """QImage -> (base64 png, mime), scaled down if oversized."""
    import base64
    from PySide6.QtCore import QBuffer
    if img.isNull():
        return None
    if max(img.width(), img.height()) > _IMAGE_MAX_EDGE:
        img = img.scaled(_IMAGE_MAX_EDGE, _IMAGE_MAX_EDGE,
                         Qt.AspectRatioMode.KeepAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
    # QBuffer() with no argument, using its own internal QByteArray. Passing
    # one in -- QBuffer(QByteArray()) -- hands it a temporary that Python
    # frees the moment the call returns, and the buffer then writes into
    # freed memory. That segfaults, though not reliably enough to notice by
    # hand: it survived every isolated try and only fell over in the test.
    buf = QBuffer()
    buf.open(QBuffer.OpenModeFlag.WriteOnly)
    if not img.save(buf, "PNG"):
        return None
    return base64.b64encode(buf.data().data()).decode("ascii"), "image/png"


class _ChatInput(QPlainTextEdit):
    """Chat entry box: Return sends, Shift+Return inserts a newline.

    Also takes images, by drop or paste. Without this the default handling
    inserts a file:// URL, which reads like an attachment and is nothing of
    the sort -- the model cannot open it.
    """

    images_added = Signal(list)   # [(name, b64, mime)]
    text_added = Signal(list)     # [(name, language, text)]

    def __init__(self, on_send, on_escape=None, parent=None):
        super().__init__(parent)
        self._on_send = on_send
        self._on_escape = on_escape
        self.setAcceptDrops(True)

    def _harvest(self, mime):
        """(images, texts) found in `mime`.

        images: (name, b64, mime-type)   texts: (name, language, content)
        """
        from PySide6.QtGui import QImage
        images, texts = [], []
        if mime.hasImage():
            # A drag straight from a browser or screenshot tool: pixels, no
            # file behind them.
            enc = _encode_image(QImage(mime.imageData()))
            if enc:
                images.append(("pasted image", *enc))
        for url in (mime.urls() if mime.hasUrls() else []):
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            img = QImage(str(path))
            if not img.isNull():
                enc = _encode_image(img)
                if enc:
                    images.append((path.name, *enc))
                continue
            lang = _TEXT_SUFFIXES.get(path.suffix.lower())
            if lang is None:
                continue        # binary, or unknown: left for the caller to report
            try:
                body = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if len(body) > _TEXT_MAX_CHARS:
                body = body[:_TEXT_MAX_CHARS] + "\n… (truncated)"
            texts.append((path.name, lang, body))
        return images, texts

    def dragEnterEvent(self, event):
        md = event.mimeData()
        if md.hasImage() or (md.hasUrls() and any(u.isLocalFile() for u in md.urls())):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        md = event.mimeData()
        if md.hasImage() or (md.hasUrls() and any(u.isLocalFile() for u in md.urls())):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def _take(self, mime) -> bool:
        images, texts = self._harvest(mime)
        if images:
            self.images_added.emit(images)
        if texts:
            self.text_added.emit(texts)
        return bool(images or texts)

    def dropEvent(self, event):
        if self._take(event.mimeData()):
            event.acceptProposedAction()
            return
        # Nothing we can send. Falls through to the default, which drops the
        # path in as text -- still the most useful thing to do with a file
        # the model cannot read.
        super().dropEvent(event)

    def insertFromMimeData(self, source):
        if not self._take(source):
            super().insertFromMimeData(source)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._on_escape is not None:
            if self._on_escape():
                return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                # Fall through to the default newline insertion, but strip
                # the modifier: QPlainTextEdit ignores Shift+Return.
                event = QKeyEvent(event.type(), event.key(),
                                  Qt.KeyboardModifier.NoModifier, "\n")
            else:
                self._on_send()
                return
        super().keyPressEvent(event)


class AIChatPane(QWidget):
    """Chat transcript + input + the pending-proposal review bar.

    MainWindow owns the actual applying of an accepted proposal (this pane
    has no access to editor tabs); it just surfaces the decision.
    """

    # Set by --ai-echo: called with (kind, text) for each turn event, so a
    # headless-ish run can watch the conversation on stdout. kind is one of
    # user / tool / assistant / error / proposal.
    echo = None

    proposal_accepted = Signal(object)   # Proposal
    proposal_rejected = Signal(object)
    # Emitted when the user reverts/rewinds files to a TurnSnapshot.
    restore_snapshot_requested = Signal(object)  # TurnSnapshot
    # Emitted when the user sends a message; MainWindow answers by building a
    # fresh AIToolContext on the GUI thread and calling start_turn().
    send_requested = Signal(str)
    # Emitted when an AI turn starts (True) or finishes (False), so the main
    # viewport can show a clear working indicator even when this dock is hidden.
    busy_changed = Signal(bool)
    # Internal signal: background model list fetch finished (gen, preset_id, items).
    _models_loaded = Signal(int, str, list)

    # Set by MainWindow: (tab_id: int) -> (filename, live_text) or None.
    tab_state_provider = None
    # Optional callable () -> bool checked before sending a user message.
    before_send_check = None

    def __init__(self, parent=None):
        super().__init__(parent)
        self._messages: list[ChatMessage] = []
        self._entries: list[tuple[str, str]] = []
        self._thinking_traces: dict[str, _ThinkingTrace] = {}
        self._next_thinking_id = 0
        self._active_thinking_id: str | None = None
        self._round_thinking_started_at = 0.0
        self._thinking_dirty = False
        self._pending: list[Proposal] = []
        self._history = HistoryTracker()
        self._reloaded_tabs: set[int] = set()
        self._pending_system_reminders: list[str] = []
        self._history_dialog: HistoryRewindDialog | None = None
        self._thread: QThread | None = None
        self._worker: _AIWorker | None = None
        self._compact_worker: _CompactWorker | None = None
        self._compact_before_tokens = 0
        self._compact_before_exact = False
        self._cancel = threading.Event()
        self._streaming = False
        self._context_tokens = 0
        self._context_exact = False
        self._current_tool_desc = ""
        self._steer = SteerChannel()
        self._active_turn_rewind: dict | None = None
        self._quick_rewind: dict | None = None
        self._last_turn_canceled = False
        # An ask_user answer that arrived while a turn was still running.
        self._pending_user_text = ""
        # Images attached to the message being sent, handed to start_turn.
        self._pending_images: list[tuple[str, str]] = []
        self._inline_open = False
        self._reply_text = ""
        self._awaiting_first_token = False
        self._review_dialog: DiffReviewDialog | None = None
        self._followup: Followup | None = None
        self._followup_due = 0.0
        self._followup_chain = 0
        self._followup_released = False
        # When the last render finished, and when the current turn began.
        # A render-triggered follow-up compares the two: see _on_followup.
        self._last_render_at = 0.0
        self._last_proposal_at = 0.0
        self._turn_started_at = 0.0
        self._followup_timer = QTimer(self)
        self._followup_timer.setInterval(1000)
        self._followup_timer.timeout.connect(self._tick_followup)
        self._cli_session: ClaudeCliSession | None = None
        self._mcp_server: McpToolServer | None = None
        self._logger = AISessionLogger()
        self._proposal_gate: _ProposalGate | None = None
        self._scratchpad = PythonScratchpad()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(6)
        self._loading_models = False
        self._model_fetch_gen = 0
        self._loaded_preset_id = ""
        self._loaded_base_url = ""
        self._model_combo = QComboBox()
        self._model_combo.setEditable(True)
        self._model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._model_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._model_combo.setMinimumContentsLength(16)
        self._model_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.activated.connect(self._on_model_changed)
        self._model_combo.lineEdit().editingFinished.connect(self._on_model_changed)
        self._models_loaded.connect(
            self._on_models_loaded, Qt.ConnectionType.QueuedConnection)
        top.addWidget(self._model_combo, 1)

        # Persistent context usage readout so the user can see when a model is
        # approaching its effective context even after a turn finishes.
        self._context_label = QLabel()
        self._context_label.hide()
        top.addWidget(self._context_label)

        self._compact_btn = QPushButton("Compact")
        self._compact_btn.setToolTip(
            "Summarize earlier turns into a compact handoff to free context "
            "while keeping your current edits.")
        self._compact_btn.clicked.connect(self._compact_conversation)
        top.addWidget(self._compact_btn)

        self._clear_btn = QPushButton("Clear")
        self._clear_btn.clicked.connect(self._clear_conversation)
        top.addWidget(self._clear_btn)
        layout.addLayout(top)

        self._transcript = QTextBrowser()
        self._transcript.setReadOnly(True)
        self._transcript.setOpenLinks(False)
        self._transcript.setOpenExternalLinks(False)
        self._transcript.anchorClicked.connect(self._on_transcript_anchor)
        layout.addWidget(self._transcript, 1)

        # Throttled redraw for an expanded live thinking block (~4 Hz) so
        # streaming reasoning tokens never cause 200/s transcript repaints.
        self._thinking_flush_timer = QTimer(self)
        self._thinking_flush_timer.setInterval(250)
        self._thinking_flush_timer.timeout.connect(self._flush_thinking_view)

        # Live activity line. Clearly legible (not disabled grey) so the user
        # can tell at a glance that a turn is still running, how long it has
        # been going since they sent the message, and total context usage.
        self._status = QLabel()
        sf = self._status.font()
        sf.setBold(True)
        self._status.setFont(sf)
        self._status.hide()
        layout.addWidget(self._status)
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(1000)
        self._status_timer.timeout.connect(self._tick_status)
        self._status_text = ""

        # Review bar: hidden until the model proposes something.
        self._review_bar = QWidget()
        review = QHBoxLayout(self._review_bar)
        review.setContentsMargins(0, 0, 0, 0)
        review.setSpacing(6)
        self._review_label = QLabel()
        self._review_label.setWordWrap(True)
        review.addWidget(self._review_label, 1)
        # Accept/Reject live in the review dialog, not here -- this bar only
        # appears if the user dismissed that dialog without deciding, as the
        # way back to it.
        self._review_btn = QPushButton("Review…")
        self._review_btn.clicked.connect(self._show_review_dialog)
        review.addWidget(self._review_btn)
        self._review_bar.hide()
        layout.addWidget(self._review_bar)

        # History / Rewind bar: shown whenever the AI has modified or created
        # any files in this session. One button opens turn-by-turn diffs and
        # explicit Revert / Rewind actions.
        self._history_bar = QWidget()
        h_row = QHBoxLayout(self._history_bar)
        h_row.setContentsMargins(0, 0, 0, 0)
        h_row.setSpacing(6)
        self._history_label = QLabel()
        self._history_label.setWordWrap(True)
        h_row.addWidget(self._history_label, 1)
        self._history_btn = QPushButton("Diff / Rewind…")
        self._history_btn.setToolTip(
            "Inspect turn-by-turn diffs and revert files or rewind the AI to an earlier point.")
        self._history_btn.clicked.connect(self._show_history_dialog)
        h_row.addWidget(self._history_btn)
        self._history_bar.hide()
        layout.addWidget(self._history_bar)

        # Pending follow-up: always visible and always cancellable, so a
        # model that schedules itself can never do so behind the user's back.
        self._followup_bar = QWidget()
        fu = QHBoxLayout(self._followup_bar)
        fu.setContentsMargins(0, 0, 0, 0)
        fu.setSpacing(6)
        self._followup_label = QLabel()
        self._followup_label.setWordWrap(True)
        fu.addWidget(self._followup_label, 1)
        cancel_fu = QPushButton("Cancel")
        cancel_fu.clicked.connect(lambda: self._cancel_followup(say=True))
        fu.addWidget(cancel_fu)
        self._followup_bar.hide()
        layout.addWidget(self._followup_bar)

        # Queued / steering message bar: shown when a message is waiting to
        # send after the current turn or to steer after the next tool call.
        self._queue_bar = QWidget()
        q_row = QHBoxLayout(self._queue_bar)
        q_row.setContentsMargins(0, 0, 0, 0)
        q_row.setSpacing(6)
        self._queue_label = QLabel()
        self._queue_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        q_row.addWidget(self._queue_label, 1)
        cancel_q = QPushButton("✕")
        cancel_q.setFlat(True)
        cancel_q.setToolTip("Cancel queued message and return it to the input box")
        cancel_q.clicked.connect(self._on_cancel_queued)
        q_row.addWidget(cancel_q)
        self._queue_bar.hide()
        layout.addWidget(self._queue_bar)

        bottom = QHBoxLayout()
        bottom.setSpacing(6)
        # Attachment bar: hidden until something is dropped or pasted.
        # Above the input so a chip cannot be mistaken for part of the
        # message being typed.
        self._attach_bar = QWidget()
        self._attach_row = QHBoxLayout(self._attach_bar)
        self._attach_row.setContentsMargins(0, 0, 0, 0)
        self._attach_row.setSpacing(4)
        self._attach_row.addStretch()
        self._attach_bar.hide()
        layout.addWidget(self._attach_bar)
        # [(name, kind, payload)] -- kind "image": (b64, mime); "text": (lang, body)
        self._attachments: list[tuple] = []

        self._input = _ChatInput(self._on_send, on_escape=self._on_escape)
        self._input.images_added.connect(self._on_images_added)
        self._input.text_added.connect(self._on_text_added)
        self._input.setPlaceholderText("Ask about your model…  (Return to send, Shift+Return for a new line, Esc to stop)")
        self._input.setMaximumHeight(72)
        bottom.addWidget(self._input, 1)

        btn_col = QVBoxLayout()
        btn_col.setContentsMargins(0, 0, 0, 0)
        btn_col.setSpacing(4)
        self._send_btn = QPushButton("Send")
        self._send_btn.clicked.connect(self._on_send)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.clicked.connect(self._on_stop_clicked)
        # Keep a steady width across Send / Queue / Steer / Steering… and Stop / Rewind
        # so state transitions don't shift the input box horizontally.
        min_w = max(
            self._send_btn.fontMetrics().horizontalAdvance("Steering…") + 24,
            self._stop_btn.fontMetrics().horizontalAdvance("Rewind") + 24,
        )
        self._send_btn.setMinimumWidth(min_w)
        self._stop_btn.setMinimumWidth(min_w)
        btn_col.addWidget(self._send_btn)
        btn_col.addWidget(self._stop_btn)
        bottom.addLayout(btn_col)
        layout.addLayout(bottom)
        self._refresh_context_ui()
        self._refresh_action_buttons()
        # Populate immediately from settings/cache, then fetch models for the
        # active protocol in the background once the panel is on screen.
        preset = self._active_preset()
        keep = (app_settings().value(model_key(preset.id), "") or "").strip()
        self._populate_model_combo(preset, get_cached_models(preset.id), keep)
        QTimer.singleShot(0, self._fetch_models_async)

    # -- transcript helpers -------------------------------------------------

    def _say(self, text: str, kind: str = "note"):
        self._entries.append((kind, text))
        self._render_transcript()

    def _render_transcript(self):
        """Rebuild the whole transcript as Markdown.

        Markdown can't be rendered a token at a time, so a reply streams in
        as plain text (see _append_inline) and only becomes formatted once
        it's complete -- or when anything else forces a rebuild, which is
        why the in-progress reply is included here too.
        """
        parts = []
        for kind, text in self._entries:
            if kind in ("user", "followup", "decision"):
                if parts:
                    # A paragraph holding only a non-breaking space: extra
                    # blank lines collapse in Markdown, so this is what
                    # actually opens up space before each new request.
                    parts.append(" ")
                if kind == "decision":
                    parts.append(f"**Decisions:**\n\n{text}")
                else:
                    # A follow-up is the model prompting itself through
                    # schedule_followup. It reads as a new request, and gets a
                    # request's spacing, but the user never wrote it and it
                    # must not be attributed to them.
                    who = "You" if kind == "user" else "Follow-up"
                    parts.append(f"**{who}:** {text}")
            elif kind == "assistant":
                parts.append(text)
            elif kind == "thinking":
                trace = self._thinking_traces.get(text)
                if trace is not None:
                    parts.append(format_thinking_markdown(text, trace))
            else:
                parts.append(f"*{escape_md(text)}*")
        if self._reply_text:
            parts.append(self._reply_text)
        bar = self._transcript.verticalScrollBar()
        follow, parked = self._at_end(), bar.value()
        self._transcript.setUpdatesEnabled(False)
        try:
            self._transcript.setMarkdown("\n\n".join(parts))
            self._inline_open = bool(self._reply_text)
            if follow:
                self._scroll_to_end()
            else:
                # setMarkdown rebuilds the document and resets the scrollbar to
                # 0. Entries are only ever appended, so earlier content keeps
                # its position and the old offset still points at whatever the
                # user was reading.
                bar.setValue(parked)
        finally:
            self._transcript.setUpdatesEnabled(True)

    def _at_end(self) -> bool:
        """Whether the transcript is scrolled to the bottom. A couple of
        pixels of slack because the scrollbar's maximum shifts as content
        is added and rounding can leave it a hair short."""
        bar = self._transcript.verticalScrollBar()
        return bar.value() >= bar.maximum() - 2

    def _scroll_to_end(self):
        bar = self._transcript.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _append_inline(self, text: str):
        """Append a streamed chunk as plain text, without re-rendering the
        document -- doing a full Markdown pass per token would be far too
        slow. _render_transcript formats it properly once the reply ends."""
        # Only follow the output if the user was already at the bottom --
        # otherwise streaming text would drag them away from whatever they
        # scrolled back to read.
        follow = self._at_end()
        cursor = QTextCursor(self._transcript.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self._inline_open:
            cursor.insertBlock()
            self._inline_open = True
        cursor.insertText(text)
        if follow:
            self._scroll_to_end()

    # -- sending ------------------------------------------------------------

    # -- attachments --------------------------------------------------------

    def _on_images_added(self, items):
        for name, b64, mime in items:
            self._attachments.append((name, "image", (b64, mime)))
        self._refresh_attachments()

    def _on_text_added(self, items):
        for name, lang, body in items:
            self._attachments.append((name, "text", (lang, body)))
        self._refresh_attachments()

    def _refresh_attachments(self):
        while self._attach_row.count() > 1:      # keep the trailing stretch
            item = self._attach_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for i, (name, kind, _payload) in enumerate(self._attachments):
            chip = QPushButton(f"{'🖼' if kind == 'image' else '📄'} {name}  ✕")
            chip.setFlat(True)
            chip.setToolTip("Remove this attachment")
            chip.clicked.connect(lambda _c=False, n=i: self._drop_attachment(n))
            self._attach_row.insertWidget(i, chip)
        self._attach_bar.setVisible(bool(self._attachments))

    def _drop_attachment(self, i: int):
        if 0 <= i < len(self._attachments):
            del self._attachments[i]
        self._refresh_attachments()

    def _take_attachments(self):
        items, self._attachments = self._attachments, []
        self._refresh_attachments()
        return items

    # -- sending ------------------------------------------------------------

    def _on_send(self):
        text = self._input.toPlainText().strip()
        if self._streaming:
            can_steer = (self._compact_worker is None and self._cli_session is None)
            if self._steer.has_pending():
                if can_steer and not self._steer.is_steering():
                    extra_shown, extra_sent, extra_imgs = "", "", []
                    if text or self._attachments:
                        self._input.clear()
                        extra_shown, extra_sent, extra_imgs = self._compose(
                            text, self._take_attachments())
                    self._steer.promote_to_steer(
                        extra_shown, extra_sent, extra_imgs, extra_raw=text)
                    self._refresh_action_buttons()
                return
            if not text and not self._attachments:
                return
            self._input.clear()
            shown, sent, images = self._compose(text, self._take_attachments())
            self._steer.enqueue(shown, sent, images, raw_text=text)
            self._refresh_action_buttons()
            return
        if not text and not self._attachments:
            return
        if self.before_send_check is not None and not self.before_send_check():
            return
        self._input.clear()
        shown, sent, images = self._compose(text, self._take_attachments())
        self._dispatch_user_message(text, shown, sent, images)

    def _dispatch_user_message(self, raw_text: str, shown: str, sent: str,
                               images: list[tuple[str, str]]):
        self._quick_rewind = None
        self._active_turn_rewind = {
            "raw_text": raw_text,
            "messages": list(self._messages),
            "entry_count": len(self._entries),
            "history_turn_idx": len(self._history.turns()) - 1,
        }
        self._followup_chain = 0     # user is engaged again
        self._pending_images = list(images)
        # The transcript gets the summary, the model the whole thing: a 60k
        # file pasted into the log would bury the conversation it belongs to.
        self._say(shown, kind="user")
        # Sending is an explicit "I'm done reading back there" -- jump to the
        # new message even if they'd scrolled up, unlike arriving output,
        # which only follows when already at the bottom.
        self._scroll_to_end()
        self._refresh_action_buttons()
        self.send_requested.emit(sent)

    def _on_escape(self) -> bool:
        if self._streaming:
            self._cancel_turn()
            return True
        return False

    def _on_stop_clicked(self):
        if self._streaming:
            self._cancel_turn()
        elif self._quick_rewind is not None:
            self._perform_quick_rewind()

    def _on_cancel_queued(self):
        restored = self._steer.clear()
        if restored and not self._input.toPlainText().strip():
            self._input.setPlainText(restored)
        self._refresh_action_buttons()

    @Slot(str)
    def _on_steer_consumed(self, shown: str):
        if self._reply_text:
            text, self._reply_text = self._reply_text, ""
            self._entries.append(("assistant", text))
        self._say(shown, kind="user")
        self._scroll_to_end()
        self._refresh_action_buttons()

    def _perform_quick_rewind(self):
        rw = self._quick_rewind
        if rw is None or self._streaming:
            return
        self._quick_rewind = None
        prev_hist_idx = rw["history_turn_idx"]
        cur_hist_idx = len(self._history.turns()) - 1
        if cur_hist_idx > prev_hist_idx:
            target_idx = max(0, prev_hist_idx)
            snap = self._history.snapshot_at(target_idx)
            if snap is not None:
                self.restore_snapshot_requested.emit(snap)
                self._history.rewind_to(target_idx)
        self._messages = list(rw["messages"])
        self._entries = self._entries[:rw["entry_count"]]
        self._pending_system_reminders.clear()
        self._reloaded_tabs.clear()
        self._scratchpad.reset()
        self._reply_text = ""
        if self._messages:
            self._context_tokens = estimate_context_tokens(
                trim_messages_for_context(self._messages),
                self._current_system_prompt(),
                MINIMAL_TOOLS,
            )
            self._context_exact = False
        else:
            self._context_tokens = 0
            self._context_exact = False
        self._render_transcript()
        self._refresh_history_bar()
        self._refresh_context_ui()
        self._refresh_action_buttons()
        if rw["raw_text"]:
            self._input.setPlainText(rw["raw_text"])
            cur = self._input.textCursor()
            cur.movePosition(QTextCursor.MoveOperation.End)
            self._input.setTextCursor(cur)
        self._input.setFocus()

    def _refresh_action_buttons(self):
        has_q = self._steer.has_pending()
        steering = self._steer.is_steering()
        can_steer = (self._compact_worker is None and self._cli_session is None)

        if has_q:
            preview = self._steer.preview_text()
            prefix = "Steering after next tool call: " if steering else "Queued: "
            self._queue_label.setText(f"{prefix}{preview}")
            self._queue_bar.show()
        else:
            self._queue_bar.hide()

        if self._streaming:
            self._stop_btn.setText("Stop")
            self._stop_btn.setEnabled(True)
            self._stop_btn.setToolTip("Stop active AI output or compaction (Esc).")
            if not has_q:
                self._send_btn.setText("Queue")
                self._send_btn.setEnabled(True)
                self._send_btn.setToolTip(
                    "Queue message to send when the AI finishes (Return). "
                    "Press again to steer mid-turn.")
            elif can_steer and not steering:
                self._send_btn.setText("Steer")
                self._send_btn.setEnabled(True)
                self._send_btn.setToolTip(
                    "Inject the queued message right after the next tool call (Return).")
            elif steering:
                self._send_btn.setText("Steering…")
                self._send_btn.setEnabled(False)
                self._send_btn.setToolTip(
                    "Steered message will be injected after the next tool call.")
            else:
                self._send_btn.setText("Queued")
                self._send_btn.setEnabled(False)
                self._send_btn.setToolTip(
                    "Message will send automatically when the current step finishes.")
        else:
            self._send_btn.setText("Send")
            self._send_btn.setEnabled(True)
            self._send_btn.setToolTip("Send message (Return).")
            if self._quick_rewind is not None:
                self._stop_btn.setText("Rewind")
                self._stop_btn.setEnabled(True)
                self._stop_btn.setToolTip(
                    "Delete the last prompt and reply, put the prompt back in "
                    "the input box, and revert any edits from that turn.")
            else:
                self._stop_btn.setText("Stop")
                self._stop_btn.setEnabled(False)
                self._stop_btn.setToolTip("Stop active AI output or compaction (Esc).")

    @staticmethod
    def _compose(text: str, attachments: list):
        """(transcript text, text for the model, images).

        Text files are inlined into the message rather than attached. No
        provider takes arbitrary bytes, but all of them read text, so this
        works the same on every transport instead of needing one path each.
        """
        images = [payload for _n, kind, payload in attachments if kind == "image"]
        files = [(n, *payload) for n, kind, payload in attachments if kind == "text"]

        shown = [text] if text else []
        for name, _lang, body in files:
            shown.append(f"📄 {name} ({len(body):,} chars)")
        for name, _p in [(n, p) for n, k, p in attachments if k == "image"]:
            shown.append(f"🖼 {name}")

        sent = [text] if text else []
        for name, lang, body in files:
            sent.append(f"{name}:\n```{lang}\n{body}\n```")
        return "\n".join(shown), "\n\n".join(sent), images

    def start_turn(self, user_text: str, ctx: AIToolContext):
        """Called by MainWindow in response to send_requested, with a context
        snapshot it just built on the GUI thread."""
        if self._streaming:
            return
        self._echo("user", user_text)
        self._turn_started_at = time.monotonic()
        preset = self._active_preset()
        provider = preset.protocol
        s = app_settings()
        base_url = s.value(base_url_key(preset.id), preset.base_url)
        model = s.value(model_key(preset.id), "")
        cli_session = None
        if preset.id == "copilot":
            # CLI-only: Copilot authenticates through the CLI's own GitHub
            # login, so there is no key path to fall back to.
            if find_copilot_cli() is None:
                self._say("No GitHub Copilot CLI found. Install it with "
                          "`npm install -g @github/copilot`, then run "
                          "`copilot login`. If it is installed but not on "
                          "PATH — or `copilot` is AWS's tool of the same "
                          "name — point at it with Preferences → AI → "
                          "Copilot CLI.")
                return
            cli_session = self._ensure_copilot_session(ctx, model)
            if cli_session is None:
                return
        elif provider == "anthropic":
            transport, api_key = resolve_anthropic_transport()
            if transport == "none":
                self._say("No way to reach Claude: set ANTHROPIC_API_KEY, "
                          "enter an API key in Preferences → AI, or install "
                          "the `claude` CLI. If it is installed but not on "
                          "PATH, point at it with Preferences → AI → "
                          "Claude CLI. Step by step: Help → AI Chat Setup "
                          "Guide.")
                return
            if transport == "cli":
                cli_session = self._ensure_cli_session(ctx, model)
                if cli_session is None:
                    return
            elif not model:
                self._say("No model set for this provider — see Preferences → AI.")
                return
        else:
            # Keys are stored per preset, so several services can be set up
            # at once and switching between them keeps each one's key. An
            # empty key is only fatal for Anthropic: local OpenAI-protocol
            # servers (Ollama, LM Studio, llama.cpp) accept requests with no
            # Authorization header at all, and a hosted service answers a
            # keyless request with a 401 we surface verbatim.
            api_key = get_api_key(preset.id) or ""
            if not base_url:
                self._say("No Base URL set for this service — see Preferences → AI.")
                return
            if not model:
                self._say("No model set for this provider — see Preferences → AI.")
                return

        images, self._pending_images = getattr(self, "_pending_images", []), []
        if self._logger.path is None:
            self._logger.log(
                "session_start",
                preset=preset.id,
                protocol=provider,
                model=model,
                base_url=base_url,
                mode=self.mode(),
            )
        self._logger.log("user", text=user_text, image_count=len(images))
        # Detect any manual hand-edits or disk reloads since the last turn
        # before starting this turn, record them in history, and inform the AI.
        reminders = self._collect_manual_change_reminders()
        # Capture pre-turn conversation lengths so rewinding to Initial / an
        # earlier turn cleanly drops this turn's messages and transcript entry.
        pre_msg_count = len(self._messages)
        pre_entry_count = max(0, len(self._entries) - 1)
        self._history.begin_ai_turn(
            user_text, pre_msg_count, pre_entry_count,
            messages_snapshot=self._messages,
        )

        meter = _build_turn_meter(
            ctx, self.mode(), self._context_tokens, self._context_exact)
        reminder_block = ("\n".join(reminders) + "\n\n") if reminders else ""
        prompt_text = (
            f"{meter}\n\n{reminder_block}{user_text}"
            if cli_session is None
            else f"{reminder_block}{user_text}"
        )
        self._messages.append(ChatMessage(role="user", text=prompt_text, images=images))
        # `images` is used again below, for the CLI transports -- they are
        # handed the turn's text directly and never see self._messages.
        ctx.on_proposal = self._on_worker_proposal
        ctx.on_followup = self._on_worker_followup
        ctx.mode = self.mode()
        if self._mcp_server is not None:
            self._mcp_server.context = ctx   # fresh snapshot for CLI tool calls
        self._cancel = threading.Event()
        self._proposal_gate = _ProposalGate()
        self._current_tool_desc = ""
        self._set_streaming(True)
        self._inline_open = False  # first delta opens its own line

        sys_prompt = self._current_system_prompt()
        worker = _AIWorker(provider, base_url, api_key, model,
                           self._messages, ctx, self._cancel,
                           cli_session=cli_session, user_text=user_text,
                           images=images, logger=self._logger,
                           proposal_gate=self._proposal_gate,
                           scratchpad=self._scratchpad,
                           system_prompt=sys_prompt,
                           steer_channel=self._steer)
        thread = QThread()
        worker.moveToThread(thread)
        worker.text_delta.connect(self._on_text_delta, Qt.ConnectionType.QueuedConnection)
        worker.reasoning_delta.connect(self._on_reasoning_delta, Qt.ConnectionType.QueuedConnection)
        worker.context_updated.connect(self._on_context_updated, Qt.ConnectionType.QueuedConnection)
        worker.thinking.connect(self._on_thinking, Qt.ConnectionType.QueuedConnection)
        worker.waiting_for_review.connect(self._on_waiting_for_review, Qt.ConnectionType.QueuedConnection)
        worker.tool_started.connect(self._on_tool_started, Qt.ConnectionType.QueuedConnection)
        worker.steer_consumed.connect(self._on_steer_consumed, Qt.ConnectionType.QueuedConnection)
        worker.proposal_ready.connect(self._on_proposal, Qt.ConnectionType.QueuedConnection)
        worker.followup_ready.connect(self._on_followup, Qt.ConnectionType.QueuedConnection)
        worker.errored.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
        worker.done.connect(self._on_done, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._thread, self._worker = thread, worker
        self._reply_text = ""
        thread.start()

    def _ensure_copilot_session(self, ctx, model: str):
        """Same shape as _ensure_cli_session, for Copilot.

        The session object is reused across turns even though each turn is
        its own process -- it holds the session id that chains them.
        """
        if self._cli_session is not None:
            return self._cli_session
        try:
            if self._mcp_server is None:
                self._mcp_server = McpToolServer()
                self._mcp_server.start()
            self._mcp_server.context = ctx
            self._cli_session = CopilotCliSession(
                SYSTEM_PROMPT, self._mcp_server.url, model=model)
        except OSError as e:
            self._say(f"Could not start the copilot CLI bridge: {e}")
            self._cli_session = None
            return None
        self._say("(using the GitHub Copilot CLI — no API key needed)")
        return self._cli_session

    def _ensure_cli_session(self, ctx, model: str):
        """Spin up (once per conversation) the MCP tool server and the
        `claude` coprocess. The CLI keeps its own conversation state, so
        the session is reused across turns and only torn down on Clear."""
        if self._cli_session is not None:
            return self._cli_session
        try:
            if self._mcp_server is None:
                self._mcp_server = McpToolServer()
                self._mcp_server.start()
            self._mcp_server.context = ctx
            self._cli_session = ClaudeCliSession(
                SYSTEM_PROMPT, self._mcp_server.url, model=model)
        except OSError as e:
            self._say(f"Could not start the claude CLI bridge: {e}")
            self._cli_session = None
            return None
        self._say("(using the claude CLI — no API key needed)")
        return self._cli_session

    def _stop_cli_session(self):
        if self._cli_session is not None:
            self._cli_session.stop()
            self._cli_session = None

    def _cancel_turn(self):
        self._last_turn_canceled = True
        if self._compact_worker is None and self._active_turn_rewind is not None:
            self._quick_rewind = self._active_turn_rewind
        if self._steer.has_pending():
            restored = self._steer.clear()
            if restored and not self._input.toPlainText().strip():
                self._input.setPlainText(restored)
        self._cancel.set()
        if self._proposal_gate is not None:
            self._proposal_gate.wake()
        self._finish_active_thinking(render=False)
        self._say("(canceled)")
        self._refresh_action_buttons()

    def cancel_turn(self):
        """Stop the running turn, if any. For the ask_user dialog: dismissing
        the question cancels the work that asked it, rather than leaving the
        model to carry on with the guess it was trying to avoid."""
        if self._streaming:
            self._cancel_turn()

    def submit_user_text(self, text: str, kind: str = "user"):
        """Send `text` into the conversation (either as a normal user turn or
        as structured `kind="decision"` answers from `ask_user`).

        Deferred while a turn is running -- the ask_user answer usually
        arrives after the model has stopped, but nothing guarantees it, and
        start_turn refuses a second turn outright. Held and flushed when the
        current one ends, the same way a due follow-up waits its turn.
        """
        text = (text or "").strip()
        if not text:
            return
        if self._streaming:
            self._pending_user_text = (text, kind)
            return
        self._followup_chain = 0     # a real answer means the user is engaged
        self._say(text, kind=kind)
        self._scroll_to_end()
        sent = (f"[User decisions for ask_user]\n{text}"
                if kind == "decision" else text)
        self.send_requested.emit(sent)

    def _set_streaming(self, on: bool):
        self._streaming = on
        if on:
            self._last_turn_canceled = False
        self.busy_changed.emit(on)
        self._refresh_context_ui()
        if not on:
            self._set_status(None)
            if self._active_turn_rewind is not None:
                self._quick_rewind = self._active_turn_rewind
                self._active_turn_rewind = None
            # Flush an answer that arrived mid-turn (ask_user), or a queued
            # user message if this turn/compaction finished cleanly.
            pending, self._pending_user_text = self._pending_user_text, ""
            if pending:
                if isinstance(pending, tuple):
                    t, k = pending
                else:
                    t, k = pending, "user"
                QTimer.singleShot(0, lambda t=t, k=k: self.submit_user_text(t, kind=k))
            elif not self._last_turn_canceled and self._steer.has_pending():
                queued = self._steer.pop_queued()
                if queued is not None:
                    q_shown, q_sent, q_imgs, q_raw = queued
                    QTimer.singleShot(
                        0,
                        lambda r=q_raw, sh=q_shown, se=q_sent, im=q_imgs:
                            self._dispatch_user_message(r, sh, se, im),
                    )
        self._refresh_action_buttons()

    def _set_status(self, text: str | None):
        """Show `text` (plus total turn elapsed time and context usage) in the
        activity line, or hide it entirely when None."""
        if text is None:
            self._status_timer.stop()
            self._status.hide()
            return
        self._status_text = text
        self._tick_status()
        self._status.show()
        self._status_timer.start()

    def _tick_status(self):
        elapsed = (int(time.monotonic() - self._turn_started_at)
                   if self._turn_started_at else 0)
        if self._context_tokens > 0:
            tok = format_token_count(self._context_tokens, exact=self._context_exact)
            self._status.setText(f"{self._status_text}…  {tok} · {elapsed}s")
        else:
            self._status.setText(f"{self._status_text}…  {elapsed}s")

    # -- worker signal handlers --------------------------------------------

    @Slot(QUrl)
    def _on_transcript_anchor(self, url: QUrl):
        if url.scheme() == "thinking":
            tid = url.host() or url.path().lstrip("/")
            trace = self._thinking_traces.get(tid)
            if trace is not None:
                trace.expanded = not trace.expanded
                self._render_transcript()
            return
        QDesktopServices.openUrl(url)

    def _flush_thinking_view(self):
        if not self._thinking_dirty:
            self._thinking_flush_timer.stop()
            return
        self._thinking_dirty = False
        self._render_transcript()

    def _finish_active_thinking(self, *, render: bool = True):
        if self._active_thinking_id is None:
            return
        tid, self._active_thinking_id = self._active_thinking_id, None
        self._thinking_flush_timer.stop()
        self._thinking_dirty = False
        trace = self._thinking_traces.get(tid)
        if trace is not None and trace.duration_s is None:
            elapsed = max(0.0, time.monotonic() - trace.started_at)
            trace.duration_s = max(1, int(round(elapsed)))
            if render:
                self._render_transcript()

    @Slot(str)
    def _on_reasoning_delta(self, text: str):
        if not text:
            return
        if self._active_thinking_id is None:
            tid = f"t{self._next_thinking_id}"
            self._next_thinking_id += 1
            started = self._round_thinking_started_at or time.monotonic()
            self._thinking_traces[tid] = _ThinkingTrace(
                text=text, started_at=started)
            self._active_thinking_id = tid
            self._entries.append(("thinking", tid))
            self._render_transcript()
            return
        trace = self._thinking_traces.get(self._active_thinking_id)
        if trace is None:
            return
        trace.text += text
        if trace.expanded:
            self._thinking_dirty = True
            if not self._thinking_flush_timer.isActive():
                self._thinking_flush_timer.start()

    def _current_system_prompt(self) -> str:
        s = app_settings()
        openscad_compat = bool(s.value("ai/openscadCompat", False, type=bool))
        return build_minimal_system_prompt(openscad_compat=openscad_compat)

    def _refresh_context_ui(self):
        if self._context_tokens > 0:
            tok = format_token_count(self._context_tokens, exact=self._context_exact)
            self._context_label.setText(tok)
            kind = "reported by provider" if self._context_exact else "estimated"
            self._context_label.setToolTip(f"Current conversation context ({kind}).")
            self._context_label.show()
        else:
            self._context_label.setText("")
            self._context_label.hide()
        preset = self._active_preset()
        cli_only = preset.id == "copilot" or self._cli_session is not None
        can_compact = (not self._streaming) and bool(self._messages) and (not cli_only)
        self._compact_btn.setEnabled(can_compact)
        if cli_only:
            self._compact_btn.setToolTip(
                "Compaction is managed by the CLI session for this provider.")
        else:
            self._compact_btn.setToolTip(
                "Summarize earlier turns into a compact handoff to free context "
                "while keeping your current edits.")

    @Slot(int, bool)
    def _on_context_updated(self, tokens: int, exact: bool):
        self._context_tokens = tokens
        self._context_exact = exact
        self._refresh_context_ui()
        if self._status.isVisible():
            self._tick_status()

    @Slot(str)
    def _on_text_delta(self, text: str):
        # First token of *this round* -- the model is no longer thinking,
        # it's answering, and the answer itself is now the progress
        # indicator. Tracked per round, not per turn: a turn can be text,
        # then a tool call, then more text.
        if self._active_thinking_id is not None:
            self._finish_active_thinking()
        if self._awaiting_first_token:
            self._awaiting_first_token = False
            self._set_status(None)
        self._reply_text += text
        self._append_inline(text)

    @Slot(str, str, str)
    def _on_tool_started(self, name: str, summary: str, description: str = ""):
        self._finish_active_thinking(render=False)
        self._current_tool_desc = description if name == "run_python" else ""
        self._echo("tool", summary)
        self._say(f"⚙ {summary}", kind="note")
        if name == "run_python" and description:
            self._set_status(f"Python: {description}")
        else:
            self._set_status(_TOOL_ACTIVITY.get(name, "Working"))

    @Slot()
    def _on_thinking(self):
        self._finish_active_thinking()
        self._round_thinking_started_at = time.monotonic()
        self._awaiting_first_token = True
        self._set_status("Thinking")

    @Slot(bool)
    def _on_waiting_for_review(self, waiting: bool):
        if waiting:
            self._set_status("Waiting for your review")
            self.busy_changed.emit(False)
        elif self._streaming:
            self.busy_changed.emit(True)

    def _on_worker_followup(self, followup):
        # Worker thread -- hop to the GUI thread via the signal.
        if self._worker is not None:
            self._worker.followup_ready.emit(followup)

    def _on_worker_proposal(self, proposal: Proposal):
        # Called on the worker thread -- hop to the GUI thread via the signal.
        if self._worker is not None:
            self._worker.proposal_ready.emit(proposal)

    @Slot(object)
    def _on_followup(self, followup):
        if followup is None:
            self._cancel_followup(say=True)
            return
        if (self.mode() != MODE_AUTO
                and self._followup_chain >= _MAX_CHAINED_FOLLOWUPS):
            self._say(f"Follow-up not scheduled: {_MAX_CHAINED_FOLLOWUPS} ran "
                      f"back to back already. Send a message to continue.")
            return
        self._followup = followup
        self._followup_released = False
        if followup.trigger == TRIGGER_RENDER:
            cutoff = max(self._turn_started_at, self._last_proposal_at)
            if not self._pending and self._last_render_at > cutoff:
                # A render already finished AFTER the latest proposal in THIS
                # turn (and nothing is waiting for review) -- release now.
                self._followup_released = True
                self._followup_due = time.monotonic() + _RENDER_SETTLE_DELAY
            else:
                # No countdown -- on_render_finished() releases it. The
                # deadline is only a backstop against waiting forever for a
                # render that never comes.
                self._followup_due = time.monotonic() + _RENDER_WAIT_TIMEOUT
        else:
            self._followup_due = time.monotonic() + followup.delay_s
        self._tick_followup()
        self._followup_bar.show()
        self._followup_timer.start()

    def _tick_followup(self):
        fu = self._followup
        if fu is None:
            return
        left = self._followup_due - time.monotonic()

        if fu.trigger == TRIGGER_RENDER:
            if not self._followup_released:
                # Still waiting for a render; the deadline is only a backstop.
                if left > 0:
                    self._followup_label.setText(
                        f"After the next render: {fu.prompt}")
                    return
                self._say("Follow-up dropped: no render happened in time.")
                self._cancel_followup()
                return
            if left > 0:
                # Released, now serving the settle delay.
                self._followup_label.setText(
                    f"Render finished; following up in {int(left) + 1}s: "
                    f"{fu.prompt}")
                return
        elif left > 0:
            self._followup_label.setText(
                f"Follow-up in {int(left)}s: {fu.prompt}")
            return

        # Due. Don't interrupt a turn already running -- wait for the next tick.
        if self._streaming:
            return
        followup, self._followup = self._followup, None
        self._followup_timer.stop()
        self._followup_bar.hide()
        self._followup_chain += 1
        self._say(followup.prompt, kind="followup")
        self.send_requested.emit(followup.prompt)

    def on_render_finished(self):
        """Called by MainWindow when a render completes. Releases a
        follow-up that was waiting for one -- by which point the viewport
        image and the geometry measurements reflect the new model."""
        # Recorded unconditionally: a follow-up scheduled LATER in the same
        # turn needs to know this render already happened (see _on_followup).
        self._last_render_at = time.monotonic()
        fu = self._followup
        if (fu is None or fu.trigger != TRIGGER_RENDER
                or self._followup_released):
            return
        self._followup_released = True
        self._followup_due = time.monotonic() + _RENDER_SETTLE_DELAY
        self._tick_followup()      # show the countdown straight away

    def _cancel_followup(self, say: bool = False):
        had = self._followup is not None
        self._followup = None
        self._followup_released = False
        self._followup_timer.stop()
        self._followup_bar.hide()
        if had and say:
            self._say("Follow-up canceled.")

    def mode(self) -> str:
        # Edits always land directly in live unsaved buffers with turn-by-turn
        # Diff / Rewind history, so separate modes are unnecessary.
        return MODE_AUTO

    def note_tab_reloaded(self, tab_id: int):
        """Called by MainWindow when a tab is reloaded from disk."""
        if tab_id in self._history.tracked_tab_ids():
            self._reloaded_tabs.add(tab_id)

    def record_ai_file_change(self, tab_id: int, filename: str,
                              text_before: str | None, text_after: str,
                              summary: str = "", *, opened_by_ai: bool = False):
        self._history.record_ai_file_change(
            tab_id, filename, text_before, text_after,
            summary=summary, opened_by_ai=opened_by_ai,
            action_label=self._current_tool_desc,
        )
        self._refresh_history_bar()

    def _collect_manual_change_reminders(self) -> list[str]:
        reminders = list(self._pending_system_reminders)
        self._pending_system_reminders.clear()
        if self.tab_state_provider is None or not self._history.tracked_tab_ids():
            return reminders
        changes: list[tuple[int, str, str | None, bool]] = []
        edited_names: list[str] = []
        reloaded_names: list[str] = []
        for tab_id in self._history.tracked_tab_ids():
            state = self.tab_state_provider(tab_id)
            prev = self._history.latest_file_state(tab_id)
            if prev is None:
                continue
            prev_name, prev_text, _opened = prev
            live_name = state[0] if state is not None else prev_name
            live_text = state[1] if state is not None else None
            reloaded = tab_id in self._reloaded_tabs
            self._reloaded_tabs.discard(tab_id)
            if live_text != prev_text:
                changes.append((tab_id, live_name, live_text, reloaded))
                if reloaded:
                    reloaded_names.append(live_name or "script")
                else:
                    edited_names.append(live_name or "script")
        if changes:
            snap = self._history.record_manual_change(
                changes,
                message_count=len(self._messages),
                entry_count=max(0, len(self._entries) - 1),
                messages_snapshot=self._messages,
            )
            if snap is not None:
                self._refresh_history_bar()
            parts: list[str] = []
            if reloaded_names:
                parts.append(f"reloaded {', '.join(reloaded_names)} from disk")
            if edited_names:
                parts.append(f"manually edited {', '.join(edited_names)}")
            if parts:
                reminders.append(
                    f"[System reminder: The user {' and '.join(parts)} since the last turn. "
                    "Re-read the open tab(s) before making further edits.]"
                )
        return reminders

    def _refresh_history_bar(self):
        if not self._history.has_changes():
            self._history_bar.hide()
        else:
            self._history_label.setText(self._history.summary_label())
            self._history_bar.show()
        if self._history_dialog is not None:
            self._history_dialog.refresh()

    def _show_history_dialog(self):
        # Capture any pending manual edits right before opening the diff viewer
        # so the user sees their own edits as the latest step too.
        self._collect_manual_change_reminders_for_view()
        if not self._history.has_changes():
            return
        if self._history_dialog is not None:
            self._history_dialog.refresh(select_latest=True)
            self._history_dialog.show()
            self._history_dialog.raise_()
            self._history_dialog.activateWindow()
            return
        dlg = HistoryRewindDialog(self._history, self)
        self._history_dialog = dlg
        dlg.revert_files_requested.connect(self._on_revert_files_to_turn)
        dlg.rewind_all_requested.connect(self._on_rewind_all_to_turn)
        dlg.finished.connect(lambda _=0: setattr(self, "_history_dialog", None))
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _collect_manual_change_reminders_for_view(self):
        """Sync any manual edits into history before opening Diff / Rewind,
        keeping the system reminder queued for the next AI turn."""
        rems = self._collect_manual_change_reminders()
        if rems:
            self._pending_system_reminders.extend(rems)

    def _on_revert_files_to_turn(self, turn_idx: int):
        snap = self._history.snapshot_at(turn_idx)
        if snap is None:
            return
        self.restore_snapshot_requested.emit(snap)
        # Record the revert as a new step in history (conversation stays intact)
        # and queue a system reminder so the AI knows files were reverted.
        changes = [
            (tid, name, text, False)
            for tid, (name, text, _opened) in snap.files.items()
        ]
        self._history.record_manual_change(
            changes,
            message_count=len(self._messages),
            entry_count=len(self._entries),
            custom_label=f"Reverted files to step {turn_idx} ({snap.label})",
            messages_snapshot=self._messages,
        )
        self._pending_system_reminders.append(
            f"[System reminder: The user reverted files back to step {turn_idx} "
            f"({snap.label}). Re-read the open tab(s) before making further edits.]"
        )
        self._say(f"Reverted files to step {turn_idx} ({snap.label}).")
        self._refresh_history_bar()

    def _on_rewind_all_to_turn(self, turn_idx: int):
        if self._streaming:
            self._cancel_turn()
        snap = self._history.snapshot_at(turn_idx)
        if snap is None:
            return
        self.restore_snapshot_requested.emit(snap)
        self._history.rewind_to(turn_idx)
        if snap.messages_snapshot is not None:
            self._messages = list(snap.messages_snapshot)
        else:
            self._messages = self._messages[:snap.message_count]
        self._entries = self._entries[:snap.entry_count]
        self._pending_system_reminders.clear()
        self._reloaded_tabs.clear()
        self._scratchpad.reset()
        self._reply_text = ""
        if self._messages:
            self._context_tokens = estimate_context_tokens(
                trim_messages_for_context(self._messages),
                self._current_system_prompt(),
                MINIMAL_TOOLS,
            )
            self._context_exact = False
        else:
            self._context_tokens = 0
            self._context_exact = False
        self._render_transcript()
        self._say(f"Rewound AI & files to step {turn_idx} ({snap.label}).")
        self._quick_rewind = None
        self._refresh_history_bar()
        self._refresh_context_ui()
        self._refresh_action_buttons()

    @Slot(object)
    def _on_proposal(self, proposal: Proposal):
        self._last_proposal_at = time.monotonic()
        target = proposal.filename or "script"
        self._logger.log("proposal", kind=proposal.kind,
                         summary=proposal.summary, filename=target)
        # Echoed here rather than left to the transcript: a proposal is the
        # point at which the model actually did something, and a run
        # watching only stdout would otherwise see it fall silent.
        self._echo("proposal", f"{proposal.summary or proposal.kind} ({target})")
        if proposal.kind != "test_edit":
            # Applied straight to live unsaved editor buffers (never to disk),
            # with pre-AI snapshots tracked by _checkpoints for Diffs/Keep/Revert.
            self._say(f"Applied: {proposal.summary} ({target})")
            self.proposal_accepted.emit(proposal)
            if self._proposal_gate is not None:
                self._proposal_gate.resolve(proposal, "accept")
            return
        # .scadtest edits write directly to disk, so keep explicit review.
        self._say(f"Proposed: {proposal.summary} ({target})")
        self._pending.append(proposal)
        self._refresh_review_bar()
        self._show_review_dialog()

    @Slot(str)
    def _on_error(self, message: str):
        self._finish_active_thinking(render=False)
        self._logger.log("error", message=message)
        self._echo("error", message)
        self._say(f"Error: {message}")

    @Slot()
    def _echo(self, kind: str, text: str):
        if self.echo is not None and text:
            try:
                self.echo(kind, text)
            except Exception:      # noqa: BLE001 -- echoing must never
                pass               # take the conversation down

    def _on_done(self):
        self._finish_active_thinking(render=not bool(self._reply_text))
        self._logger.log(
            "turn_done",
            elapsed_s=round(time.monotonic() - self._turn_started_at, 2),
            reply_chars=len(self._reply_text),
        )
        self._echo("assistant", self._reply_text)
        worker = self._worker
        if worker is not None and self._cli_session is None:
            # Preserve the full turn's tool calls and results across turns so
            # follow-ups and subsequent user messages don't suffer amnesia.
            self._messages = worker.final_messages()
        elif self._reply_text:
            self._messages.append(
                ChatMessage(role="assistant", text=self._reply_text))
        if self._reply_text:
            # Promote the streamed plain text to a real entry, then rebuild
            # so it finally renders as Markdown.
            text, self._reply_text = self._reply_text, ""
            self._entries.append(("assistant", text))
            self._render_transcript()
        self._history.finalize_ai_turn(
            len(self._messages), len(self._entries),
            messages_snapshot=self._messages,
        )
        self._current_tool_desc = ""
        self._refresh_history_bar()
        thread, worker = self._thread, self._worker
        self._thread = self._worker = None
        if thread is not None:
            thread.quit()
            thread.wait(3000)
        if worker is not None:
            worker.deleteLater()
        if thread is not None:
            thread.deleteLater()
        self._set_streaming(False)

    # -- proposal review ----------------------------------------------------

    def _refresh_review_bar(self):
        if not self._pending:
            self._review_bar.hide()
            return
        p = self._pending[0]
        extra = f"  (+{len(self._pending) - 1} more)" if len(self._pending) > 1 else ""
        self._review_label.setText(f"{p.summary} — {p.filename or 'script'}{extra}")
        self._review_bar.show()

    def _show_review_dialog(self):
        """Open the review window for the oldest unresolved proposal. Only
        one at a time -- further proposals wait their turn in _pending and
        are shown as each is resolved."""
        if self._review_dialog is not None:
            # Already open, but not necessarily where the user can see it:
            # behind the main window, on another Space, or minimised. The
            # review bar is visible the whole time it is pending, so this
            # is the button they press when the window is not in front of
            # them -- returning here made it look broken.
            self._review_dialog.show()
            self._review_dialog.raise_()
            self._review_dialog.activateWindow()
            return
        if not self._pending:
            return
        dlg = DiffReviewDialog(self._pending[0], self)
        self._review_dialog = dlg
        dlg.finished.connect(lambda _=0, d=dlg: self._on_review_closed(d))
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_review_closed(self, dlg: "DiffReviewDialog"):
        self._review_dialog = None
        choice = dlg.result_choice
        if choice is None:
            # Dismissed without deciding -- keep it queued; the review bar's
            # Review… button reopens it.
            self._refresh_review_bar()
            return
        if dlg.proposal in self._pending:
            self._pending.remove(dlg.proposal)
        if choice == "accept":
            self.proposal_accepted.emit(dlg.proposal)
            self._say(f"Accepted: {dlg.proposal.summary}")
        else:
            self.proposal_rejected.emit(dlg.proposal)
            self._say(f"Rejected: {dlg.proposal.summary}")
        if self._proposal_gate is not None:
            self._proposal_gate.resolve(dlg.proposal, choice)
        self._refresh_review_bar()
        self._show_review_dialog()   # next queued proposal, if any

    # -- compaction & misc --------------------------------------------------

    def _compact_conversation(self):
        """Summarize the conversation so far into a compact handoff so a
        model near the end of its effective context can keep iterating."""
        if self._streaming or not self._messages:
            return
        preset = self._active_preset()
        if preset.id == "copilot" or self._cli_session is not None:
            self._say("Compaction is managed by the CLI session for this provider.")
            return
        provider = preset.protocol
        s = app_settings()
        base_url = s.value(base_url_key(preset.id), preset.base_url)
        model = s.value(model_key(preset.id), "")
        if provider == "anthropic":
            transport, api_key = resolve_anthropic_transport()
            if transport == "cli":
                self._say("Compaction is managed by the `claude` CLI session.")
                return
            if transport == "none":
                self._say("No way to reach Claude — see Preferences → AI.")
                return
            if not model:
                self._say("No model set for this provider — see Preferences → AI.")
                return
        else:
            api_key = get_api_key(preset.id) or ""
            if not base_url:
                self._say("No Base URL set for this service — see Preferences → AI.")
                return
            if not model:
                self._say("No model set for this provider — see Preferences → AI.")
                return

        self._compact_before_tokens = self._context_tokens or estimate_context_tokens(
            trim_messages_for_context(self._messages),
            self._current_system_prompt(),
            MINIMAL_TOOLS,
        )
        self._compact_before_exact = bool(self._context_tokens and self._context_exact)
        transcript_text = format_messages_for_compaction(self._messages)
        self._quick_rewind = None
        self._active_turn_rewind = None
        self._turn_started_at = time.monotonic()
        self._cancel = threading.Event()
        self._set_streaming(True)
        self._set_status("Compacting context")

        worker = _CompactWorker(
            provider, base_url, api_key, model, transcript_text, self._cancel)
        thread = QThread()
        worker.moveToThread(thread)
        worker.summary_ready.connect(
            self._on_compact_summary, Qt.ConnectionType.QueuedConnection)
        worker.errored.connect(
            self._on_error, Qt.ConnectionType.QueuedConnection)
        worker.done.connect(
            self._on_compact_done, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._thread, self._compact_worker = thread, worker
        self._refresh_action_buttons()
        thread.start()

    @Slot(str)
    def _on_compact_summary(self, summary: str):
        if self._cancel.is_set():
            return
        if not summary:
            self._say("Compaction returned an empty summary; conversation kept as-is.")
            return
        self._messages = build_compacted_messages(summary)
        self._scratchpad.reset()
        after_tokens = estimate_context_tokens(
            self._messages, self._current_system_prompt(), MINIMAL_TOOLS)
        before_str = format_token_count(
            self._compact_before_tokens, exact=self._compact_before_exact)
        after_str = format_token_count(after_tokens, exact=False)
        self._context_tokens = after_tokens
        self._context_exact = False
        self._logger.log(
            "compact",
            before_tokens=self._compact_before_tokens,
            after_tokens=after_tokens,
            summary=summary,
        )
        self._say(f"Compacted context ({before_str} → {after_str}).")
        self._refresh_context_ui()

    @Slot()
    def _on_compact_done(self):
        thread, worker = self._thread, self._compact_worker
        self._thread = self._compact_worker = None
        if thread is not None:
            thread.quit()
            thread.wait(3000)
        if worker is not None:
            worker.deleteLater()
        if thread is not None:
            thread.deleteLater()
        self._set_streaming(False)

    def _active_preset(self):
        return preset_for(app_settings().value("ai/activeProvider", "openai"))

    def _current_model_id(self) -> str:
        """Selected model id, stripping any decorated label like '(vision)'."""
        i = self._model_combo.currentIndex()
        if i >= 0 and self._model_combo.itemText(i) == self._model_combo.currentText():
            data = self._model_combo.itemData(i)
            if data:
                return str(data)
        return self._model_combo.currentText().strip()

    def _populate_model_combo(
        self, preset, items: list[tuple[str, str]], keep: str,
    ):
        self._loading_models = True
        try:
            self._model_combo.clear()
            ids = {mid for _label, mid in items}
            if keep and keep not in ids:
                self._model_combo.addItem(keep, keep)
            for label, mid in items:
                self._model_combo.addItem(label, mid)
            idx = self._model_combo.findData(keep) if keep else -1
            if idx >= 0:
                self._model_combo.setCurrentIndex(idx)
            else:
                self._model_combo.setEditText(keep)
            self._model_combo.lineEdit().setPlaceholderText(
                preset.model_hint or f"{preset.label} model")
            self._model_combo.setToolTip(
                f"Model for {preset.label} (switch service or refresh in Preferences → AI)")
        finally:
            self._loading_models = False

    def _on_model_changed(self):
        if self._loading_models:
            return
        preset = self._active_preset()
        model = self._current_model_id()
        app_settings().setValue(model_key(preset.id), model)

    def _fetch_models_async(self):
        """Fetch models for the active protocol off the GUI thread."""
        preset = self._active_preset()
        s = app_settings()
        base = (s.value(base_url_key(preset.id), preset.base_url) or "").strip()
        keep = (s.value(model_key(preset.id), "") or "").strip()
        self._loaded_preset_id = preset.id
        self._loaded_base_url = base
        cached = get_cached_models(preset.id)
        self._populate_model_combo(preset, cached, keep)

        if preset.id == "copilot" or not base:
            return
        key = get_api_key(preset.id) or ""
        if preset.protocol == "anthropic":
            key = os.environ.get("ANTHROPIC_API_KEY", "").strip() or key
            if not key:
                return
        elif preset.needs_key and not key:
            return

        self._model_fetch_gen += 1
        gen = self._model_fetch_gen
        preset_id = preset.id
        protocol = preset.protocol

        def _worker():
            try:
                models = (list_anthropic_models(base, key)
                          if protocol == "anthropic"
                          else list_models(base, key))
                if not models:
                    return
                caps = list_model_capabilities(base)
                if caps:
                    models = [m for m in models if "tools" in caps.get(m, set())]
                if not models:
                    return
                items = [
                    (m + ("  (vision)" if "vision" in caps.get(m, set()) else ""), m)
                    for m in models
                ]
            except Exception:      # noqa: BLE001 -- silent; Preferences → AI shows errors
                return
            self._models_loaded.emit(gen, preset_id, items)

        threading.Thread(target=_worker, daemon=True).start()

    @Slot(int, str, list)
    def _on_models_loaded(self, gen: int, preset_id: str, items: list):
        if gen != self._model_fetch_gen:
            return
        preset = self._active_preset()
        if preset.id != preset_id:
            return
        set_cached_models(preset_id, items)
        keep = self._current_model_id() or (
            app_settings().value(model_key(preset_id), "") or "").strip()
        self._populate_model_combo(preset, items, keep)

    def sync_from_preferences(self):
        """Sync the model selector when Preferences → AI changes service,
        model, endpoint, or refreshes the model list."""
        preset = self._active_preset()
        s = app_settings()
        base = (s.value(base_url_key(preset.id), preset.base_url) or "").strip()
        keep = (s.value(model_key(preset.id), "") or "").strip()
        cached = get_cached_models(preset.id)
        service_changed = (
            preset.id != self._loaded_preset_id or base != self._loaded_base_url)
        self._loaded_preset_id = preset.id
        self._loaded_base_url = base
        self._populate_model_combo(preset, cached, keep)
        self._refresh_context_ui()
        if service_changed and not cached:
            self._fetch_models_async()

    def _clear_conversation(self):
        if self._streaming:
            self._cancel_turn()
        if self._review_dialog is not None:
            self._review_dialog.close()   # its finished handler clears the ref
        if self._history_dialog is not None:
            self._history_dialog.close()
        # The CLI holds the conversation, so clearing here means ending it.
        self._stop_cli_session()
        self._cancel_followup()
        self._followup_chain = 0
        self._messages.clear()
        self._entries.clear()
        self._thinking_traces.clear()
        self._active_thinking_id = None
        self._thinking_flush_timer.stop()
        self._thinking_dirty = False
        self._history.reset()
        self._reloaded_tabs.clear()
        self._pending_system_reminders.clear()
        self._context_tokens = 0
        self._context_exact = False
        self._current_tool_desc = ""
        self._steer = SteerChannel()
        self._active_turn_rewind: dict | None = None
        self._quick_rewind: dict | None = None
        self._last_turn_canceled = False
        self._last_proposal_at = 0.0
        self._scratchpad.reset()
        self._logger.reset()
        self._reply_text = ""
        self._pending.clear()
        self._steer.clear()
        self._active_turn_rewind = None
        self._quick_rewind = None
        self._refresh_review_bar()
        self._refresh_history_bar()
        self._refresh_context_ui()
        self._refresh_action_buttons()
        self._transcript.clear()
