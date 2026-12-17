"""In-process MCP server exposing BelfrySCAD's CAD tools over localhost HTTP.

Used in two ways:
1. Ephemeral port (`127.0.0.1:0`) for the built-in `claude` and `copilot` CLI
   bridges, sharing the per-turn frozen `AIToolContext` snapshot.
2. Configurable localhost port (e.g. `127.0.0.1:41234`) for external AI
   harnesses (`pi`, Claude Code, Codex, Antigravity, etc.), backed by a live
   thread-safe `context_provider` and read-only-on-disk preview tabs.

Only binds to 127.0.0.1 so it is never reachable off the machine.
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from belfryscad.window.ai_tools import TOOLS, AIToolContext, ToolImage, run_tool

PROTOCOL_VERSION = "2024-11-05"

# Read-only / inspect tools from ai_tools.py that make sense for an external
# MCP harness (excludes chat-pane-only propose_*, schedule_followup, ask_user,
# and stateful/unused debug_* and read_profile tools).
_EXTERNAL_PASSTHROUGH_NAMES = {
    "list_open_scripts",
    "read_open_script",
    "list_crash_backups",
    "read_crash_backup",
    "list_project_files",
    "read_project_file",
    "list_library_files",
    "read_library_file",
    "search_library",
    "bosl2_docs",
    "list_parameters",
    "view_viewport",
    "describe_geometry",
    "check_geometry",
    "read_console",
    "evaluate_expression",
}

EXTERNAL_CUSTOM_TOOLS: list[dict] = [
    {
        "name": "push_preview_tab",
        "description": (
            "Push OpenSCAD code into a dedicated [AI] preview tab in BelfrySCAD "
            "without touching disk or mutating the user's original tab. "
            "ALWAYS use this instead of writing .scad files directly to disk when "
            "BelfrySCAD is connected, so the user can review inline diffs, step "
            "through revisions, compare models, and click Keep or Discard. "
            "Calling this again for the same target updates the preview tab in "
            "place and appends a new revision. Pass either `content` (full file) "
            "or `old_text` + `new_text` (exact substring replacement against the "
            "current preview or target buffer). If modifying an included/used "
            "dependency, you can also push the parent assembly with unchanged "
            "content so the user can preview the assembly with your updated "
            "dependency without affecting their vanilla tab."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "tab_id": {
                    "type": "integer",
                    "description": "ID of an open tab to target (from list_open_scripts).",
                },
                "target_path": {
                    "type": "string",
                    "description": "Path to a .scad file on disk to target (if not already open).",
                },
                "filename": {
                    "type": "string",
                    "description": "Filename for a brand-new scratch script (e.g. 'bracket.scad').",
                },
                "content": {
                    "type": "string",
                    "description": "Full .scad source text for the preview tab.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact substring to replace (alternative to `content`).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text for `old_text`.",
                },
                "summary": {
                    "type": "string",
                    "description": "Short one-line description of this revision.",
                },
                "render": {
                    "type": "boolean",
                    "description": "If true (default), render the preview tab and wait for results.",
                    "default": True,
                },
                "wait_seconds": {
                    "type": "number",
                    "description": "Max seconds to wait for render when render=true (default 15).",
                    "default": 15,
                },
            },
        },
    },
    {
        "name": "close_preview_tab",
        "description": (
            "Discard and close an [AI] preview or scratch tab by tab_id. "
            "Refuses to close user tabs."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "tab_id": {"type": "integer", "description": "ID of the AI preview tab to close."},
            },
            "required": ["tab_id"],
        },
    },
    {
        "name": "render_tab",
        "description": (
            "Render an open tab (or the active tab if tab_id is omitted) and wait "
            "for completion, returning status, console output, and geometry summary."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "tab_id": {
                    "type": "integer",
                    "description": "Tab ID to render (defaults to the active tab).",
                },
                "profile": {
                    "type": "boolean",
                    "description": "Instrument the render for read_profile.",
                    "default": False,
                },
                "wait_seconds": {
                    "type": "number",
                    "description": "Max seconds to wait for completion (default 20).",
                    "default": 20,
                },
            },
        },
    },
]


def external_mcp_tools() -> list[dict]:
    """Tool list exposed by the standalone external MCP server."""
    base = [t for t in TOOLS if t["name"] in _EXTERNAL_PASSTHROUGH_NAMES]
    return base + EXTERNAL_CUSTOM_TOOLS


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass   # don't spew request lines onto the app's stderr

    def do_GET(self):
        # Streamable HTTP MCP clients may probe GET /mcp; 405 signals
        # JSON-over-POST without an unsolicited SSE stream.
        body = b"Method Not Allowed: POST JSON-RPC 2.0 to /mcp"
        self.send_response(405)
        self.send_header("Allow", "POST, DELETE")
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_DELETE(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send({"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32700, "message": "parse error"}})
            return
        reply = self.server.dispatch(req)
        if reply is None:
            # A notification: acknowledge with 202 and no JSON-RPC body.
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send(reply)

    def _send(self, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class McpToolServer(ThreadingHTTPServer):
    """Serves BelfrySCAD tools over localhost MCP.

    - In built-in CLI mode (`context_provider=None`), `self.context` is swapped
      per turn by `AIChatPane` and `TOOLS` are served.
    - In external MCP mode (`context_provider` set), a fresh live context is
      built per request and `extra_handlers` handle preview-tab / sync-render
      tools safely via Qt's main thread.
    """

    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)

    def __init__(
        self,
        port: int = 0,
        *,
        context_provider: Callable[[], AIToolContext] | None = None,
        tools: list[dict] | None = None,
        extra_handlers: dict[str, Callable[[AIToolContext, dict], str | ToolImage]] | None = None,
    ):
        super().__init__(("127.0.0.1", int(port)), _Handler)
        self.context: AIToolContext | None = None
        self._context_provider = context_provider
        self._tools = list(tools) if tools is not None else list(TOOLS)
        self._extra_handlers = dict(extra_handlers or {})
        self._call_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/mcp"

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self.serve_forever,
                                            daemon=True)
            self._thread.start()

    def stop(self):
        self.shutdown()
        self.server_close()
        self._thread = None

    # -- JSON-RPC ----------------------------------------------------------

    def dispatch(self, req: dict) -> dict | None:
        method = req.get("method")
        req_id = req.get("id")
        if method == "notifications/initialized" or req_id is None:
            return None      # notification: no reply
        if method == "ping":
            return self._ok(req_id, {})
        if method == "initialize":
            params = req.get("params") or {}
            client_proto = params.get("protocolVersion") or PROTOCOL_VERSION
            return self._ok(req_id, {
                "protocolVersion": client_proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "belfryscad", "version": "1"},
                "instructions": (
                    "BelfrySCAD live CAD session. Always call list_open_scripts "
                    "first to confirm the active tab and any existing [AI] preview "
                    "tabs. Push all .scad edits via push_preview_tab rather than "
                    "writing .scad files directly to disk so the user can review "
                    "diffs, step revisions, and click Keep or Discard. After "
                    "rendering, inspect view_viewport and check_geometry to verify "
                    "the 3D result. After a crash or restart, use "
                    "list_crash_backups and read_crash_backup to recover unsaved "
                    "tabs without touching the user's filesystem."
                ),
            })
        if method == "tools/list":
            return self._ok(req_id, {"tools": [
                {"name": t["name"], "description": t["description"],
                 "inputSchema": t["json_schema"]}
                for t in self._tools
            ]})
        if method == "tools/call":
            params = req.get("params") or {}
            name = params.get("name", "")
            args = params.get("arguments") or {}
            # Serialize tool execution: MainWindow's GUI-thread bridge uses
            # single-slot request/event attributes, so concurrent HTTP calls
            # from ThreadingHTTPServer would otherwise race and time out.
            with self._call_lock:
                ctx = self._context_provider() if self._context_provider is not None else self.context
                if ctx is None:
                    result: str | ToolImage = "Error: no active BelfrySCAD session."
                elif name in self._extra_handlers:
                    try:
                        result = self._extra_handlers[name](ctx, args)
                    except Exception as e:      # noqa: BLE001
                        result = f"Error: {e}"
                else:
                    result = run_tool(ctx, name, args)
            if isinstance(result, ToolImage):
                content = []
                if result.caption:
                    content.append({"type": "text", "text": result.caption})
                content.append({
                    "type": "image",
                    "data": result.data_b64,
                    "mimeType": result.mime,
                })
                return self._ok(req_id, {"content": content, "isError": False})
            return self._ok(req_id, {
                "content": [{"type": "text", "text": str(result)}],
                "isError": str(result).startswith("Error:"),
            })
        return {"jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": f"unknown method {method}"}}

    @staticmethod
    def _ok(req_id, result) -> dict:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
