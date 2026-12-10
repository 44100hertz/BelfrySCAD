"""Minimalist sandboxed Python scratchpad for BelfrySCAD's AI harness.

Inspired by Freehand ("a shell, its own memory, and a meter") and JAZ
("Harness as a Language"): instead of 28 separate JSON tool schemas (~6,000
prompt tokens before the user says a word), the model gets one persistent
Python scratchpad with `math`, `numpy` (`np`), and a `cad` API handle.

In a single turn the model can read the live script, solve geometry/clearance
constraints numerically, batch multiple `cad.replace(...)` proposals, trigger
a synchronous `cad.render()`, and capture multiple orthographic `cad.view(...)`
angles — all while keeping every write behind BelfrySCAD's diff-review gate
and .scad containment rules.
"""
from __future__ import annotations

import ast
import collections
import functools
import io
import itertools
import json
import math
import re
import statistics
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from belfryscad.window.ai_tools import (
    TOOLS, AIToolContext, ToolImage,
    ask_user, bosl2_docs, check_geometry, debug_resume, debug_start,
    debug_state, debug_stop, describe_geometry, evaluate_expression,
    list_library_files, list_parameters, list_project_files, open_tabs,
    propose_new_script, propose_parameter_change, propose_script_edit,
    propose_script_replace, read_console, read_library_file, read_open_script,
    read_profile, read_project_file, render as render_tool, schedule_followup,
    search_library, view_viewport,
)
from belfryscad.window.ai_test_tools import (
    list_tests, propose_test_change, read_coverage_gaps, read_test, run_tests,
)

_MAX_OUTPUT_CHARS = 120_000

_ALLOWED_IMPORTS = frozenset({
    "bisect", "cmath", "collections", "copy", "dataclasses", "decimal",
    "fractions", "functools", "heapq", "itertools", "json", "math",
    "numpy", "operator", "re", "statistics", "string", "typing",
})


def _safe_import(name: str, globals_=None, locals_=None, fromlist=(), level=0):
    root = (name or "").split(".", 1)[0]
    if level != 0 or root not in _ALLOWED_IMPORTS:
        raise ImportError(
            f"Import of {name!r} is not allowed in the CAD scratchpad. "
            f"Allowed: {', '.join(sorted(_ALLOWED_IMPORTS))}."
        )
    return __import__(name, globals_, locals_, fromlist, level)


_SAFE_BUILTINS: dict = {
    "__import__": _safe_import,
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
    "chr": chr, "complex": complex, "dict": dict, "dir": dir,
    "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "format": format, "frozenset": frozenset,
    "getattr": getattr, "hasattr": hasattr, "hash": hash, "hex": hex,
    "int": int, "isinstance": isinstance, "issubclass": issubclass,
    "iter": iter, "len": len, "list": list, "map": map, "max": max,
    "min": min, "next": next, "oct": oct, "ord": ord, "pow": pow,
    "range": range, "repr": repr, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "type": type, "zip": zip,
    # Common exceptions so scripts can catch/raise cleanly
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "KeyError": KeyError, "IndexError": IndexError, "RuntimeError": RuntimeError,
    "ZeroDivisionError": ZeroDivisionError, "AssertionError": AssertionError,
    "StopIteration": StopIteration, "ImportError": ImportError,
}


@dataclass
class ScratchpadResult:
    """Output from one `run_python` execution."""
    text: str
    images: list[ToolImage] = field(default_factory=list)


class _CadHandle:
    """Ergonomic BelfrySCAD API exposed as `cad` inside `run_python`."""

    def __init__(self, ctx: AIToolContext, images: list[ToolImage],
                 cancel: threading.Event | None = None):
        self._ctx = ctx
        self._images = images
        self._cancel = cancel

    def _tab_id(self, id: int | None) -> int:
        if id is not None:
            return int(id)
        tabs = open_tabs(self._ctx)
        if not tabs:
            raise ValueError("No open script tabs.")
        return tabs[0].id

    # -- reading & searching ------------------------------------------------

    def tabs(self) -> list[dict]:
        """Open .scad tabs: [{id, name, path, modified, lines}]."""
        return [
            {
                "id": t.id, "name": t.name, "path": t.path,
                "modified": t.modified, "lines": len(t.text.splitlines()),
            }
            for t in open_tabs(self._ctx)
        ]

    def read(self, id: int | None = None, start_line: int | None = None,
             end_line: int | None = None) -> str:
        """Read an open script's live buffer (defaults to the first/active tab)."""
        return read_open_script(self._ctx, self._tab_id(id), start_line, end_line)

    def project_files(self) -> str:
        return list_project_files(self._ctx)

    def read_project(self, path: str, start_line: int | None = None,
                     end_line: int | None = None) -> str:
        return read_project_file(self._ctx, path, start_line, end_line)

    def lib_files(self) -> str:
        return list_library_files(self._ctx)

    def search_lib(self, pattern: str, path: str = "", max_results: int = 60) -> str:
        return search_library(self._ctx, pattern, path, max_results)

    def read_lib(self, path: str, start_line: int | None = None,
                 end_line: int | None = None) -> str:
        return read_library_file(self._ctx, path, start_line, end_line)

    def bosl2(self, name: str = "", topic: str = "", tutorial: str = "") -> str:
        return bosl2_docs(self._ctx, name=name, topic=topic, tutorial=tutorial)

    def extensions_doc(self) -> str:
        """Detailed Markdown reference for BelfrySCAD's OpenSCAD language
        extensions (syntax, examples, and gotchas)."""
        return load_extensions_doc()

    def params(self, id: int | None = None):
        """Customizer parameters as a Python list of dicts (or message if none)."""
        raw = list_parameters(self._ctx, self._tab_id(id))
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw

    # -- proposing edits (all gated by diff review / mode) ------------------

    def replace(self, old_text: str, new_text: str, summary: str,
                id: int | None = None) -> str:
        """Propose replacing one exact unique passage in an open script."""
        return propose_script_replace(
            self._ctx, self._tab_id(id), old_text, new_text, summary)

    def edit(self, new_content: str, summary: str, id: int | None = None) -> str:
        """Propose replacing an open script's entire contents."""
        return propose_script_edit(
            self._ctx, self._tab_id(id), new_content, summary)

    def set_params(self, changes: dict, summary: str, id: int | None = None) -> str:
        """Propose changing one or more Customizer parameters."""
        return propose_parameter_change(
            self._ctx, self._tab_id(id), changes, summary)

    def new_script(self, filename: str, content: str, summary: str) -> str:
        return propose_new_script(self._ctx, filename, content, summary)

    # -- render, geometry, evaluation & vision ------------------------------

    def render(self, id: int | None = None, profile: bool = False,
               wait: float = 15.0) -> dict | str:
        """Render the script. Waits up to `wait` seconds (default 15s) and
        returns {ok, error, console, geometry} when finished in time."""
        tab_id = None if id is None else int(id)
        wait_fn = getattr(self._ctx, "render_and_wait", None)
        if wait_fn is not None and wait > 0:
            return wait_fn(tab_id, bool(profile), float(wait), self._cancel)
        return render_tool(self._ctx, id=tab_id, profile=profile)

    def console(self) -> str:
        return read_console(self._ctx)

    def geometry(self) -> str:
        return describe_geometry(self._ctx)

    def check(self) -> str:
        return check_geometry(self._ctx)

    def eval(self, expression: str, id: int | None = None) -> str:
        return evaluate_expression(self._ctx, self._tab_id(id), expression)

    def profile(self) -> str:
        return read_profile(self._ctx)

    def view(self, view: str = "iso", *, azimuth: float | None = None,
             elevation: float | None = None, projection: str | None = None,
             axes: bool | None = None, edges: bool | None = None) -> str:
        """Capture a rendered viewport view and attach it to this turn's result."""
        res = view_viewport(
            self._ctx, view=view, azimuth=azimuth, elevation=elevation,
            projection=projection, axes=axes, edges=edges,
        )
        if isinstance(res, ToolImage):
            self._images.append(res)
            return f"[image #{len(self._images)} attached] {res.caption}"
        return res

    def preview_scad(
        self,
        scad_source: str,
        views: list | None = None,
        *,
        projection: str = "orthographic",
        axes: bool = True,
        edges: bool = True,
        extra_files: dict[str, str] | None = None,
        id: int | None = None,
    ) -> dict:
        """Render scratch OpenSCAD code (optionally with synthetic
        `extra_files={"mod.scad": "..."}` for unsaved multi-file hierarchies)
        and capture viewport views WITHOUT modifying any open tab or Undo
        history. `views` accepts named views ('front','back','left','right',
        'top','bottom','iso') and/or (azimuth, elevation) pairs."""
        fn = getattr(self._ctx, "preview_scad", None)
        if fn is None:
            return {"ok": False, "error": "preview_scad is not available in this session.",
                    "console": "", "geometry": "", "views": []}
        near_path = None
        tabs = open_tabs(self._ctx)
        if id is not None:
            tab = next((t for t in tabs if t.id == int(id)), None)
            near_path = tab.path if tab else None
        elif tabs:
            near_path = tabs[0].path
        ov = {"projection": projection, "axes": axes, "edges": edges}
        res = fn(scad_source, list(views or ["iso"]), ov, extra_files, near_path, self._cancel)
        attached = []
        for b64, cap in (res.get("images") or []):
            img = ToolImage(data_b64=b64, mime="image/png", caption=cap)
            self._images.append(img)
            attached.append(f"[image #{len(self._images)} attached] {cap}")
        return {
            "ok": bool(res.get("ok")),
            "error": res.get("error", ""),
            "console": res.get("console", ""),
            "geometry": res.get("geometry", ""),
            "views": attached,
        }

    # -- debugger, tests & follow-ups ---------------------------------------

    def debug(self, cmd: str = "state", id: int | None = None,
              breakpoints: list[int] | None = None) -> str:
        cmd = (cmd or "state").lower()
        if cmd == "start":
            return debug_start(self._ctx, self._tab_id(id), breakpoints)
        if cmd == "state":
            return debug_state(self._ctx)
        if cmd == "stop":
            return debug_stop(self._ctx)
        return debug_resume(self._ctx, cmd)

    def tests(self, action: str = "list", **kwargs) -> str:
        action = (action or "list").lower()
        if action == "list":
            return list_tests(self._ctx)
        if action == "read":
            return read_test(self._ctx, **kwargs)
        if action == "run":
            return run_tests(self._ctx, **kwargs)
        if action == "gaps":
            return read_coverage_gaps(self._ctx, **kwargs)
        if action in ("add", "edit", "delete"):
            return propose_test_change(self._ctx, action=action, **kwargs)
        return f"Error: unknown tests action {action!r}."

    def followup(self, prompt: str, when: str = "render",
                 delay_seconds: float = 0) -> str:
        return schedule_followup(self._ctx, delay_seconds=delay_seconds,
                                 prompt=prompt, when=when)

    def ask(self, questions: list[dict]) -> str:
        return ask_user(self._ctx, questions)


class PythonScratchpad:
    """Persistent restricted Python execution environment for one AI session."""

    def __init__(self):
        self._ns: dict = {}
        self.reset()

    def reset(self):
        ns: dict = {
            "__builtins__": dict(_SAFE_BUILTINS),
            "math": math,
            "json": json,
            "re": re,
            "itertools": itertools,
            "functools": functools,
            "collections": collections,
            "statistics": statistics,
        }
        try:
            import numpy as np
            ns["numpy"] = np
            ns["np"] = np
        except ImportError:
            pass
        self._ns = ns

    def run(self, code: str, ctx: AIToolContext,
            cancel: threading.Event | None = None) -> ScratchpadResult:
        if not (code or "").strip():
            return ScratchpadResult(text="Error: code is required.")

        buf = io.StringIO()
        images: list[ToolImage] = []

        def _print(*args, sep=" ", end="\n", **_kwargs):
            buf.write(sep.join(str(a) for a in args) + end)

        self._ns["__builtins__"]["print"] = _print
        self._ns["cad"] = _CadHandle(ctx, images, cancel=cancel)

        last_val = None
        try:
            tree = ast.parse(code, "<scratchpad>", "exec")
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                expr_node = tree.body.pop()
                if tree.body:
                    exec(compile(tree, "<scratchpad>", "exec"), self._ns)
                expr_code = compile(
                    ast.Expression(expr_node.value), "<scratchpad>", "eval")
                last_val = eval(expr_code, self._ns)
            else:
                exec(compile(tree, "<scratchpad>", "exec"), self._ns)
        except Exception:      # noqa: BLE001 -- surfaced directly to the model
            tb = traceback.format_exc()
            out = buf.getvalue()
            text = (out + "\n" + tb).strip() if out else tb.strip()
            return ScratchpadResult(text=_clip_output(text), images=images)

        out = buf.getvalue()
        if last_val is not None:
            rep = last_val if isinstance(last_val, str) else repr(last_val)
            out = f"{out}{rep}" if (not out or out.endswith("\n")) else f"{out}\n{rep}"
        out = out.strip()
        if not out:
            out = "(ok)" if not images else f"(ok, {len(images)} image(s) attached)"
        return ScratchpadResult(text=_clip_output(out), images=images)


def _clip_output(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return (text[:_MAX_OUTPUT_CHARS]
            + f"\n... [output truncated at {_MAX_OUTPUT_CHARS:,} of {len(text):,} chars]")


_EXTENSIONS_DOC_PATH = (
    Path(__file__).resolve().parents[3] / "docs" / "language_extensions.md"
)

_EXTENSIONS_SUMMARY = """\
BelfrySCAD language extensions (available unless OpenSCAD compatibility is requested):
- `obj = render() { ... };` (braced form required; `render` is reserved) and `render_module("name", args...)`: evaluate geometry and return `{vertices, faces, volume, area, genus, boundingbox, dim}` without drawing.
- `polyhedron(obj)` / `polygon(obj)` accept `render()` objects directly; `polyhedron()` also accepts BOSL2 `[vertices, faces]` 2-lists.
- `children(separate=true)`: splice forwarded children as separate statements (so `difference() children(separate=true);` works).
- `alpha_wrap(alpha, offset) { ... }` or `alpha_wrap(alpha, offset, points=[...])`: closed manifold shrink-wrap / mesh repair / point-cloud wrap.
- 3D `offset(r= | delta=, chamfer=false)`: grows/shrinks 3D solids along face normals.
- `export_as("name") { ... }` and `$export_name = "..."`: named parts in 3MF/OBJ/AMF and default export filename.
- `profile_time("label") { ... }` / `x = profile_time("label") expr;`: inline timing via echo.
- `object(k=v, ...)`, `roof()`, `sphere(style=...)`, and portable feature detection `!is_undef($_SUPPORTED_FEATURE) && supported_feature("name")`.
Call `cad.extensions_doc()` for full syntax, examples, and gotchas."""

_OPENSCAD_COMPAT_NOTE = """\
OpenSCAD compatibility mode is ON:
- Write standard upstream OpenSCAD-compatible code ONLY.
- Do NOT use BelfrySCAD-only syntax (`obj = render() { ... };`, `profile_time`, 3D `offset()`, `alpha_wrap()`, `export_as()`, `children(separate=true)`) unless strictly necessary and guarded with `!is_undef($_SUPPORTED_FEATURE) && supported_feature("...")` (note: `render()` in expression position and `profile_time` are parser-level and cannot be guarded)."""


def load_extensions_doc() -> str:
    """Return the detailed Markdown reference for BelfrySCAD language extensions."""
    try:
        if _EXTENSIONS_DOC_PATH.is_file():
            return _EXTENSIONS_DOC_PATH.read_text(encoding="utf-8")
    except OSError:
        pass
    return _EXTENSIONS_SUMMARY


def build_minimal_system_prompt(openscad_compat: bool = False) -> str:
    ext_block = _OPENSCAD_COMPAT_NOTE if openscad_compat else _EXTENSIONS_SUMMARY
    return f"""\
You are an assistant embedded in BelfrySCAD, an OpenSCAD-style 3D CAD app.
OpenSCAD uses right-handed Z-up axes: +X right, +Y back, +Z up.
Named views: front=(-Y looking +Y), back=(+Y), left=(-X), right=(+X), top=(+Z), bottom=(-Z), iso.
Azimuth convention: 0°=+X right, 90°=+Y back, 180°=-X left, 270°=-Y front.

You have a persistent Python scratchpad (`run_python`) with `math`, `numpy` (`np`), `json`, `re`, and a `cad` API:
- Read/search: `cad.tabs()`, `cad.read(id=None, start_line=None, end_line=None)`, `cad.project_files()`, `cad.read_project(path, ...)`, `cad.lib_files()`, `cad.search_lib(pattern, path="")`, `cad.read_lib(path, ...)`, `cad.bosl2(name="", topic="", tutorial="")`, `cad.extensions_doc()`, `cad.params(id=None)`
- Edit (all edits are proposals): `cad.replace(old_text, new_text, summary, id=None)`, `cad.edit(new_content, summary, id=None)`, `cad.set_params(changes, summary, id=None)`, `cad.new_script(filename, content, summary)`
- Render & inspect: `cad.render(id=None, profile=False, wait=15.0)` (waits up to 15s and returns `{{ok, error, console, geometry}}`), `cad.console()`, `cad.geometry()`, `cad.check()`, `cad.eval(expr, id=None)`, `cad.profile()`, `cad.view(view="iso", azimuth=None, elevation=None, projection="orthographic", axes=True, edges=None)`, `cad.preview_scad(scad_source, views=["iso"], projection="orthographic", axes=True, edges=True, extra_files=None, id=None)` (renders scratch `.scad` code — plus optional synthetic `extra_files={{"sub.scad": "..."}}` for unsaved `include`/`use` modules — and attaches views WITHOUT touching the user's open script)
- Debug/tests/follow-up: `cad.debug(cmd, id=None, breakpoints=None)`, `cad.tests(action="list"|"read"|"run"|"gaps"|"add"|"edit"|"delete", ...)`, `cad.followup(prompt, when="render", delay_seconds=0)`

{ext_block}

Guidelines:
- Batch related reads, math/clearance checks, and `cad.replace(...)` proposals inside a single `run_python` call whenever practical. Variables persist across calls.
- Be bold with `cad.preview_scad(...)`: use it freely for cross-section cuts (`difference()` half-space slices), isolated modules, `%`-ghosted color clearance overlays, multi-file prototypes (`extra_files`), and pre-flighting candidate edits before proposing diffs. Prefer a 20ms visual section-cut check over burning thousands of tokens verifying 3D geometry purely analytically.
- Once your changes are applied to the main model, feel free to highlight or isolate the modified part with `#` (transparent highlight) or `!` (show only) when it makes hand-inspection easier — and always remind the user which `#`/`!` modifier you left in and how to remove or move it to return to the prior view.
- In Manual mode, the harness pauses after any round with proposals until the user accepts or rejects them, then tells you the result. In Plan mode, edit proposals are refused — describe changes in prose instead.
- Only `.scad` files (and `.scadtest` suites via `cad.tests`) are accessible.
- Use `ask_user` only when a genuine design choice cannot be settled from the script or geometry; after calling it, stop and wait for their reply."""


MINIMAL_SYSTEM_PROMPT = build_minimal_system_prompt(openscad_compat=False)


_ASK_USER_TOOL = next(t for t in TOOLS if t["name"] == "ask_user")

MINIMAL_TOOLS: list[dict] = [
    {
        "name": "run_python",
        "description": (
            "Execute Python in a persistent sandboxed scratchpad with `math`, "
            "`numpy` (`np`), `json`, `re`, and the `cad` API for reading/editing "
            "scripts, solving geometry numerically, rendering, measuring, and "
            "capturing viewport images (`cad.view(...)`). Prints and the final "
            "expression value are returned; any `cad.view(...)` images are "
            "attached automatically."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute.",
                },
            },
            "required": ["code"],
        },
        "handler": None,  # executed by _AIWorker via PythonScratchpad
    },
    _ASK_USER_TOOL,
]
