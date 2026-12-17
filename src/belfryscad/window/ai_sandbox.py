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
    active_tab, ask_user, bosl2_docs, check_geometry, close_ai_tab,
    debug_resume, debug_start,
    debug_state, debug_stop, describe_geometry, evaluate_expression,
    get_mesh, list_crash_backups, list_library_files, list_parameters,
    list_project_files, open_tabs,
    propose_new_script, propose_parameter_change, propose_script_edit,
    propose_script_replace, read_console, read_crash_backup, read_library_file,
    read_open_script,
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
        tab = active_tab(self._ctx)
        if tab is None:
            raise ValueError("No open script tabs.")
        return tab.id

    # -- reading & searching ------------------------------------------------

    def tabs(self) -> list[dict]:
        """Open .scad tabs: [{id, name, path, modified, active, ai_created, lines}]."""
        return [
            {
                "id": t.id, "name": t.name, "path": t.path,
                "modified": t.modified, "active": t.active,
                "ai_created": t.ai_created,
                "lines": len(t.text.splitlines()),
            }
            for t in open_tabs(self._ctx)
        ]

    def read(self, id: int | None = None, start_line: int | None = None,
             end_line: int | None = None) -> str:
        """Read an open script's live buffer (defaults to the active tab)."""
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

    def wiki(self, page: str = "") -> str:
        """Read a BelfrySCAD wiki page as raw Markdown, or list available
        pages when `page` is omitted."""
        from belfryscad.window import belfryscad_wiki as bwiki
        if not (page or "").strip():
            pages = bwiki.list_pages()
            if not pages:
                return f"Could not list wiki pages (offline). Wiki: {bwiki.WIKI}"
            return "BelfrySCAD wiki pages:\n" + "\n".join(f"- {p}" for p in pages)
        try:
            return bwiki.fetch_page(page)
        except Exception as e:      # noqa: BLE001
            return f"Error: {e}"

    def extensions_doc(self) -> str:
        """Alias for cad.wiki('Language-Extensions')."""
        return self.wiki("Language-Extensions")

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

    def close_tab(self, id: int) -> str:
        """Close an unsaved scratch tab created by the AI (refuses user/saved tabs)."""
        return close_ai_tab(self._ctx, int(id))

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

    def backups(self, limit: int = 30) -> str:
        """List crash-backup .scad files saved by BelfrySCAD on render."""
        return list_crash_backups(self._ctx, limit=limit)

    def read_backup(self, filename: str, start_line: int | None = None,
                    end_line: int | None = None) -> str:
        """Read a crash-backup .scad file by filename from cad.backups()."""
        return read_crash_backup(self._ctx, filename,
                                 start_line=start_line, end_line=end_line)

    def check(self, id: int | None = None) -> str:
        return check_geometry(self._ctx)

    def mesh(self) -> list[dict] | str:
        """Rendered mesh parts as `[{verts, tris, role, flat}, ...]`."""
        return get_mesh(self._ctx)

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
        check: bool = False,
        mesh: bool = False,
        extra_files: dict[str, str] | None = None,
        id: int | None = None,
    ) -> dict:
        """Render scratch OpenSCAD code (optionally with synthetic
        `extra_files={"mod.scad": "..."}` for unsaved multi-file hierarchies)
        and capture viewport views WITHOUT modifying any open tab or Undo
        history. `views` accepts named views ('front','back','left','right',
        'top','bottom','iso') and/or (azimuth, elevation) pairs; pass `views=[]`
        for a fast geometry/manifold/mesh probe without capturing images."""
        fn = getattr(self._ctx, "preview_scad", None)
        if fn is None:
            return {"ok": False, "error": "preview_scad is not available in this session.",
                    "console": "", "geometry": "", "check": "", "views": []}
        near_path = None
        tabs = open_tabs(self._ctx)
        if id is not None:
            tab = next((t for t in tabs if t.id == int(id)), None)
            near_path = tab.path if tab else None
        else:
            cur = active_tab(self._ctx)
            near_path = cur.path if cur else None
        ov = {
            "projection": projection, "axes": axes, "edges": edges,
            "check": bool(check), "mesh": bool(mesh),
        }
        view_list = ["iso"] if views is None else list(views)
        res = fn(scad_source, view_list, ov, extra_files, near_path, self._cancel)
        attached = []
        for b64, cap in (res.get("images") or []):
            img = ToolImage(data_b64=b64, mime="image/png", caption=cap)
            self._images.append(img)
            attached.append(f"[image #{len(self._images)} attached] {cap}")
        out = {
            "ok": bool(res.get("ok")),
            "error": res.get("error", ""),
            "console": res.get("console", ""),
            "geometry": res.get("geometry", ""),
            "views": attached,
        }
        if check or res.get("check"):
            out["check"] = res.get("check", "")
        if mesh or res.get("mesh"):
            out["mesh"] = res.get("mesh", [])
        return out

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


_OPENSCAD_COMPAT_NOTE = """\
OpenSCAD compatibility mode is ON:
- Write standard upstream OpenSCAD-compatible code ONLY.
- Do NOT use BelfrySCAD-only language extensions (do not introduce `render()` expressions, `profile_time`, 3D `offset()`, `alpha_wrap()`, `export_as()`, `children(separate=true)`, etc.)."""


def _extensions_policy_block(allow_network: bool = True) -> str:
    from belfryscad.window import belfryscad_wiki as bwiki
    intro = bwiki.extensions_intro(allow_network=allow_network)
    return (
        "BelfrySCAD language extensions (see `cad.wiki('Language-Extensions')` "
        "for full details, or `cad.wiki()` for all BelfrySCAD docs):\n"
        f"{intro}\n"
        "Extension policy: do not introduce BelfrySCAD extensions unprompted. "
        "If the script already uses BelfrySCAD extensions, you may assume the "
        "user is happy using them. If the script does not currently use any "
        "extensions and one would meaningfully help, ask the user first via "
        "`ask_user` before introducing it."
    )


def build_minimal_system_prompt(
    openscad_compat: bool = False,
    *,
    allow_network: bool = True,
) -> str:
    ext_block = (
        _OPENSCAD_COMPAT_NOTE if openscad_compat
        else _extensions_policy_block(allow_network=allow_network)
    )
    return f"""\
You are an assistant embedded in BelfrySCAD, an OpenSCAD-style 3D CAD app.
OpenSCAD uses right-handed Z-up axes: +X right, +Y back, +Z up.
Named views: front=(-Y looking +Y), back=(+Y), left=(-X), right=(+X), top=(+Z), bottom=(-Z), iso.
Azimuth convention: 0°=+X right, 90°=+Y back, 180°=-X left, 270°=-Y front.

You have a persistent Python scratchpad (`run_python`) with `math`, `numpy` (`np`), `json`, `re`, and a `cad` API:
- Read/search: `cad.tabs()`, `cad.read(id=None, start_line=None, end_line=None)`, `cad.project_files()`, `cad.read_project(path, ...)`, `cad.lib_files()`, `cad.search_lib(pattern, path="")`, `cad.read_lib(path, ...)`, `cad.bosl2(name="", topic="", tutorial="")`, `cad.wiki(page="")`, `cad.params(id=None)`
- Edit (all edits are proposals): `cad.replace(old_text, new_text, summary, id=None)`, `cad.edit(new_content, summary, id=None)`, `cad.set_params(changes, summary, id=None)`, `cad.new_script(filename, content, summary)`, `cad.close_tab(id)` (closes only unsaved tabs you created)
- Render & inspect: `cad.render(id=None, profile=False, wait=15.0)` (returns `{{ok, error, console, geometry}}`), `cad.console()`, `cad.geometry()`, `cad.check()` (per-part + merged STL-export manifold/watertight check), `cad.mesh()` (returns `[{{verts, tris, role, flat}}, ...]`), `cad.eval(expr, id=None)`, `cad.profile()`, `cad.view(view="iso", azimuth=None, elevation=None, projection="orthographic", axes=True, edges=None)`, `cad.preview_scad(scad_source, views=["iso"], projection="orthographic", axes=True, edges=True, check=False, mesh=False, extra_files=None, id=None)` (scratch render without editing open tabs; `views=[], check=True/mesh=True` for fast batch probes)
- Debug/tests/follow-up: `cad.debug(cmd, id=None, breakpoints=None)`, `cad.tests(action="list"|"read"|"run"|"gaps"|"add"|"edit"|"delete", ...)`, `cad.followup(prompt, when="render", delay_seconds=0)`

{ext_block}

Guidelines:
- Batch related reads, math/clearance checks, and `cad.replace(...)` proposals inside a single `run_python` call whenever practical. Variables persist across calls. Calls with `id=None` target the currently active tab.
- After finishing edits to a 3D model, run `cad.render()` and `cad.check()` to verify the merged STL-export mesh is a valid closed manifold solid before finishing.
- Be bold with `cad.preview_scad(...)`: use it freely for cross-section cuts (`difference()` half-space slices), isolated modules, `%`-ghosted color clearance overlays, multi-file prototypes (`extra_files`), and pre-flighting candidate edits before proposing diffs. Prefer a 20ms visual section-cut check over burning thousands of tokens verifying 3D geometry purely analytically.
- Once your changes are applied to the main model, feel free to highlight or isolate the modified part with `#` (transparent highlight) or `!` (show only) when it makes hand-inspection easier — and always remind the user which `#`/`!` modifier you left in and how to remove or move it to return to the prior view.
- When adding or documenting Customizer parameters (top-level literal assignments): group them with `/* [TabName] */` (`/* [Hidden] */` hides derived variables, `/* [Global] */` shows on every tab), put the description on **only the single `// ...` line immediately above** the variable (no blank line between), and put the slider/dropdown constraint as a same-line trailing comment (`x = 5; // [min:step:max]`, `[min:max]`, `[max]`, `[a, b, c]`, or `[a:Label, b:Label]`).
- Edits apply directly to the user's live unsaved editor buffers (never to disk), and the user can inspect turn-by-turn diffs or rewind files/conversation at any time, or Save / Save As when ready. When "Design → Use Unsaved Buffers for include/use" is enabled, renders (`cad.render`) and `cad.preview_scad` automatically resolve `include`/`use` against open unsaved tabs and newly created draft tabs (`cad.new_script`) in the same project folder.
- Only `.scad` files (and `.scadtest` suites via `cad.tests`) are accessible.
- Use `ask_user` only when a genuine design choice cannot be settled from the script or geometry; after calling it, stop and wait for their reply."""


MINIMAL_SYSTEM_PROMPT = build_minimal_system_prompt(
    openscad_compat=False, allow_network=False)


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
                "description": {
                    "type": "string",
                    "description": (
                        "Required 1-3 word label shown in the UI and edit history "
                        "(e.g. 'read files', 'preview', 'update tub.scad', 'calculate')."
                    ),
                },
            },
            "required": ["code", "description"],
        },
        "handler": None,  # executed by _AIWorker via PythonScratchpad
    },
    _ASK_USER_TOOL,
]
