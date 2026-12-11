"""Tests for belfryscad.window.ai_sandbox -- minimalist Python scratchpad harness."""
import base64

from belfryscad.window.ai_providers import ChatMessage, estimate_context_tokens
from belfryscad.window.ai_sandbox import (
    MINIMAL_SYSTEM_PROMPT, MINIMAL_TOOLS, PythonScratchpad,
)
from belfryscad.window.ai_tools import AIToolContext, TabSnapshot


def _ctx(tmp_path, tabs=None, proposals=None, **extra):
    return AIToolContext(
        library_dir=tmp_path,
        open_tabs=tabs or [],
        on_proposal=(proposals.append if proposals is not None else None),
        **extra,
    )


def test_persistent_variables_and_repl_output(tmp_path):
    sp = PythonScratchpad()
    ctx = _ctx(tmp_path)
    r1 = sp.run("a = math.sqrt(16)\nprint('hi', a)\na + 1", ctx)
    assert "hi 4.0" in r1.text
    assert r1.text.endswith("5.0")

    r2 = sp.run("a * 10", ctx)
    assert r2.text == "40.0"

    sp.reset()
    r3 = sp.run("a", ctx)
    assert "NameError" in r3.text


def test_sandbox_blocks_os_subprocess_and_open(tmp_path):
    sp = PythonScratchpad()
    ctx = _ctx(tmp_path)

    for bad in ("import os", "import subprocess", "open('/etc/passwd')"):
        res = sp.run(bad, ctx)
        assert any(err in res.text for err in ("ImportError", "NameError")), (bad, res.text)

    ok = sp.run("import math, json\njson.dumps({'pi': round(math.pi, 2)})", ctx)
    assert '"pi": 3.14' in ok.text


def test_cad_read_replace_and_multi_view_in_one_call(tmp_path):
    proposals = []
    tabs = [TabSnapshot(2, "tub.scad", str(tmp_path / "tub.scad"), False, "w = 10;\ncube(w);\n")]
    fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
    ctx = _ctx(
        tmp_path,
        tabs=tabs,
        proposals=proposals,
        capture_view=lambda view, ov: (fake_b64, f"{view.capitalize()} view"),
    )
    sp = PythonScratchpad()
    code = (
        "src = cad.read()\n"
        "assert 'w = 10;' in src\n"
        "print(cad.replace('w = 10;', 'w = 20;', 'widen cube'))\n"
        "print(cad.view('front', projection='orthographic'))\n"
        "print(cad.view('top', projection='orthographic'))\n"
    )
    res = sp.run(code, ctx)
    assert len(proposals) == 1
    assert proposals[0].summary == "widen cube"
    assert len(res.images) == 2
    assert res.images[0].caption == "Front view"
    assert res.images[1].caption == "Top view"
    assert "[image #1 attached] Front view" in res.text
    assert "[image #2 attached] Top view" in res.text


def test_cad_render_uses_sync_render_and_wait(tmp_path):
    called = []

    def fake_render_wait(tab_id, profile, wait_s, cancel):
        called.append((tab_id, profile, wait_s))
        return {"ok": True, "error": "", "console": "Rendered OK", "geometry": "1 solid"}

    ctx = _ctx(tmp_path, render_and_wait=fake_render_wait)
    sp = PythonScratchpad()
    res = sp.run("r = cad.render(wait=5)\nprint(r['ok'], r['geometry'])", ctx)
    assert "True 1 solid" in res.text
    assert called == [(None, False, 5.0)]


def test_minimal_tools_are_tiny_and_serializable(tmp_path, monkeypatch):
    from belfryscad.window import belfryscad_wiki as bwiki
    from belfryscad.window.ai_sandbox import build_minimal_system_prompt
    monkeypatch.setattr(bwiki, "_CACHE_DIR", tmp_path / "no_cache")
    monkeypatch.setattr(bwiki, "_BUNDLE_DIR", tmp_path / "no_bundle")
    assert [t["name"] for t in MINIMAL_TOOLS] == ["run_python", "ask_user"]
    prompt = build_minimal_system_prompt(openscad_compat=False, allow_network=False)
    toks = estimate_context_tokens(
        [ChatMessage(role="user", text="hi")],
        system=prompt,
        tools=MINIMAL_TOOLS,
    )
    assert toks < 2000


def test_scratch_workspace_extra_files_and_symlinks(tmp_path):
    from pathlib import Path
    import pytest
    from belfryscad.window.ai_tools import ScratchScadWorkspace

    (tmp_path / "util.scad").write_text("module helper() { cube(1); }\n")
    (tmp_path / "main.scad").write_text("include <./util.scad>\nhelper();\n")

    with ScratchScadWorkspace(
        "use <./parts/port.scad>\ninclude <./util.scad>\nport();\n",
        near_path=str(tmp_path / "main.scad"),
        extra_files={"parts/port.scad": "module port() { cylinder(h=5, r=2); }\n"},
    ) as ws:
        entry = Path(ws.entry_path)
        assert entry.is_file()
        scratch_root = entry.parent
        assert (scratch_root / "parts" / "port.scad").is_file()
        assert (scratch_root / "util.scad").is_file()
        # Real project directory untouched
        assert not (tmp_path / "parts").exists()
    # Cleaned up on exit
    assert not entry.exists()

    # Security guards: reject non-.scad, absolute paths, and traversal
    for bad in ("notes.txt", "/tmp/evil.scad", "../escape.scad"):
        with pytest.raises(ValueError):
            with ScratchScadWorkspace("cube(1);", extra_files={bad: "x"}):
                pass


def test_cad_preview_scad_attaches_views_and_passes_extra_files(tmp_path):
    fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
    seen = {}

    def fake_preview(scad_source, views, ov, extra_files, near_path, cancel):
        seen.update(scad_source=scad_source, views=views, ov=ov,
                    extra_files=extra_files, near_path=near_path)
        return {
            "ok": True,
            "error": "",
            "console": "ECHO: 42",
            "geometry": "1 solid",
            "images": [(fake_b64, "Scratch preview — Front view"),
                       (fake_b64, "Scratch preview — Top view")],
        }

    tabs = [TabSnapshot(2, "tub.scad", str(tmp_path / "tub.scad"), False, "cube(1);")]
    ctx = _ctx(tmp_path, tabs=tabs, preview_scad=fake_preview)
    sp = PythonScratchpad()
    res = sp.run(
        "r = cad.preview_scad('use <./p.scad>\\np();', views=['front', 'top'], "
        "extra_files={'p.scad': 'module p(){cube(2);}'})\n"
        "print(r['ok'], len(r['views']), r['console'])",
        ctx,
    )
    assert "True 2 ECHO: 42" in res.text
    assert len(res.images) == 2
    assert seen["views"] == ["front", "top"]
    assert seen["extra_files"] == {"p.scad": "module p(){cube(2);}"}
    assert seen["near_path"] == str(tmp_path / "tub.scad")

    # Explicit views=[] must stay empty (geometry-only probe), not default to ["iso"].
    sp.run("cad.preview_scad('cube(1);', views=[])", ctx)
    assert seen["views"] == []


def test_extensions_doc_and_openscad_compat_prompt(tmp_path, monkeypatch):
    from belfryscad.window import belfryscad_wiki as bwiki
    from belfryscad.window.ai_sandbox import build_minimal_system_prompt

    # Populate a fake cached/bundled wiki directory so tests never hit network.
    bundle = tmp_path / "wiki"
    bundle.mkdir()
    (bundle / "_Sidebar.md").write_text(
        "- [[Home]]\n- [Language Extensions](Language-Extensions)\n- [[AI-Chat]]\n",
        encoding="utf-8",
    )
    (bundle / "Language-Extensions.md").write_text(
        "# Language Extensions\n\nIntro line one.\nIntro line two.\n\n## alpha_wrap\n\nDetails...\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(bwiki, "_BUNDLE_DIR", bundle)
    monkeypatch.setattr(bwiki, "_CACHE_DIR", tmp_path / "empty_cache")

    assert bwiki.extract_intro((bundle / "Language-Extensions.md").read_text()) == (
        "Intro line one.\nIntro line two."
    )
    assert set(bwiki.list_pages(allow_network=False)) == {
        "Home", "Language-Extensions", "AI-Chat"
    }

    default_prompt = build_minimal_system_prompt(openscad_compat=False, allow_network=False)
    assert "Intro line one." in default_prompt
    assert "Details..." not in default_prompt
    assert "cad.wiki('Language-Extensions')" in default_prompt
    assert "ask the user first via `ask_user`" in default_prompt
    assert "`#`" in default_prompt and "`!`" in default_prompt
    assert "/* [TabName] */" in default_prompt and "[min:step:max]" in default_prompt

    compat_prompt = build_minimal_system_prompt(openscad_compat=True, allow_network=False)
    assert "OpenSCAD compatibility mode is ON" in compat_prompt
    assert "Intro line one." not in compat_prompt
    assert "`#`" in compat_prompt and "`!`" in compat_prompt

    # Patch fetch_page/list_pages to offline mode for scratchpad call
    orig_fetch = bwiki.fetch_page
    orig_list = bwiki.list_pages
    monkeypatch.setattr(bwiki, "fetch_page", lambda page, **kw: orig_fetch(page, allow_network=False))
    monkeypatch.setattr(bwiki, "list_pages", lambda **kw: orig_list(allow_network=False))

    sp = PythonScratchpad()
    r_list = sp.run("cad.wiki()", _ctx(tmp_path))
    assert "Language-Extensions" in r_list.text
    r_page = sp.run("cad.wiki('Language-Extensions')", _ctx(tmp_path))
    assert "## alpha_wrap" in r_page.text


def test_scratch_workspace_nested_overlay_preserves_siblings(tmp_path):
    """Overriding a file in a subdirectory keeps untouched siblings symlinked."""
    from pathlib import Path
    from belfryscad.window.ai_tools import ScratchScadWorkspace

    (tmp_path / "common.scad").write_text("w = 10;", encoding="utf-8")
    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "port.scad").write_text("module port() { cube(1); }", encoding="utf-8")
    (parts / "driver.scad").write_text("module driver() { sphere(2); }", encoding="utf-8")
    main_file = tmp_path / "tub.scad"
    main_file.write_text("use <parts/port.scad>; use <parts/driver.scad>;", encoding="utf-8")

    with ScratchScadWorkspace(
        "use <parts/port.scad>; use <parts/driver.scad>;",
        near_path=str(main_file),
        extra_files={"parts/port.scad": "module port() { cube(99); }"},
    ) as ws:
        root = Path(ws.entry_path).parent
        assert (root / "common.scad").is_symlink()
        assert (root / "parts" / "driver.scad").is_symlink()
        assert not (root / "parts" / "port.scad").is_symlink()
        assert "cube(99)" in (root / "parts" / "port.scad").read_text(encoding="utf-8")
        assert ws.overlay_paths["parts/port.scad"] == str(root / "parts" / "port.scad")
    # Original on disk untouched.
    assert "cube(1)" in (parts / "port.scad").read_text(encoding="utf-8")


def test_collect_unsaved_overlays(tmp_path):
    from belfryscad.window.ai_tools import collect_unsaved_overlays

    other_proj = tmp_path / "other"
    other_proj.mkdir()
    proj = tmp_path / "speaker"
    proj.mkdir()
    sub = proj / "parts"
    sub.mkdir()

    tub = proj / "tub.scad"
    port = proj / "port.scad"
    clean = proj / "clean.scad"
    nested = sub / "brace.scad"
    outside = other_proj / "outside.scad"

    tabs = [
        (1, str(tub), None, None, True, "// active tab"),
        (2, str(port), None, None, True, "// dirty port"),
        (3, str(clean), None, None, False, "// clean file"),
        (4, str(nested), None, None, True, "// nested dirty"),
        (5, str(outside), None, None, True, "// outside project"),
        (6, None, "port_v2.scad", str(tub), True, "// new AI draft"),
        (7, None, "port.scad", str(tub), True, "// shadowed by real dirty port"),
        (8, None, "unrelated.scad", str(outside), True, "// draft for other project"),
    ]

    ov = collect_unsaved_overlays(tabs, near_path=str(tub), exclude_tab_id=1)
    assert set(ov.keys()) == {"port.scad", "parts/brace.scad", "port_v2.scad"}
    assert ov["port.scad"] == ("// dirty port", 2)
    assert ov["parts/brace.scad"] == ("// nested dirty", 4)
    assert ov["port_v2.scad"] == ("// new AI draft", 6)


def test_history_tracker_lifecycle():
    from belfryscad.window.ai_tools import HistoryTracker

    h = HistoryTracker()
    assert not h
    assert h.summary_label() == ""

    # Turn 1: AI edits port.scad twice in the same turn.
    h.begin_ai_turn("round the port corners", message_count=0, entry_count=0)
    h.record_ai_file_change(1, "port.scad", "r = 1;\n", "r = 2;\n", "first tweak", opened_by_ai=True)
    h.record_ai_file_change(1, "port.scad", "r = 2;\n", "r = 3;\n", "second tweak")
    h.finalize_ai_turn(message_count=4, entry_count=2)

    assert h.has_changes()
    assert len(h.turns()) == 2
    assert h.turns()[0].label == "Initial (pre-AI)"
    assert h.turns()[0].files[1] == ("port.scad", "r = 1;\n", True)
    assert h.turns()[1].files[1] == ("port.scad", "r = 3;\n", True)
    assert h.turns()[1].message_count == 4
    diff_t1 = h.diff_for(1, 1)
    assert "-r = 1;" in diff_t1 and "+r = 3;" in diff_t1

    # Manual edit by user between turns.
    snap_m = h.record_manual_change([(1, "port.scad", "r = 4;\n", False)], message_count=4, entry_count=2)
    assert snap_m is not None
    assert snap_m.kind == "manual"
    assert snap_m.index == 2
    assert "-r = 3;" in h.diff_for(2, 1, cumulative=False)
    assert "-r = 1;" in h.diff_for(2, 1, cumulative=True)
    assert "+r = 4;" in h.diff_for(2, 1, cumulative=True)

    # Disk reload of port.scad + Turn 3 AI adds a new draft tab.
    snap_r = h.record_manual_change([(1, "port.scad", "r = 1;\n", True)], message_count=4, entry_count=2)
    assert snap_r is not None and snap_r.kind == "reload"

    h.begin_ai_turn("try a draft", message_count=6, entry_count=3)
    h.record_ai_file_change(2, "port_v2.scad", None, "cube(5);\n", "new draft", opened_by_ai=True)
    h.finalize_ai_turn(message_count=10, entry_count=5)
    assert h.turns()[0].files[2] == ("port_v2.scad", None, True)
    assert h.files_changed_in_turn(4) == [2]
    assert "+cube(5);" in h.diff_for(4, 2)

    # Rewind back to Turn 1 drops manual/reload/Turn 3.
    rewound = h.rewind_to(1)
    assert rewound is not None and rewound.index == 1
    assert len(h.turns()) == 2
    assert h.snapshot_at(1).files[1][1] == "r = 3;\n"
    assert h.snapshot_at(1).files[2][1] is None


def test_isolated_eval_survives_child_sigsegv(tmp_path, monkeypatch):
    """A SIGSEGV inside the evaluator child process returns a clean error dict
    instead of crashing BelfrySCAD."""
    import os
    import pickle
    from belfryscad.window.ai_eval_worker import (
        _SubprocessBody, _SubprocessColoredBody, _SubprocessMesh,
        run_isolated_eval,
    )

    # Create a tiny helper module in tmp_path that simulates a C++ SIGSEGV.
    crash_mod = tmp_path / "fake_segv_worker.py"
    crash_mod.write_text(
        "import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)\n",
        encoding="utf-8",
    )
    entry = tmp_path / "test.scad"
    entry.write_text("cube(1);\n", encoding="utf-8")

    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}:{os.environ.get('PYTHONPATH', '')}")
    res = run_isolated_eval(str(entry), worker_module="fake_segv_worker")
    assert res["ok"] is False
    assert "SIGSEGV" in res["error"]
    assert res["bodies"] == []

    # Verify _SubprocessColoredBody round-trips through pickle cleanly.
    mesh = _SubprocessMesh(
        vert_properties=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        tri_verts=[[0, 1, 2]],
        run_original_id=[1],
        run_index=[0, 3],
    )
    cb = _SubprocessColoredBody(body=_SubprocessBody(mesh), color=(1.0, 0.0, 0.0, 1.0))
    rt = pickle.loads(pickle.dumps(cb))
    assert not rt.body.is_empty()
    assert len(rt.body.to_mesh().tri_verts) == 1
    assert rt.color == (1.0, 0.0, 0.0, 1.0)


def test_run_python_schema_requires_description():
    from belfryscad.window.ai_sandbox import MINIMAL_TOOLS
    tool = next(t for t in MINIMAL_TOOLS if t["name"] == "run_python")
    schema = tool["json_schema"]
    assert schema["required"] == ["code", "description"]
    assert "description" in schema["properties"]
    assert schema["properties"]["description"]["type"] == "string"


def test_cad_defaults_to_active_tab_not_first(tmp_path):
    from belfryscad.window.ai_sandbox import PythonScratchpad
    from belfryscad.window.ai_tools import AIToolContext, TabSnapshot

    proposals = []
    ctx = AIToolContext(
        library_dir=tmp_path,
        open_tabs=[
            TabSnapshot(id=1, name="port.scad", path=str(tmp_path / "port.scad"),
                        modified=False, text="cylinder(h=10, r=5);\n", active=False),
            TabSnapshot(id=2, name="tub.scad", path=str(tmp_path / "tub.scad"),
                        modified=False, text="cube(20);\n", active=True),
        ],
        on_proposal=proposals.append,
    )
    sp = PythonScratchpad()
    res = sp.run(
        "tabs = cad.tabs()\n"
        "src = cad.read()\n"
        "cad.replace('cube(20);', 'cube(30);', 'resize tub')\n"
        "print(tabs)\n"
        "print(src)\n",
        ctx,
    )
    assert "cube(20);" in res.text
    assert "'active': True" in res.text
    assert len(proposals) == 1
    assert proposals[0].tab_id == 2
    assert proposals[0].filename == "tub.scad"


def test_isolated_eval_deserializes_plain_dict_bodies_from_subprocess(tmp_path, monkeypatch):
    """Child invoked via `python -m` writes plain dicts so unpickling in the
    parent never fails with `Can't get attribute ... on __main__`."""
    import os
    from belfryscad.window.ai_eval_worker import run_isolated_eval

    fake_worker = tmp_path / "fake_ok_worker.py"
    fake_worker.write_text(
        "import pickle, sys\n"
        "payload = {\n"
        "    'ok': True, 'error': '', 'console': 'hi',\n"
        "    'bodies': [{\n"
        "        'vert_properties': [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],\n"
        "        'tri_verts': [[0, 1, 2]],\n"
        "        'run_original_id': [1],\n"
        "        'run_index': [0, 3],\n"
        "        'color': (0.5, 0.5, 0.5, 1.0),\n"
        "        'flat_preview': False,\n"
        "        'role': '',\n"
        "        'tri_colors': None,\n"
        "    }],\n"
        "}\n"
        "with open(sys.argv[2], 'wb') as f:\n"
        "    pickle.dump(payload, f)\n",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.scad"
    entry.write_text("cube(1);\n", encoding="utf-8")

    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}:{os.environ.get('PYTHONPATH', '')}")
    res = run_isolated_eval(str(entry), worker_module="fake_ok_worker")
    assert res["ok"] is True
    assert res["console"] == "hi"
    assert len(res["bodies"]) == 1
    cb = res["bodies"][0]
    assert not cb.body.is_empty()
    assert len(cb.body.to_mesh().tri_verts) == 1
    assert cb.color == (0.5, 0.5, 0.5, 1.0)


def test_preview_scad_forwards_check_flag(tmp_path):
    from belfryscad.window.ai_sandbox import PythonScratchpad
    from belfryscad.window.ai_tools import AIToolContext, TabSnapshot

    seen = {}

    def fake_preview(src, views, ov, extra_files, near_path, cancel):
        seen["views"] = views
        seen["ov"] = ov
        return {
            "ok": True, "error": "", "console": "",
            "geometry": "1 part", "check": "1 part(s) checked, 0 unsound.",
            "images": [],
        }

    ctx = AIToolContext(
        library_dir=tmp_path,
        open_tabs=[TabSnapshot(id=1, name="a.scad", path=None, modified=False, text="", active=True)],
        preview_scad=fake_preview,
    )
    sp = PythonScratchpad()
    res = sp.run("print(cad.preview_scad('cube(1);', views=[], check=True))", ctx)
    assert seen["views"] == []
    assert seen["ov"]["check"] is True
    assert "0 unsound" in res.text


def test_close_tab_only_closes_unsaved_ai_created_tabs(tmp_path):
    from belfryscad.window.ai_sandbox import PythonScratchpad
    from belfryscad.window.ai_tools import AIToolContext, TabSnapshot

    closed = []
    ctx = AIToolContext(
        library_dir=tmp_path,
        open_tabs=[
            TabSnapshot(id=1, name="user.scad", path=str(tmp_path / "user.scad"),
                        modified=False, text="", active=True, ai_created=False),
            TabSnapshot(id=2, name="saved_ai.scad", path=str(tmp_path / "saved_ai.scad"),
                        modified=False, text="", active=False, ai_created=True),
            TabSnapshot(id=3, name="probe.scad", path=None,
                        modified=True, text="", active=False, ai_created=True),
        ],
        close_tab=lambda tid: (closed.append(tid) or f"Closed #{tid}"),
    )
    sp = PythonScratchpad()
    r1 = sp.run("cad.close_tab(1)", ctx)
    r2 = sp.run("cad.close_tab(2)", ctx)
    r3 = sp.run("cad.close_tab(3)", ctx)
    assert "Error" in r1.text
    assert "Error" in r2.text
    assert "Closed #3" in r3.text
    assert closed == [3]


def test_cad_mesh_and_preview_mesh(tmp_path):
    from belfryscad.window.ai_sandbox import PythonScratchpad
    from belfryscad.window.ai_tools import AIToolContext, TabSnapshot

    fake_parts = [{"verts": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "tris": [[0, 1, 2]], "role": "", "flat": False}]
    ctx = AIToolContext(
        library_dir=tmp_path,
        open_tabs=[TabSnapshot(id=1, name="a.scad", path=None, modified=False, text="", active=True)],
        get_mesh=lambda: fake_parts,
        preview_scad=lambda src, views, ov, ef, np_, c: {
            "ok": True, "error": "", "console": "", "geometry": "", "images": [],
            "mesh": fake_parts if ov.get("mesh") else [],
        },
    )
    sp = PythonScratchpad()
    r1 = sp.run("m = cad.mesh(); print(len(m), len(m[0]['tris']))", ctx)
    assert r1.text.strip() == "1 1"
    r2 = sp.run("r = cad.preview_scad('cube(1);', views=[], mesh=True); print(len(r['mesh']))", ctx)
    assert r2.text.strip() == "1"

    # Render error guard refuses stale mesh.
    ctx_err = AIToolContext(
        library_dir=tmp_path,
        render_error="Parse error: unexpected EOF",
        get_mesh=lambda: fake_parts,
    )
    r3 = sp.run("cad.mesh()", ctx_err)
    assert "Error: the last render failed" in r3.text
