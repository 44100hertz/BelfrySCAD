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


def test_minimal_tools_are_tiny_and_serializable():
    assert [t["name"] for t in MINIMAL_TOOLS] == ["run_python", "ask_user"]
    toks = estimate_context_tokens(
        [ChatMessage(role="user", text="hi")],
        system=MINIMAL_SYSTEM_PROMPT,
        tools=MINIMAL_TOOLS,
    )
    assert toks < 2000
