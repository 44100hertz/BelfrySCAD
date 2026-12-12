"""Unit tests for the diff gutter helper, AI preview revision state, and
external MCP server protocol handling."""
from __future__ import annotations

import json
from urllib.request import Request, urlopen

from belfryscad.window.ai_mcp import McpToolServer, external_mcp_tools
from belfryscad.window.ai_preview import AIPreviewState
from belfryscad.window.ai_tools import AIToolContext, TabSnapshot
from belfryscad.window.editor import compute_line_diff


def test_compute_line_diff_basic():
    base = "a = 1;\nb = 2;\nc = 3;\nd = 4;\n"
    cur = "a = 1;\nb = 20;\nd = 4;\ne = 5;\n"
    status, deleted, eof_del, replaced = compute_line_diff(base, cur)
    assert status == {1: "modified", 3: "added"}
    assert deleted == {2: ["c = 3;"]}
    assert eof_del == []
    assert replaced == {1: ["b = 2;"]}


def test_compute_line_diff_eof_delete():
    base = "a = 1;\nb = 2;\n"
    cur = "a = 1;\n"
    status, deleted, eof_del, replaced = compute_line_diff(base, cur)
    assert status == {}
    assert deleted == {}
    assert eof_del == ["b = 2;"]
    assert replaced == {}


def test_compute_line_diff_identical():
    text = "cube(10);\n"
    assert compute_line_diff(text, text) == ({}, {}, [], {})


def test_ai_preview_state_revisions():
    st = AIPreviewState(target_tab_id=1, target_name="box.scad")
    assert st.current() is None
    assert not st.can_prev()
    assert not st.can_next()

    st.push("cube(10);", summary="initial")
    st.push("cube(20);", summary="bigger")
    st.push("cube(30);", summary="biggest")
    assert st.index == 2
    assert st.can_prev()
    assert not st.can_next()

    r = st.step_prev()
    assert r is not None and r.text == "cube(20);"
    assert st.can_prev() and st.can_next()

    r = st.step_next()
    assert r is not None and r.text == "cube(30);"

    # Stepping back then pushing supersedes future revisions.
    st.step_prev()
    st.step_prev()
    assert st.current().text == "cube(10);"
    st.push("sphere(5);", summary="switch to sphere")
    assert len(st.revisions) == 2
    assert st.index == 1
    assert st.current().text == "sphere(5);"
    assert not st.can_next()


def test_external_mcp_server_roundtrip(tmp_path):
    calls: list[tuple[str, dict]] = []

    def ctx_provider():
        return AIToolContext(
            library_dir=tmp_path,
            open_tabs=[
                TabSnapshot(id=7, name="part.scad", path=None, modified=False,
                            text="cube(10);\n", active=True),
            ],
        )

    def handle_push(_ctx, args):
        calls.append(("push", args))
        return "Updated AI preview tab #8 ([AI] part.scad) — Rev 1/1."

    srv = McpToolServer(
        port=0,
        context_provider=ctx_provider,
        tools=external_mcp_tools(),
        extra_handlers={"push_preview_tab": handle_push},
    )
    srv.start()
    try:
        def post(payload: dict) -> dict:
            req = Request(
                srv.url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        init = post({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                     "params": {"protocolVersion": "2024-11-05"}})
        assert init["result"]["serverInfo"]["name"] == "belfryscad"

        ping = post({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert ping["result"] == {}

        listed = post({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        names = {t["name"] for t in listed["result"]["tools"]}
        assert "push_preview_tab" in names
        assert "close_preview_tab" in names
        assert "render_tab" in names
        assert "list_open_scripts" in names
        assert "propose_script_edit" not in names
        assert "schedule_followup" not in names

        tabs = post({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                     "params": {"name": "list_open_scripts", "arguments": {}}})
        assert "part.scad" in tabs["result"]["content"][0]["text"]

        pushed = post({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                       "params": {"name": "push_preview_tab",
                                  "arguments": {"tab_id": 7, "content": "sphere(5);"}}})
        assert pushed["result"]["isError"] is False
        assert calls == [("push", {"tab_id": 7, "content": "sphere(5);"})]
    finally:
        srv.stop()
