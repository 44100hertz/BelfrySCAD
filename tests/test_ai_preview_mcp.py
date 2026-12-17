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
    base = "a = 1;\nb = 2;\nx = 0;\nc = 3;\nd = 4;\n"
    cur = "a = 1;\nb = 20;\nx = 0;\nd = 4;\ne = 5;\n"
    status, deleted, eof_del, replaced = compute_line_diff(base, cur)
    assert status == {1: "modified", 4: "added"}
    assert deleted == {3: ["c = 3;"]}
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
        assert "list_crash_backups" in names
        assert "read_crash_backup" in names
        assert "propose_script_edit" not in names
        assert "schedule_followup" not in names
        assert "debug_start" not in names
        assert "read_profile" not in names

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


def test_external_mcp_preserves_image_caption_and_serializes_calls(tmp_path):
    import threading
    import time
    from belfryscad.window.ai_tools import ToolImage

    in_flight = 0
    max_in_flight = 0
    gate = threading.Lock()

    def ctx_provider():
        return AIToolContext(library_dir=tmp_path)

    def handle_view(_ctx, _args):
        return ToolImage(data_b64="AAAA", caption="iso view (+X right, +Z up)")

    def handle_slow(_ctx, _args):
        nonlocal in_flight, max_in_flight
        with gate:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        time.sleep(0.08)
        with gate:
            in_flight -= 1
        return "ok"

    srv = McpToolServer(
        port=0,
        context_provider=ctx_provider,
        tools=external_mcp_tools(),
        extra_handlers={"view_viewport": handle_view, "render_tab": handle_slow},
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

        img_resp = post({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": "view_viewport", "arguments": {}}})
        content = img_resp["result"]["content"]
        assert len(content) == 2
        assert content[0] == {"type": "text", "text": "iso view (+X right, +Z up)"}
        assert content[1]["type"] == "image"
        assert content[1]["data"] == "AAAA"

        results: list[dict] = []
        threads = [
            threading.Thread(
                target=lambda i=i: results.append(
                    post({"jsonrpc": "2.0", "id": 10 + i, "method": "tools/call",
                          "params": {"name": "render_tab", "arguments": {}}})
                )
            )
            for i in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        assert len(results) == 3
        assert max_in_flight == 1
    finally:
        srv.stop()


def test_crash_backup_tools_and_tab_metadata(tmp_path):
    import os
    from belfryscad.window.ai_tools import (
        list_crash_backups, list_open_scripts, list_parameters,
        read_crash_backup, read_open_script,
    )

    bdir = tmp_path / "backups"
    bdir.mkdir()
    older = bdir / "ai-tub-backup-11111111.scad"
    newer = bdir / "ai-battbox-backup-22222222.scad"
    older.write_text("// tub speaker\ncube(10);\n", encoding="utf-8")
    newer.write_text("// 3S battery bay\nwidth = 42; // [20:100]\ncube(width);\n", encoding="utf-8")
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_700_000_100, 1_700_000_100))

    ctx = AIToolContext(
        library_dir=tmp_path,
        backups_dir=bdir,
        open_tabs=[
            TabSnapshot(id=1, name="tub.scad", path="/p/tub.scad", modified=False,
                        text="cube(10);\n", active=False),
            TabSnapshot(id=2, name="[AI] tub.scad", path=None, modified=True,
                        text="w = 20; // [10:50]\ncube(w);\n", active=True,
                        ai_created=True, ai_preview=True, target_tab_id=1,
                        target_path="/p/tub.scad", revision="2/3"),
        ],
    )

    listed = json.loads(list_crash_backups(ctx))
    assert [r["filename"] for r in listed] == [
        "ai-battbox-backup-22222222.scad",
        "ai-tub-backup-11111111.scad",
    ]
    assert listed[0]["preview"] == "// 3S battery bay"

    assert "3S battery bay" in read_crash_backup(ctx, "ai-battbox-backup-22222222.scad")
    assert read_crash_backup(ctx, "../secret.scad").startswith("Error:")
    assert read_crash_backup(ctx, "sub/file.scad").startswith("Error:")
    assert read_crash_backup(ctx, "notes.txt").startswith("Error:")

    tabs = json.loads(list_open_scripts(ctx))
    assert "ai_preview" not in tabs[0]
    assert tabs[1]["ai_preview"] is True
    assert tabs[1]["target_tab_id"] == 1
    assert tabs[1]["target_path"] == "/p/tub.scad"
    assert tabs[1]["revision"] == "2/3"

    # Active-tab default and tab_id alias
    assert "cube(w);" in read_open_script(ctx)
    assert "cube(10);" in read_open_script(ctx, tab_id=1)
    assert '"w"' in list_parameters(ctx)
    assert "no customizer parameters" in list_parameters(ctx, tab_id=1).lower()
