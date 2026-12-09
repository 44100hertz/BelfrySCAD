"""Tests for belfryscad.window.ai_log -- rolling JSONL AI session logger."""
import json
import os
import time

from belfryscad.window.ai_log import AISessionLogger
from belfryscad.window.ai_tools import ToolImage


def test_lazy_creation_and_jsonl_records(tmp_path):
    logger = AISessionLogger(log_dir=tmp_path)
    assert logger.path is None
    assert list(tmp_path.glob("*.jsonl")) == []

    logger.log("session_start", model="deepseek-v4.1-flash-1017")
    logger.log("user", text="check the port", image_count=0)
    assert logger.path is not None and logger.path.is_file()

    rows = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in rows] == ["session_start", "user"]
    assert rows[0]["model"] == "deepseek-v4.1-flash-1017"
    assert rows[1]["text"] == "check the port"
    assert all("ts" in r for r in rows)


def test_tool_result_omits_image_base64_and_truncates_large_text(tmp_path):
    logger = AISessionLogger(log_dir=tmp_path)
    logger.log_tool_result(
        "view_viewport", "call_1",
        ToolImage(data_b64="AAAA" * 1000, mime="image/png", caption="Front view"),
    )
    logger.log_tool_result("read_library_file", "call_2", "z" * 20_000)

    rows = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["kind"] == "image"
    assert rows[0]["caption"] == "Front view"
    assert rows[0]["b64_len"] == 4000
    assert "AAAA" not in logger.path.read_text(encoding="utf-8")

    assert rows[1]["kind"] == "text"
    assert rows[1]["truncated"] is True
    assert rows[1]["chars"] == 20_000
    assert len(rows[1]["text"]) < 9_000


def test_reset_starts_new_file_and_prunes_oldest(tmp_path):
    logger = AISessionLogger(log_dir=tmp_path, max_files=2)
    paths = []
    for i in range(4):
        logger.log("user", text=f"turn {i}")
        p = logger.path
        paths.append(p)
        # Ensure distinct mtimes so pruning order is deterministic.
        t = time.time() + i * 10
        os.utime(p, (t, t))
        logger.reset()

    remaining = sorted(p.name for p in tmp_path.glob("session-*.jsonl"))
    assert len(remaining) == 2
    assert paths[-1].name in remaining
    assert paths[-2].name in remaining
