"""Rolling JSONL session log for AI chat turns.

Each conversation writes one JSON-lines file under the user's app log/data
directory (e.g. ~/.local/share/BelfrySCAD/ai_logs/session-YYYYMMDD-HHMMSS-<pid>.jsonl).
Files are created lazily on the first logged event and pruned to the most
recent MAX_LOG_FILES sessions so disk usage stays bounded.

Raw base64 image payloads are never written (only captions and sizes) so logs
stay small and readable when diagnosing bad tool calls or reasoning loops.
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import threading
from pathlib import Path

MAX_LOG_FILES = 30
_MAX_RESULT_CHARS = 8_000


def default_log_dir() -> Path:
    """Platform-conventional directory for AI session logs."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "BelfrySCAD" / "ai_logs"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return Path(base) / "BelfrySCAD" / "ai_logs"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "BelfrySCAD" / "ai_logs"


class AISessionLogger:
    """Append-only JSONL logger for one AI chat conversation.

    Thread-safe: called from both the GUI thread (user/proposal/error/done)
    and the AI worker thread (assistant rounds and tool results). All I/O
    errors are swallowed so logging can never disrupt a chat turn.
    """

    def __init__(self, log_dir: Path | None = None, max_files: int = MAX_LOG_FILES):
        self._dir = Path(log_dir) if log_dir is not None else default_log_dir()
        self._max_files = max(1, int(max_files))
        self._lock = threading.Lock()
        self._path: Path | None = None

    @property
    def path(self) -> Path | None:
        return self._path

    def reset(self):
        """Start a fresh session file on the next logged event."""
        with self._lock:
            self._path = None

    def log(self, event: str, **fields):
        """Append one timestamped JSON record."""
        record = {
            "ts": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "event": event,
            **fields,
        }
        try:
            line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        except Exception:      # noqa: BLE001
            return
        with self._lock:
            try:
                path = self._ensure_file()
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            except OSError:
                pass

    def log_tool_result(self, name: str, call_id: str, result):
        """Log a tool result without dumping huge strings or base64 blobs."""
        if hasattr(result, "data_b64") and hasattr(result, "caption"):
            self.log(
                "tool_result",
                name=name,
                call_id=call_id,
                kind="image",
                caption=result.caption,
                mime=getattr(result, "mime", "image/png"),
                b64_len=len(result.data_b64),
            )
            return
        text = str(result)
        truncated = len(text) > _MAX_RESULT_CHARS
        self.log(
            "tool_result",
            name=name,
            call_id=call_id,
            kind="text",
            chars=len(text),
            truncated=truncated,
            text=(text[:_MAX_RESULT_CHARS] + "…") if truncated else text,
        )

    def _ensure_file(self) -> Path:
        if self._path is not None:
            return self._path
        self._dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        candidate = self._dir / f"session-{stamp}-{os.getpid()}.jsonl"
        suffix = 1
        while candidate.exists():
            candidate = self._dir / f"session-{stamp}-{os.getpid()}-{suffix}.jsonl"
            suffix += 1
        self._path = candidate
        self._prune_old_files()
        return candidate

    def _prune_old_files(self):
        try:
            files = sorted(
                self._dir.glob("session-*.jsonl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            # Leave room for the new session file about to be written.
            keep = max(0, self._max_files - 1)
            for old in files[keep:]:
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError:
            pass
