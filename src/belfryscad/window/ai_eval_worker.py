"""Subprocess-isolated OpenSCAD evaluator for `cad.preview_scad`.

`openscad_cpp_evaluator` / `manifold3d` is native C++; when an AI sweeps
extreme parameter combinations (e.g. `roundedRect` with radius 0 inside
`linear_extrude`), a C++ SIGSEGV/SIGABRT inside the evaluator would otherwise
take down the entire BelfrySCAD GUI process.

Running `cad.preview_scad` evaluation in a short-lived child process isolates
any native crash into a clean `{ok: False, error: "C++ evaluator crashed ..."}`
dict returned to the model, and makes cancellation/timeouts instantaneous.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import tempfile
import time


@dataclass
class _SubprocessMesh:
    vert_properties: object  # np.ndarray (N, 3+) float32/float64
    tri_verts: object        # np.ndarray (T, 3) int32/uint32
    run_original_id: object  # np.ndarray int32
    run_index: object        # np.ndarray int32


class _SubprocessBody:
    """Minimal duck-type of Evaluator's body wrapper for Renderer & exporters."""

    def __init__(self, mesh: _SubprocessMesh):
        self._mesh = mesh

    def is_empty(self) -> bool:
        return len(self._mesh.vert_properties) == 0 or len(self._mesh.tri_verts) == 0

    def to_mesh(self) -> _SubprocessMesh:
        return self._mesh


@dataclass
class _SubprocessColoredBody:
    """Picklable duck-type of ColoredBody accepted by Renderer.load_geometry
    and exporters.body_to_manifold."""
    body: _SubprocessBody
    color: object = None
    flat_preview: bool = False
    role: str = ""
    tri_colors: object = None


def _signal_description(returncode: int) -> str:
    sig = -returncode
    try:
        name = signal.Signals(sig).name
    except ValueError:
        name = f"signal {sig}"
    return f"{name} (signal {sig})"


def run_isolated_eval(
    entry_path: str,
    *,
    cancel=None,
    timeout_s: float = 60.0,
    worker_module: str = "belfryscad.window.ai_eval_worker",
) -> dict:
    """Evaluate `entry_path` in an isolated Python subprocess.

    Returns `{ok: bool, error: str, console: str, bodies: list}`.
    Never raises on C++ crashes (SIGSEGV/SIGABRT/etc.), timeouts, or cancel.
    """
    fd, out_path = tempfile.mkstemp(prefix="belfryscad_ai_eval_", suffix=".pkl")
    os.close(fd)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", worker_module, entry_path, out_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=str(Path(entry_path).resolve().parent),
        )
        deadline = time.monotonic() + max(1.0, float(timeout_s))
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                proc.kill()
                proc.wait(timeout=5)
                return {"ok": False, "error": "Canceled.", "console": "", "bodies": []}
            if time.monotonic() >= deadline:
                proc.kill()
                proc.wait(timeout=5)
                return {
                    "ok": False,
                    "error": f"Scratch evaluation timed out after {timeout_s:.0f}s.",
                    "console": "",
                    "bodies": [],
                }
            time.sleep(0.05)

        stderr_text = ""
        if proc.stderr is not None:
            try:
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
            except Exception:
                stderr_text = ""

        rc = proc.returncode
        if rc < 0:
            desc = _signal_description(rc)
            return {
                "ok": False,
                "error": (
                    f"C++ evaluator crashed with {desc} while evaluating this "
                    "scratch script — likely degenerate geometry (e.g. zero "
                    "radius or self-intersecting 2D polygon)."
                ),
                "console": stderr_text,
                "bodies": [],
            }
        if rc != 0:
            return {
                "ok": False,
                "error": stderr_text or f"Evaluator subprocess exited with code {rc}.",
                "console": "",
                "bodies": [],
            }
        try:
            with open(out_path, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict):
                raw_bodies = data.get("bodies") or []
                data["bodies"] = [
                    _deserialize_body(b) if isinstance(b, dict) else b
                    for b in raw_bodies
                ]
                return data
            return {
                "ok": False,
                "error": "Evaluator subprocess returned invalid payload.",
                "console": "",
                "bodies": [],
            }
        except Exception as e:      # noqa: BLE001
            return {
                "ok": False,
                "error": f"Failed to read evaluator subprocess output: {e}",
                "console": stderr_text,
                "bodies": [],
            }
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass


def _serialize_body(cb) -> dict | None:
    """Convert a ColoredBody to a plain picklable dict (no custom classes, so
    running this module as `__main__` never breaks unpickling in the parent)."""
    import numpy as np

    if cb.body.is_empty():
        return None
    mesh = cb.body.to_mesh()
    tri_colors = (
        np.array(cb.tri_colors, dtype=np.float32, copy=True)
        if getattr(cb, "tri_colors", None) is not None
        else None
    )
    return {
        "vert_properties": np.array(mesh.vert_properties, dtype=np.float32, copy=True),
        "tri_verts": np.array(mesh.tri_verts, dtype=np.int32, copy=True),
        "run_original_id": np.array(mesh.run_original_id, dtype=np.int32, copy=True),
        "run_index": np.array(mesh.run_index, dtype=np.int32, copy=True),
        "color": getattr(cb, "color", None),
        "flat_preview": bool(getattr(cb, "flat_preview", False)),
        "role": getattr(cb, "role", ""),
        "tri_colors": tri_colors,
    }


def _deserialize_body(d: dict) -> _SubprocessColoredBody:
    sm = _SubprocessMesh(
        vert_properties=d["vert_properties"],
        tri_verts=d["tri_verts"],
        run_original_id=d["run_original_id"],
        run_index=d["run_index"],
    )
    return _SubprocessColoredBody(
        body=_SubprocessBody(sm),
        color=d.get("color"),
        flat_preview=bool(d.get("flat_preview", False)),
        role=d.get("role", ""),
        tri_colors=d.get("tri_colors"),
    )


def _worker_main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: ai_eval_worker <entry_path> <out_pkl>", file=sys.stderr)
        return 2
    entry_path, out_path = argv[1], argv[2]
    echo_lines: list[str] = []
    try:
        from openscad_cpp_evaluator import Evaluator, to_renderable_bodies
    except ImportError:
        payload = {
            "ok": False,
            "error": "Evaluator is not available in this session.",
            "console": "",
            "bodies": [],
        }
        with open(out_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return 0

    try:
        ev = Evaluator(echo_fn=echo_lines.append)
        raw_bodies, _id_map = ev.evaluate(entry_path)
        bodies = to_renderable_bodies(raw_bodies)
        serialized = []
        for cb in bodies:
            sb = _serialize_body(cb)
            if sb is not None:
                serialized.append(sb)
        payload = {
            "ok": True,
            "error": "",
            "console": "\n".join(echo_lines),
            "bodies": serialized,
        }
    except Exception as e:      # noqa: BLE001 -- surfaced to the model
        payload = {
            "ok": False,
            "error": str(e),
            "console": "\n".join(echo_lines),
            "bodies": [],
        }

    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main(sys.argv))
