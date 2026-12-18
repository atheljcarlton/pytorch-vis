"""pytorch-vis: 3D voxel visualization engine and live retro IDE for PyTorch."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import torch
import torch.nn as nn

from .animation_ir import register_semantics
from .contractions import einsum_plan, contraction_terms, contraction_paths
from .coverage import discover_aten_surface
from .storage import offset
from .runner import run_live_code
from .server import WEB_DIR, create_app, serve_session
from .tracer import TraceSession, snapshot_tensor, trace, trace_model

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "register_semantics",
    "einsum_plan",
    "contraction_terms",
    "contraction_paths",
    "discover_aten_surface",
    "offset",
    "TraceSession",
    "trace",
    "trace_model",
    "show",
    "launch_ide",
    "export_html",
    "export_gallery",
    "run_live_code",
    "snapshot_tensor",
    "create_app",
]


def show(
    target: TraceSession | torch.Tensor | nn.Module | dict[str, torch.Tensor],
    *inputs: Any,
    backward: bool = False,
    name: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    push_only: bool = False,
) -> TraceSession:
    """Visualize a TraceSession, Tensor, dict of Tensors, or nn.Module in 3D voxels."""
    if isinstance(target, TraceSession):
        session = target
    elif isinstance(target, nn.Module):
        session = trace_model(target, *inputs, backward=backward)
    elif isinstance(target, torch.Tensor):
        session = TraceSession()
        session.watch(target, name=name or "tensor")
    elif isinstance(target, dict):
        session = TraceSession()
        for k, v in target.items():
            if isinstance(v, torch.Tensor):
                session.watch(v, name=str(k))
    else:
        raise TypeError(f"Unsupported object type for pytorch_vis.show(): {type(target)!r}")

    if push_only:
        session.push(f"http://{host}:{port}")
        return session

    if not session.push(f"http://{host}:{port}"):
        serve_session(session, host=host, port=port, open_browser=open_browser)
    return session


def launch_ide(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    initial_code: str | None = None,
) -> None:
    """Launch the live-typing 3D retro PyTorch IDE."""
    serve_session(None, host=host, port=port, open_browser=open_browser, initial_code=initial_code)


def export_html(
    session_or_dict: TraceSession | dict[str, Any],
    output_path: str | pathlib.Path,
    *,
    code: str | None = None,
) -> pathlib.Path:
    """Export a TraceSession or trace dict as a standalone interactive 3D HTML file."""
    trace_dict = (
        session_or_dict.to_dict() if isinstance(session_or_dict, TraceSession) else session_or_dict
    )
    src_code = code
    if src_code is None and isinstance(session_or_dict, TraceSession):
        src_code = session_or_dict.source_code or ""

    return _export(
        dict(mode="trace", code=src_code or "", trace=trace_dict, presets=[]), output_path
    )


def export_gallery(
    entries: list[dict[str, Any]], output_path: str | pathlib.Path, *, initial: str | None = None
) -> pathlib.Path:
    """Bundle pre-recorded, selectable examples with no code execution during playback."""
    if not entries or len(set(x["id"] for x in entries)) != len(entries):
        raise ValueError("Provide one or more uniquely identified traces")
    initial = initial or entries[0]["id"]
    if not any(x["id"] == initial for x in entries):
        raise ValueError("Initial example is missing")
    return _export(dict(mode="gallery", initial=initial, presets=entries), output_path)


def _export(data: dict[str, Any], output_path: str | pathlib.Path) -> pathlib.Path:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    css = (WEB_DIR / "style.css").read_text(encoding="utf-8")
    js_files = [
        "factorization.js",
        "lineage.js",
        "domains.js",
        "scalar_program.js",
        "inspector.js",
        "voxel_layout.js",
        "webgl_engine.js",
        "app.js",
    ]
    bundled_js = "\n".join(
        f"// === {fn} ===\n" + (WEB_DIR / fn).read_text(encoding="utf-8") for fn in js_files
    )

    bootstrap = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")

    html = html.replace(
        '<link rel="stylesheet" href="/static/style.css">',
        f"<style>\n{css}\n</style>",
    )
    html = html.replace(
        "<!-- PYTORCH_VIS_BOOTSTRAP -->",
        f"<script>window.__PYTORCH_VIS_BOOTSTRAP__ = {bootstrap};</script>",
    )
    for fn in js_files:
        html = html.replace(f'<script src="/static/{fn}"></script>', "")
    html = html.replace(
        "<!-- PYTORCH_VIS_SCRIPTS -->",
        f"<script>\n{bundled_js}\n</script>",
    )

    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
