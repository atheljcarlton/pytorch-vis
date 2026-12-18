"""Fast live-IDE PyTorch code runner with AST/line-level variable and tensor correlation."""

from __future__ import annotations

import contextlib
import io
import sys
import time
import traceback
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tracer import TraceSession


SCRIPT_FILENAME = "<pytorch-vis-ide>"


def run_live_code(
    code: str,
    *,
    seed: int | None = 42,
    max_elements: int = 16384,
    max_ops: int = 1200,
    detail_store: dict[str, list] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Compile and execute PyTorch user code, returning trace + variables + stdout/errors."""
    t_start = time.perf_counter()

    # Fast syntax check first (<1ms) so typing mid-expression gives instant feedback
    try:
        compiled = compile(code, SCRIPT_FILENAME, "exec")
    except SyntaxError as exc:
        return {
            "ok": False,
            "error": {
                "type": "SyntaxError",
                "message": exc.msg or str(exc),
                "line": exc.lineno,
                "offset": exc.offset,
            },
            "stdout": "",
            "duration_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    session = TraceSession(
        source_filename=SCRIPT_FILENAME,
        source_code=code,
        max_elements=max_elements,
        max_ops=max_ops,
        **options,
    )

    # Pre-populate convenient imports so concise snippets work immediately
    env: dict[str, Any] = {
        "__name__": "__main__",
        "torch": torch,
        "nn": nn,
        "F": F,
        "pv": sys.modules.get("pytorch_vis"),
    }

    if seed is not None:
        torch.manual_seed(seed)

    stdout_buf = io.StringIO()
    seen_modules: set[int] = set()
    frame_last_line: dict[int, int] = {}

    def _scan_locals(frame_locals: dict[str, Any], line_no: int | None) -> None:
        session._paused = True
        try:
            for var_name, val in list(frame_locals.items()):
                if var_name.startswith("_") or var_name in ("torch", "nn", "F", "pv"):
                    continue
                if isinstance(val, torch.Tensor):
                    session._set_obj_name(val, var_name)
                    tid = session.register_tensor(val, name=var_name)
                    if (val.is_leaf or val.retains_grad) and val.grad is not None:
                        grad_tid = session.register_tensor(val.grad, name=f"{var_name}.grad")
                        session.tensors[tid]["grad_id"] = grad_tid
                        session.gradients[tid] = grad_tid
                elif (
                    isinstance(val, (nn.Module, torch.optim.Optimizer))
                    and var_name != "self"
                    and id(val) not in seen_modules
                ):
                    seen_modules.add(id(val))
                    session.watch(val, name=var_name)
        finally:
            session._paused = False

    def _trace_lines(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code.co_filename == SCRIPT_FILENAME:
            fid = id(frame)
            if event == "line":
                prev_line = frame_last_line.get(fid)
                if prev_line is not None:
                    _scan_locals(frame.f_locals, prev_line)
                frame_last_line[fid] = frame.f_lineno
            elif event == "return":
                _scan_locals(frame.f_locals, frame_last_line.pop(fid, frame.f_lineno))
            return _trace_lines
        return None

    old_trace = sys.gettrace()
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stdout_buf):
            with session:
                sys.settrace(_trace_lines)
                try:
                    exec(compiled, env, env)
                finally:
                    sys.settrace(old_trace)
                # Final pass to capture variables & gradients from the last line
                _scan_locals(env, None)
                for label, module in list(env.items()):
                    if isinstance(module, nn.Module):
                        session.capture_gradients(
                            {f"{label}.{k}": v for k, v in module.named_parameters()}
                        )
    except Exception as exc:
        sys.settrace(old_trace)
        tb = traceback.extract_tb(exc.__traceback__)
        err_line = None
        for frame in reversed(tb):
            if frame.filename == SCRIPT_FILENAME:
                err_line = frame.lineno
                break
        return {
            "ok": False,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "line": err_line,
            },
            "stdout": stdout_buf.getvalue(),
            "duration_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    # Summarize workspace variables for the inspector
    variables: list[dict[str, Any]] = []
    for var_name, val in env.items():
        if var_name.startswith("_") or var_name in ("torch", "nn", "F", "pv"):
            continue
        if isinstance(val, torch.Tensor):
            tid = session.register_tensor(val, name=var_name)
            snap = session.tensors[tid]
            variables.append(
                {
                    "name": var_name,
                    "kind": "tensor",
                    "tensor_id": tid,
                    "shape": snap["shape"],
                    "dtype": snap["dtype"],
                    "stride": snap["stride"],
                    "requires_grad": snap["requires_grad"],
                    "grad_id": snap.get("grad_id"),
                }
            )
        elif isinstance(val, nn.Module):
            param_count = sum(p.numel() for p in val.parameters())
            variables.append(
                {
                    "name": var_name,
                    "kind": "module",
                    "module_type": val.__class__.__name__,
                    "param_count": int(param_count),
                }
            )

    if detail_store is not None:
        detail_store.update(session.details)
    trace_data = session.to_dict()
    trace_data["variables"] = variables

    return {
        "ok": True,
        "trace": trace_data,
        "stdout": stdout_buf.getvalue(),
        "duration_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
    }
