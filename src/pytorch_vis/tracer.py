"""PyTorch execution tracer using TorchDispatchMode, nn.Module hooks, and versioned tensor snapshots."""

from __future__ import annotations

import functools
import string
import sys
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from .animation_ir import EMPTY, INITIALIZE, build_ir, coverage, schema_args
from .contractions import einsum_plan
from .ops import classify_and_analyze_op, parse_op_name


from .storage import encode, MAX_RENDER_ELEMENTS, StorageTracker, snapshot_tensor, version


def _collect_tensors(obj: Any, out: list[torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_tensors(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            _collect_tensors(x, out)


@dataclass
class TraceSession:
    """Recorded PyTorch execution trace containing tensor snapshots, ops, and module tree."""

    source_filename: str | None = None
    source_code: str | None = None
    max_elements: int = MAX_RENDER_ELEMENTS
    max_ops: int = 1200
    max_total_elements: int = 1_000_000
    include_ops: set[str] | None = None
    include_modules: tuple[str, ...] = ()
    capture_vjp: bool = False
    capture_mode: str = "full"
    record_profiler: bool = False
    storage: StorageTracker = field(default_factory=StorageTracker)
    calls: list[dict[str, Any]] = field(default_factory=list)
    vjps: list[dict[str, Any]] = field(default_factory=list)
    profiler_events: list[dict[str, Any]] = field(default_factory=list)
    skipped: int = 0
    _latest: dict = field(default_factory=dict, repr=False)
    _last_write: dict = field(default_factory=dict, repr=False)
    _hooks: set = field(default_factory=set, repr=False)
    _used: int = 0
    _gradient_owners: dict[str, str] = field(default_factory=dict, repr=False)
    _detail_used: int = 0
    retain_elements: int = 0
    details: dict[str, list] = field(default_factory=dict, repr=False)
    tensors: dict[str, dict[str, Any]] = field(default_factory=dict)
    ops: list[dict[str, Any]] = field(default_factory=list)
    named_tensors: dict[str, str] = field(default_factory=dict)
    modules: list[dict[str, Any]] = field(default_factory=list)
    gradients: dict[str, str] = field(default_factory=dict)
    phase: str = "forward"

    _version_map: dict[tuple[int, int], tuple[weakref.ref[torch.Tensor], str]] = field(
        default_factory=dict, repr=False
    )
    _obj_names: dict[int, tuple[weakref.ref[Any], str]] = field(default_factory=dict, repr=False)
    _module_stack: list[tuple[str, str]] = field(default_factory=list, repr=False)
    _tensor_seq: int = 0
    _op_seq: int = 0
    _dispatch_mode: _VisDispatchMode | None = field(default=None, repr=False)
    _profiler: Any = field(default=None, repr=False)
    _hook_handles: list[Any] = field(default_factory=list, repr=False)
    _source_lines: list[str] = field(default_factory=list, repr=False)
    _paused: bool = False

    def __post_init__(self) -> None:
        if min(self.max_elements, self.max_ops, self.max_total_elements) < 0:
            raise ValueError("Trace budgets must be nonnegative")
        if self.capture_mode == "metadata":
            self.max_elements = 0
        elif self.capture_mode == "selected":
            self.max_elements = min(self.max_elements, 256)
        elif self.capture_mode == "profile":
            self.max_elements = min(self.max_elements, 64)
            self.record_profiler = True
        if self.source_code:
            self._source_lines = self.source_code.splitlines()

    def _set_obj_name(self, obj: Any, name: str) -> None:
        try:
            self._obj_names[id(obj)] = (weakref.ref(obj), name)
        except TypeError:
            pass

    def _get_obj_name(self, obj: Any) -> str | None:
        entry = self._obj_names.get(id(obj))
        if entry is not None and entry[0]() is obj:
            return entry[1]
        return None

    def watch(self, obj: Any, name: str | None = None) -> Any:
        """Register a Tensor or nn.Module with a label and hook module layers."""
        if isinstance(obj, torch.Tensor):
            if name:
                self._set_obj_name(obj, name)
            tid = self.register_tensor(obj, name=name)
            if name:
                self.named_tensors[name] = tid
            return obj
        if isinstance(obj, torch.optim.Optimizer):
            self._hook_optimizer(obj, name or type(obj).__name__)
            return obj
        if isinstance(obj, nn.Module):
            self._hook_module(obj, prefix=name or obj.__class__.__name__)
            return obj
        return obj

    def _hook_optimizer(self, optimizer: torch.optim.Optimizer, prefix: str) -> None:
        """Scope actual optimizer steps. No reconstruction of fused updates."""

        def parameters():
            return [t for group in optimizer.param_groups for t in group["params"]]

        def before(opt, args, kwargs):
            self.capture_gradients(parameters())
            self.calls.append(
                dict(
                    name=type(opt).__name__ + ".step",
                    start=len(self.ops),
                    end=len(self.ops),
                    lr=[str(g["lr"]) for g in opt.param_groups],
                )
            )
            self.phase = "optimizer"

        def after(opt, args, kwargs):
            self.phase = "forward"
            call = next(c for c in reversed(self.calls) if c["name"].endswith(".step"))
            call["end"] = len(self.ops)
            for j, t in enumerate(parameters()):
                self.register_tensor(t)
                for key, v in opt.state.get(t, {}).items():
                    if isinstance(v, torch.Tensor):
                        self.register_tensor(v, name=f"{prefix}.{j}.{key}")

        self._hook_handles.extend(
            (optimizer.register_step_pre_hook(before), optimizer.register_step_post_hook(after))
        )

    def _hook_module(self, root: nn.Module, prefix: str) -> None:
        for mod_name, mod in root.named_modules():
            full_name = prefix if mod_name == "" else f"{prefix}.{mod_name}"
            mod_type = mod.__class__.__name__
            params = []
            for p_name, p in mod.named_parameters(recurse=False):
                label = f"{full_name}.{p_name}"
                self._set_obj_name(p, label)
                tid = self.register_tensor(p, name=label)
                self.named_tensors[label] = tid
                params.append({"name": p_name, "tensor_id": tid, "shape": list(p.shape)})

            self.modules.append(
                {
                    "path": full_name,
                    "type": mod_type,
                    "params": params,
                }
            )

            def _pre_hook(
                m: nn.Module, inp: Any, _path: str = full_name, _type: str = mod_type
            ) -> None:
                self._module_stack.append((_path, _type))

            def _post_hook(m: nn.Module, inp: Any, out: Any, _path: str = full_name) -> None:
                if self._module_stack and self._module_stack[-1][0] == _path:
                    self._module_stack.pop()
                # Name output tensor if single tensor
                if isinstance(out, torch.Tensor):
                    out_label = f"{_path}.out"
                    self._set_obj_name(out, out_label)
                    tid = self.register_tensor(out, name=out_label)
                    self.named_tensors[out_label] = tid

            self._hook_handles.append(mod.register_forward_pre_hook(_pre_hook))
            self._hook_handles.append(mod.register_forward_hook(_post_hook, always_call=True))

    def register_tensor(
        self,
        t: torch.Tensor,
        name: str | None = None,
        *,
        force_new: bool = False,
        bump: bool = False,
        inherited: int | None = None,
        unknown: str | None = None,
    ) -> str:
        """Reuse only a live snapshot of the same tensor and version."""
        paused, self._paused = self._paused, True
        try:
            ver = version(t) if inherited is None else inherited
            if bump and ver is not None:
                ver += 1  # dispatcher increments the counter after returning from our mode
            key = (id(t), ver)
            item = self._version_map.get(key)
            if item and item[0]() is t:
                cached = self.tensors[item[1]]
                writer = self._last_write.get(cached["storage_id"])
                # Inference tensors have no version counter. A write through another
                # alias still invalidates this logical snapshot.
                if writer not in (item[1], cached.get("writer_at_capture")):
                    item = None
            if not force_new and item and item[0]() is t:
                tid = item[1]
                snap = self.tensors[tid]
                if name:
                    snap["name"] = snap["name"] or name
                    self.named_tensors[name] = tid
                self._autograd(t, tid)
                return tid
            prior = self._latest.get(id(t))
            prev = prior[1] if prior and prior[0]() is t else None
            tid = f"t_{self._tensor_seq}"
            self._tensor_seq += 1
            name = name or self._get_obj_name(t)
            limit = min(self.max_elements, max(0, self.max_total_elements - self._used))
            snap = snapshot_tensor(
                t, tid, name, limit, tracker=self.storage, step=self._op_seq, unknown=unknown
            )
            snap.update(
                version=ver,
                object_id=self.tensors[prev]["object_id"] if prev else tid,
                previous=prev,
            )
            self._used += len(snap["values"])
            if (
                snap["sampled"]
                and snap["numel"] <= self.retain_elements - self._detail_used
                and not snap.get("unknown")
                and t.layout == torch.strided
            ):
                detail = snapshot_tensor(
                    t, tid, name, snap["numel"], tracker=self.storage, step=self._op_seq
                )
                if len(detail["values"]) == snap["numel"]:
                    self.details[tid] = detail["values"]
                    self._detail_used += snap["numel"]
                    snap["detail_available"] = True
            self.tensors[tid] = snap
            self._version_map[key] = self._latest[id(t)] = (weakref.ref(t), tid)
            if name:
                self.named_tensors[name] = tid
            sid = snap["storage_id"]
            if sid:
                self.storage.records[sid]["snapshots"].append(tid)
                writer = self._last_write.get(sid)
                snap["writer_at_capture"] = writer
                if prev and not force_new and writer and writer != prev:
                    snap["alias_refresh"] = writer
            if not force_new:
                self._autograd(t, tid)
            return tid
        finally:
            self._paused = paused

    def _autograd(self, t: torch.Tensor, tid: str) -> None:
        # Autograd metadata is finalized above the dispatch key.
        snap = self.tensors[tid]
        snap.update(requires_grad=t.requires_grad, is_leaf=t.is_leaf)
        node = t.grad_fn
        snap["grad_fn"] = type(node).__name__ if node else None
        if (
            not self._dispatch_mode
            or not self.capture_vjp
            or not t.requires_grad
            or tid in self._hooks
        ):
            return
        self._hooks.add(tid)

        def incoming(grad):
            gid = self.register_tensor(grad)
            snap.setdefault("incoming_grads", []).append(gid)

        self._hook_handles.append(t.register_hook(incoming))
        if node is not None:

            def contributions(grad_inputs, grad_outputs):
                def capture(group):
                    return [self.register_tensor(g) if g is not None else None for g in group]

                self.vjps.append(
                    dict(
                        tensor=tid,
                        node=type(node).__name__,
                        incoming=capture(grad_outputs),
                        contributions=capture(grad_inputs),
                    )
                )

            self._hook_handles.append(node.register_hook(contributions))

    def append_op(self, event: dict) -> None:
        event["id"] = self._op_seq
        event.setdefault("arguments", {})
        event.setdefault("writes", [])
        try:
            event["ir"] = build_ir(event, self.tensors)
        except (IndexError, ValueError, TypeError, KeyError) as exc:
            event["ir"] = dict(
                kind="opaque",
                level="unsupported",
                note=str(exc),
                stages=["observed tensors"],
                aliases=[],
                writes=event["writes"],
            )
        for tid in set(event["inputs"]):
            self.tensors[tid]["consumers"].append(self._op_seq)
        for tid in event["outputs"]:
            self.tensors[tid]["producer"] = self._op_seq
        self._op_seq += 1
        self.ops.append(event)

    def capture_gradients(self, objects: dict[str, Any] | list[torch.Tensor] | None = None) -> None:
        """Snapshot `.grad` tensors for any traced or passed tensors."""
        self._paused = True
        try:
            pairs = (
                objects.items() if isinstance(objects, dict) else ((None, v) for v in objects or [])
            )
            for name, val in pairs:
                if (
                    not isinstance(val, torch.Tensor)
                    or not (val.is_leaf or val.retains_grad)
                    or val.grad is None
                ):
                    continue
                base_tid = self.register_tensor(val, name=name)
                label = self.tensors[base_tid].get("name") or base_tid
                grad_tid = self.register_tensor(val.grad, name=f"{label}.grad")
                owner = self._gradient_owners.setdefault(grad_tid, base_tid)
                if self.tensors[owner]["object_id"] == self.tensors[base_tid]["object_id"]:
                    base_tid = owner
                self.tensors[base_tid]["grad_id"] = grad_tid
                self.gradients[base_tid] = grad_tid
        finally:
            self._paused = False

    def _find_user_line(self) -> tuple[int | None, str | None]:
        if not self.source_filename:
            return None, None
        try:
            frame = sys._getframe(2)
            depth = 0
            while frame is not None and depth < 32:
                if frame.f_code.co_filename == self.source_filename:
                    ln = frame.f_lineno
                    expr = None
                    if 1 <= ln <= len(self._source_lines):
                        expr = self._source_lines[ln - 1].strip()
                    return ln, expr
                frame = frame.f_back
                depth += 1
        except Exception:
            pass
        return None, None

    def __enter__(self) -> TraceSession:
        if self.record_profiler:
            try:
                acts = [torch.profiler.ProfilerActivity.CPU]
                if torch.cuda.is_available():
                    acts.append(torch.profiler.ProfilerActivity.CUDA)
                self._profiler = torch.profiler.profile(
                    activities=acts, record_shapes=True, profile_memory=True
                )
                self._profiler.__enter__()
            except Exception:
                self._profiler = None
        self._dispatch_mode = _VisDispatchMode(self)
        self._dispatch_mode.__enter__()
        self._function_mode = _FunctionMode(self)
        self._function_mode.__enter__()
        for ref, tid in list(self._latest.values()):
            t = ref()
            if t is not None:
                self._autograd(t, tid)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._dispatch_mode is not None:
            self._function_mode.__exit__(exc_type, exc_val, exc_tb)
            self._dispatch_mode.__exit__(exc_type, exc_val, exc_tb)
            self._dispatch_mode = None
        if self._profiler is not None:
            try:
                self._profiler.__exit__(exc_type, exc_val, exc_tb)
                avgs = self._profiler.key_averages()
                rows = []
                for ev in sorted(avgs, key=lambda r: getattr(r, "cpu_time_total", 0), reverse=True)[:48]:
                    rows.append(
                        {
                            "name": ev.key,
                            "count": int(getattr(ev, "count", 0)),
                            "cpu_time_total_us": round(float(getattr(ev, "cpu_time_total", 0.0)), 2),
                            "self_cpu_time_total_us": round(float(getattr(ev, "self_cpu_time_total", 0.0)), 2),
                            "cuda_time_total_us": round(float(getattr(ev, "device_time_total", getattr(ev, "cuda_time_total", 0.0))), 2),
                            "self_cpu_memory_bytes": int(getattr(ev, "self_cpu_memory_usage", 0)),
                            "cpu_memory_bytes": int(getattr(ev, "cpu_memory_usage", 0)),
                        }
                    )
                self.profiler_events = rows
            except Exception:
                self.profiler_events = []
            finally:
                self._profiler = None
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensors": self.tensors,
            "ops": self.ops,
            "named_tensors": self.named_tensors,
            "modules": self.modules,
            "gradients": self.gradients,
            "vjps": self.vjps,
            "calls": self.calls,
            "storages": self.storage.records,
            "coverage": coverage(self.ops, self.tensors),
            "capture_mode": self.capture_mode,
            "environment": {
                "pytorch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cpu_threads": torch.get_num_threads(),
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            },
            "profiler": self.profiler_events,
            "format": 2,
            "stats": {
                "retained_elements": self._detail_used,
                "skipped": self.skipped,
                "snapshot_elements": self._used,
                "tensor_count": len(self.tensors),
                "op_count": len(self.ops),
                "module_count": len(self.modules),
            },
        }

    def scalar(self, tensor: str, coordinate: tuple[int, ...] = ()) -> dict[str, Any]:
        """Inspect one logical scalar by snapshot ID or watched name (including unsampled slots)."""
        from .storage import scalar

        tid = tensor if tensor in self.tensors else self.named_tensors[tensor]
        snap = self.tensors[tid]
        result = scalar(snap, coordinate)
        if tid in self.details:
            result.update(value=self.details[tid][result["flat"]], captured=True)
        if snap.get("grad_id"):
            result["gradient"] = scalar(self.tensors[snap["grad_id"]], coordinate)
        return result

    def serve(self, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
        """Launch the interactive 3D retro visualizer preloaded with this trace session."""
        from .server import serve_session

        serve_session(self, host=host, port=port, open_browser=open_browser)

    def push(self, url: str = "http://127.0.0.1:8765") -> bool:
        """Push this trace session live to an already-running pytorch-vis server."""
        import json
        import urllib.request

        payload = json.dumps(self.to_dict()).encode("utf-8")
        req = urllib.request.Request(
            f"{url.rstrip('/')}/api/push",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False


class _FunctionMode(torch.overrides.TorchFunctionMode):
    """Keep high-level calls whose meaning may disappear during ATen lowering."""

    def __init__(self, session: TraceSession):
        self.session = session

    def __torch_function__(self, func, types, args=(), kwargs=None):
        s = self.session
        kwargs = kwargs or {}
        if s._paused:
            return func(*args, **kwargs)
        name = getattr(func, "__name__", "")
        before, phase = len(s.ops), s.phase
        if name in ("backward", "grad"):
            s.phase = "backward"
        operands = []
        if name == "einsum":
            _collect_tensors(args, operands)
            tids = [s.register_tensor(x) for x in operands]
        try:
            out = func(*args, **kwargs)
        finally:
            s.phase = phase
        if len(s.ops) > before:
            # Only refresh actual outputs, never invent an op from Python variable names.
            results = []
            _collect_tensors(out, results)
            for t in results:
                entry = s._latest.get(id(t))
                if entry and entry[0]() is t:
                    s.register_tensor(t)
            if name in (
                "einsum",
                "linear",
                "scaled_dot_product_attention",
                "backward",
                "grad",
                "layer_norm",
                "multi_head_attention_forward",
                "conv2d",
                "matmul",
                "softmax",
            ):
                call = dict(name=name, start=before, end=len(s.ops))
                if name == "einsum" and isinstance(out, torch.Tensor):
                    try:
                        equation = args[0]
                        if not isinstance(equation, str):
                            labels = string.ascii_uppercase + string.ascii_lowercase

                            def term(items):
                                return "".join("..." if x is Ellipsis else labels[x] for x in items)

                            equation = ",".join(term(a) for a in args[1::2])
                            if len(args) % 2:
                                equation += "->" + term(args[-1])
                        plan = einsum_plan(equation, [list(t.shape) for t in operands])
                        plan["inputs"] = tids
                        call.update(plan=plan, output=s.register_tensor(out))
                    except (ValueError, TypeError, IndexError):
                        pass
                s.calls.append(call)
                for event in s.ops[before:]:
                    event["call"] = len(s.calls) - 1
        return out


class _VisDispatchMode(TorchDispatchMode):
    """Low-overhead PyTorch ATen dispatcher that records every op & tensor transition."""

    def __init__(self, session: TraceSession) -> None:
        super().__init__()
        self.session = session

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        session = self.session
        if session._paused:
            return func(*args, **kwargs)
        op_full, op_name = parse_op_name(func)
        path = session._module_stack[-1][0] if session._module_stack else ""
        if (
            len(session.ops) >= session.max_ops
            or (session.include_ops is not None and not {op_name, op_full} & session.include_ops)
            or (
                session.include_modules
                and not any(path == m or path.startswith(m + ".") for m in session.include_modules)
            )
        ):
            session.skipped += 1
            result = func(*args, **kwargs)
            if op_name in EMPTY and isinstance(result, torch.Tensor):
                session.storage.unknown.add(session.storage.identify(result, session._op_seq))
            return result

        # Skip internal detached/noise ops if needed, keep all meaningful ops
        in_tensors: list[torch.Tensor] = []
        _collect_tensors(args, in_tensors)
        _collect_tensors(kwargs, in_tensors)

        # Snapshot input tensors BEFORE execution (crucial for in-place ops!)
        self.session._paused = True
        try:
            in_ids = [self.session.register_tensor(t) for t in in_tensors]
        finally:
            self.session._paused = False

        bound, writes = schema_args(func, args, kwargs, in_tensors, in_ids)
        write_ids = {id(t) for t in writes}
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        dt_us = (time.perf_counter() - t0) * 1_000_000.0

        # Skip noisy internal aten.t_ / empty / etc only if zero tensors
        out_tensors: list[torch.Tensor] = []
        _collect_tensors(result, out_tensors)

        if not in_tensors and not out_tensors:
            return result

        self.session._paused = True
        try:
            unknown = None
            if op_name in EMPTY or (
                op_name in ("resize", "resize_as")
                and out_tensors
                and out_tensors[0].numel() > session.tensors[in_ids[0]]["numel"]
            ):
                unknown = "uninitialized allocation or growth"
            elif op_name.endswith("_like") or op_name in {"new_full", "new_zeros", "new_ones"}:
                pass  # metadata-only creation ignores the template values
            elif any(
                session.tensors[i].get("unknown", "").startswith(("uninitialized", "possibly"))
                for i in in_ids[(1 if op_name in INITIALIZE else 0) :]
            ):
                unknown = "possibly uninitialized input"
            out_ids = []
            for t in out_tensors:
                sid = session.storage.identify(t, session._op_seq)
                if unknown and sid:
                    session.storage.unknown.add(sid)
                elif (
                    op_name in INITIALIZE
                    and sid
                    and t.is_contiguous()
                    and t.numel() * t.element_size() == t.untyped_storage().nbytes()
                ):
                    session.storage.unknown.discard(sid)
                # Differentiable views inherit the base version above the dispatch key.
                inherited = None
                if sid and id(t) not in write_ids and op_name != "set":
                    inherited = next(
                        (
                            session.tensors[k]["version"]
                            for k in in_ids
                            if session.tensors[k]["storage_id"] == sid
                        ),
                        None,
                    )
                tid = session.register_tensor(
                    t, force_new=True, bump=id(t) in write_ids, inherited=inherited, unknown=unknown
                )
                if (
                    id(t) in write_ids
                    and sid
                    and op_name not in {"t", "transpose", "squeeze", "unsqueeze", "as_strided"}
                ):
                    session._last_write[sid] = tid
                out_ids.append(tid)
            unsafe = any(session.tensors[tid].get("unknown") for tid in in_ids + out_ids)
            if (
                unsafe
                or any(t.layout != torch.strided or t.is_nested for t in in_tensors + out_tensors)
                or (writes and op_name in {"t", "transpose", "squeeze", "unsqueeze", "as_strided"})
            ):
                category, attrs = "generic", {}
            else:
                category, attrs = classify_and_analyze_op(
                    op_full=op_full,
                    op_name=op_name,
                    in_tensors=in_tensors,
                    out_tensors=out_tensors,
                    in_ids=in_ids,
                    out_ids=out_ids,
                    args=args,
                    kwargs=kwargs,
                )
            if (
                op_name in ("masked_select", "index", "index_put")
                and not unsafe
                and out_ids
                and all(t.numel() <= 2048 for t in in_tensors + out_tensors)
            ):
                try:
                    x = torch.arange(in_tensors[0].numel()).reshape(in_tensors[0].shape)
                    if op_name == "masked_select":
                        mapped = torch.masked_select(x, args[1].cpu())
                    else:
                        indices = [i.cpu() if i is not None else None for i in args[1]]
                        # Check broadcasted index volume before materializing the tag result.
                        shapes = [
                            i.shape
                            for i in indices
                            if i is not None and i.dtype not in (torch.bool, torch.uint8)
                        ]
                        if (
                            shapes
                            and torch.broadcast_shapes(*shapes).numel() * x.numel() > 4_194_304
                        ):
                            raise ValueError("Index domain exceeds budget")
                        mapped = torch.ops.aten.index.Tensor(x, indices)
                    if mapped.numel() <= 2048:
                        attrs["index_map"] = mapped.reshape(-1).tolist()
                        attrs["index_shape"] = list(mapped.shape)
                except (RuntimeError, TypeError, IndexError, ValueError):
                    pass
            if (
                op_full in ("aten.repeat_interleave.self_Tensor", "aten.repeat_interleave.self_int")
                and not unsafe
                and in_tensors
                and out_ids
                and all(t.numel() <= 2048 for t in in_tensors + out_tensors)
            ):
                try:
                    x = torch.arange(in_tensors[0].numel()).reshape(in_tensors[0].shape)
                    rep_args = [a.cpu() if isinstance(a, torch.Tensor) else a for a in args[1:]]
                    mapped = torch.repeat_interleave(x, *rep_args, **kwargs)
                    if mapped.numel() <= 2048:
                        attrs["repeat_map"] = mapped.reshape(-1).tolist()
                except (RuntimeError, TypeError, IndexError, ValueError):
                    pass
            line, expr = self.session._find_user_line()
            mod_path, mod_type = (
                self.session._module_stack[-1] if self.session._module_stack else (None, None)
            )
            phase = session.phase

            event = {
                "id": self.session._op_seq,
                "op_full": op_full,
                "arguments": bound,
                "writes": [tid for t, tid in zip(in_tensors, in_ids) if id(t) in write_ids],
                "op_name": op_name,
                "category": category,
                "inputs": in_ids,
                "outputs": out_ids,
                "module_path": mod_path,
                "module_type": mod_type,
                "phase": phase,
                "line": line,
                "expr": expr,
                "duration_us": round(dt_us, 2),
                "attrs": attrs,
            }
            if isinstance(result, (bool, int, float, complex)):
                event["scalar"] = None if unknown else encode(result)
            if torch.Tag.pointwise in getattr(func, "tags", ()):
                event["pointwise"] = True
            session.append_op(event)
        finally:
            self.session._paused = False

        return result


def trace(
    fn: Callable[..., Any] | None = None,
    *,
    max_elements: int = MAX_RENDER_ELEMENTS,
    max_ops: int = 1200,
    **options: Any,
) -> TraceSession | Callable[..., TraceSession]:
    """Create a TraceSession context manager, or trace a callable directly."""
    if fn is None:
        return TraceSession(max_elements=max_elements, max_ops=max_ops, **options)

    @functools.wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> TraceSession:
        session = TraceSession(max_elements=max_elements, max_ops=max_ops, **options)
        with session:
            out = fn(*args, **kwargs)
            if isinstance(out, torch.Tensor):
                session.watch(out, name="output")
        return session

    return _wrapper


def trace_model(
    model: nn.Module,
    *inputs: Any,
    backward: bool = False,
    max_elements: int = MAX_RENDER_ELEMENTS,
    max_ops: int = 1200,
    **options: Any,
) -> TraceSession:
    """Trace a PyTorch nn.Module forward (and optionally backward) pass."""
    session = TraceSession(max_elements=max_elements, max_ops=max_ops, **options)
    session.watch(model, name=model.__class__.__name__)
    for idx, inp in enumerate(inputs):
        if isinstance(inp, torch.Tensor):
            session.watch(inp, name=f"input_{idx}")

    with session:
        session.phase = "forward"
        out = model(*inputs)
        if isinstance(out, torch.Tensor):
            session.watch(out, name="output")
            if backward and out.requires_grad:
                loss = out.sum() if out.numel() != 1 else out
                session.phase = "backward"
                loss.backward()
                session.capture_gradients([*model.parameters(), *inputs])
    return session
