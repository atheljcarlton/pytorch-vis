"""Bounded observations of logical values and storage, independent of rendering."""

from __future__ import annotations

import math
import weakref
from typing import Any

import torch

MAX_RENDER_ELEMENTS = 16384


def version(t: torch.Tensor) -> int | None:
    try:
        return t._version
    except RuntimeError:  # inference mode
        return None


def encode(x: Any) -> Any:
    """JSON numbers are IEEE doubles in the viewer. Preserve larger integers as decimal."""
    if isinstance(x, complex):
        return {"re": encode(x.real), "im": encode(x.imag)}
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, int) and abs(x) > 2**53 - 1:
        return str(x)
    if isinstance(x, (tuple, list)):
        return [encode(a) for a in x]
    if x is None or isinstance(x, (str, int, float)):
        return x
    return str(x)


class StorageTracker:
    """Assign serials to live StorageImpl wrappers without keeping allocations alive."""

    def __init__(self) -> None:
        self.live: dict[int, tuple[weakref.ReferenceType, str]] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.unknown: set[str] = set()

    def identify(self, t: torch.Tensor, step: int) -> str | None:
        if t.layout != torch.strided or t.is_nested or t.device.type == "meta":
            return None
        try:
            storage = t.untyped_storage()
        except (RuntimeError, NotImplementedError):
            return None
        key = id(storage)
        item = self.live.get(key)
        if item is None or item[0]() is not storage:
            sid = f"s_{len(self.records)}"
            self.live[key] = (weakref.ref(storage), sid)
            self.records[sid] = {
                "first_seen": step,
                "device": str(t.device),
                "bytes": storage.nbytes(),
                "snapshots": [],
            }
        else:
            sid = item[1]
        rec = self.records[sid]
        if rec["bytes"] != storage.nbytes():
            rec.setdefault("resize", []).append(
                {"step": step, "old": rec["bytes"], "new": storage.nbytes()}
            )
            rec["bytes"] = storage.nbytes()
        rec["last_seen"] = step
        return sid


_standalone = StorageTracker()


def sample_shape(shape: list[int], limit: int) -> tuple[list[int], list[int]]:
    # Halve the longest dimension. Logarithmic even for billion-element expansions.
    display, steps = shape.copy(), [1] * len(shape)
    if limit < 1:
        return [0] * len(shape), steps
    while math.prod(display) > limit:
        d = max(range(len(shape)), key=display.__getitem__)
        steps[d] *= 2
        display[d] = (shape[d] + steps[d] - 1) // steps[d]
    return display, steps


def offset(snapshot: dict[str, Any], coord: tuple[int, ...]) -> int | None:
    """Storage element index. Multiply by element_size for a relative byte offset."""
    if not snapshot["storage_id"]:
        return None
    if any(not 0 <= x < n for x, n in zip(coord, snapshot["shape"], strict=True)):
        raise IndexError(coord)
    return snapshot["storage_offset"] + sum(
        i * s for i, s in zip(coord, snapshot["stride"], strict=True)
    )


def _stats(x: torch.Tensor, scope: str) -> dict[str, Any]:
    values = x.abs() if x.is_complex() else x
    values = values.to(device="cpu", dtype=torch.float64).flatten()
    valid = values[torch.isfinite(values)]
    stats = dict.fromkeys(("min", "max", "mean", "std", "norm"))
    if valid.numel():
        stats.update(
            min=valid.min().item(),
            max=valid.max().item(),
            mean=encode(valid.mean().item()),
            std=encode(valid.std(unbiased=False).item()),
            norm=encode(valid.norm().item()),
        )
    return dict(stats, scope=scope, finite=valid.numel(), magnitude=x.is_complex())


@torch.no_grad()
def snapshot_tensor(
    t: torch.Tensor,
    tensor_id: str,
    name: str | None = None,
    max_elements: int = MAX_RENDER_ELEMENTS,
    *,
    tracker: StorageTracker | None = None,
    step: int = 0,
    unknown: str | None = None,
) -> dict[str, Any]:
    """Snapshot a bounded grid with original steps. None denotes an unavailable value."""
    tracker = tracker or _standalone
    sid = tracker.identify(t, step)
    dense = t.layout == torch.strided and not t.is_nested
    shape = list(t.shape) if not t.is_nested else []
    count = int(t.numel()) if not t.is_nested else 0
    display, steps = sample_shape(shape, max_elements)
    contiguous = dense and t.is_contiguous()
    fmt = "contiguous" if contiguous else "strided"
    for rank, mode in [(4, torch.channels_last), (5, torch.channels_last_3d)]:
        if dense and len(shape) == rank and t.is_contiguous(memory_format=mode):
            fmt = str(mode).removeprefix("torch.")
    snap = dict(
        id=tensor_id,
        name=name,
        shape=shape,
        numel=count,
        rank=len(shape),
        layout="nested" if t.is_nested else str(t.layout).removeprefix("torch."),
        stride=list(t.stride()) if dense else [],
        storage_id=sid,
        storage_offset=int(t.storage_offset()) if dense else None,
        element_size=t.element_size(),
        contiguous=contiguous,
        memory_format=fmt if dense else None,
        version=version(t),
        dtype=str(t.dtype).removeprefix("torch."),
        device=str(t.device),
        requires_grad=t.requires_grad,
        is_leaf=t.is_leaf,
        display_shape=display,
        sampled=math.prod(display) < count or (not max_elements and bool(count)),
        sample_steps=steps,
        values=[],
        stats={},
        consumers=[],
        producer=None,
    )
    if not count or t.is_nested:
        if t.is_nested:
            snap["unknown"] = "nested structure unavailable"
        return snap
    if not max_elements or t.device.type == "meta":
        snap["unknown"] = "snapshot budget" if not max_elements else "meta"
        return snap
    if unknown or sid in tracker.unknown:
        snap["unknown"] = unknown or "possibly uninitialized storage"
        snap["values"] = [None] * math.prod(display)
        return snap
    try:
        x = t.detach()
        if not dense:
            if (
                t._nnz() > max_elements
                or t._nnz() * max(1, math.prod(shape[t.sparse_dim() :])) > max_elements
            ):
                snap["unknown"] = "sparse structure exceeds budget"
                return snap
            if t.layout in (torch.sparse_csr, torch.sparse_csc):
                snap["compressed"] = {
                    "format": str(t.layout).removeprefix("torch."),
                    "major": (t.crow_indices() if t.layout == torch.sparse_csr else t.ccol_indices()).cpu().tolist(),
                    "minor": (t.col_indices() if t.layout == torch.sparse_csr else t.row_indices()).cpu().tolist(),
                    "values": encode(t.values().cpu().tolist()),
                }
            coo = x.to_sparse_coo()
            snap["sparse"] = dict(
                indices=coo._indices().t().cpu().tolist(),
                values=encode(coo._values().cpu().tolist()),
                implicit=0,
            )
            if count > max_elements:
                snap["unknown"] = "dense grid exceeds budget"
                return snap
            x = x.to_dense()
        if x.is_quantized:
            snap["quantization"] = {"scheme": str(x.qscheme()), "values": "dequantized"}
            if x.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                snap["quantization"].update(scale=x.q_scale(), zero_point=x.q_zero_point())
            if count > max_elements:
                snap["unknown"] = "quantized grid exceeds budget"
                return snap
            snap["integer_codes"] = x.int_repr().flatten().tolist()
            x = x.dequantize()
        view = x[tuple(slice(None, None, s) for s in steps)] if snap["sampled"] else x
        view = view.resolve_conj().resolve_neg().cpu().contiguous()
        snap["values"] = [encode(v) for v in view.reshape(-1).tolist()]
        full = count <= max(65536, max_elements)
        snap["stats"] = _stats(x if full else view, "full" if full else "sample")
        if view.numel() <= 1024 and not t.is_quantized:
            raw = view.reshape(-1).view(torch.uint8).reshape(-1, t.element_size()).tolist()
            snap["bytes_hex"] = [bytes(b).hex() for b in raw]
    except (RuntimeError, NotImplementedError, TypeError, ValueError) as exc:
        snap["unknown"] = str(exc).splitlines()[0][:150]
    return snap


def scalar(snapshot: dict[str, Any], coord: tuple[int, ...]) -> dict[str, Any]:
    """Logical and storage coordinates of a scalar, independent of sampling."""
    i = slot = 0
    captured = True
    for k, n, step, width in zip(
        coord, snapshot["shape"], snapshot["sample_steps"], snapshot["display_shape"], strict=True
    ):
        if not isinstance(k, int) or not 0 <= k < n:
            raise IndexError(coord)
        i = i * n + k
        captured &= k % step == 0
        slot = slot * width + k // step
    captured &= slot < len(snapshot["values"]) and snapshot["values"][slot] is not None
    position = offset(snapshot, coord)
    return dict(
        tensor=snapshot["id"],
        version=snapshot["version"],
        coordinate=coord,
        flat=i,
        storage_id=snapshot["storage_id"],
        offset=position,
        byte_offset=position * snapshot["element_size"] if position is not None else None,
        dtype=snapshot["dtype"],
        value=snapshot["values"][slot] if captured else None,
        captured=captured,
        producer=snapshot.get("producer"),
        consumers=snapshot.get("consumers", []),
    )
