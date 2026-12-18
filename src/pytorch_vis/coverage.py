"""Programmatic PyTorch ATen dispatcher surface discovery and machine-readable registry."""

from __future__ import annotations

import functools
from typing import Any

import torch

from .animation_ir import classify_overload


@functools.lru_cache(maxsize=1)
def discover_aten_surface() -> dict[str, Any]:
    """Enumerate installed torch.ops.aten overloads and classify support honestly."""
    try:
        from torch._decomp import decomposition_table

        decomposed = {repr(op) for op in decomposition_table.keys()}
    except Exception:
        decomposed = set()

    cuda_available = torch.cuda.is_available()
    entries: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        "scalar_exact": 0,
        "decomposed_compositional": 0,
        "specialized_symbolic": 0,
        "partial": 0,
        "captured_opaque": 0,
        "not_applicable_env": 0,
    }

    for packet_name in sorted(dir(torch.ops.aten)):
        if packet_name.startswith("_") and not hasattr(torch.ops.aten, packet_name):
            continue
        packet = getattr(torch.ops.aten, packet_name, None)
        if packet is None or not hasattr(packet, "overloads"):
            continue
        try:
            overload_names = list(packet.overloads())
        except Exception:
            continue
        for ov_name in overload_names:
            op_full = f"aten.{packet_name}.{ov_name}"
            try:
                ov = getattr(packet, ov_name)
                schema_str = str(ov._schema)
            except Exception:
                schema_str = ""
            has_decomp = op_full in decomposed or f"aten.{packet_name}" in decomposed
            info = classify_overload(op_full, has_decomposition=has_decomp)
            status = info["status"]
            # Mark CUDA/Flash-backend-only ops cleanly when CUDA is unavailable
            if (
                not cuda_available
                and ("cuda" in packet_name or "cudnn" in packet_name or "flash_attention" in packet_name)
                and "for_cpu" not in packet_name
                and status == "captured_opaque"
            ):
                status = "not_applicable_env"
            counts[status] = counts.get(status, 0) + 1
            entries.append(
                {
                    "operator": op_full,
                    "op_name": packet_name,
                    "overload": ov_name,
                    "kind": info["kind"],
                    "level": info["level"],
                    "status": status,
                    "has_pytorch_decomp": has_decomp,
                    "schema": schema_str,
                }
            )

    return {
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_available,
        "total_overloads": len(entries),
        "summary": counts,
        "entries": entries,
    }
