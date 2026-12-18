"""Operation semantics, broadcasting analysis, and animation metadata for PyTorch ATen ops."""

from __future__ import annotations

import math
from typing import Any
import torch


# Comprehensive ATen op family sets (covering torch.ops.aten.* base op names)
UNARY_OPS: set[str] = {
    "neg", "abs", "sgn", "sign", "ceil", "floor", "round", "trunc", "frac",
    "sqrt", "rsqrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
    "asinh", "acosh", "atanh", "erf", "erfc", "erfinv", "lgamma", "digamma",
    "sigmoid", "hardsigmoid", "relu", "relu6", "leaky_relu", "elu", "celu",
    "selu", "gelu", "silu", "hardswish", "mish", "softplus", "softshrink",
    "hardshrink", "tanhshrink", "hardtanh", "threshold", "prelu", "rrelu",
    "clamp", "clamp_min", "clamp_max", "clip", "logical_not", "bitwise_not",
    "isnan", "isinf", "isfinite", "isposinf", "isneginf", "nan_to_num",
    "reciprocal", "square", "conj", "real", "imag", "angle", "deg2rad", "rad2deg",
    "dropout", "native_dropout", "alpha_dropout", "feature_dropout",
    "_to_copy", "to", "type_as", "clone", "detach",
}

BINARY_BROADCAST_OPS: set[str] = {
    "add", "sub", "rsub", "mul", "div", "true_divide", "floor_divide",
    "remainder", "fmod", "pow", "float_power", "maximum", "minimum",
    "fmax", "fmin", "atan2", "hypot", "copysign", "nextafter", "heaviside",
    "eq", "ne", "lt", "le", "gt", "ge", "isclose",
    "logical_and", "logical_or", "logical_xor",
    "bitwise_and", "bitwise_or", "bitwise_xor",
    "bitwise_left_shift", "bitwise_right_shift",
    "xlogy", "logaddexp", "logaddexp2", "igamma", "igammac",
}

TERNARY_OPS: set[str] = {
    "where", "lerp", "addcmul", "addcdiv", "clamp",
}

MATMUL_OPS: set[str] = {
    "mm", "bmm", "matmul", "addmm", "baddbmm", "mv", "dot", "vdot",
    "outer", "ger", "addr", "linear", "bilinear", "_einsum", "einsum",
    "tensordot", "chain_matmul",
}

CONV_POOL_OPS: set[str] = {
    "convolution", "_convolution", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "conv_tbc", "im2col", "col2im", "unfold",
    "max_pool1d", "max_pool2d", "max_pool3d",
    "max_pool2d_with_indices", "max_pool3d_with_indices",
    "avg_pool1d", "avg_pool2d", "avg_pool3d",
    "adaptive_avg_pool1d", "adaptive_avg_pool2d", "adaptive_avg_pool3d",
    "adaptive_max_pool1d", "adaptive_max_pool2d", "adaptive_max_pool3d",
    "fractional_max_pool2d", "lp_pool2d", "upsample_nearest2d", "upsample_bilinear2d",
    "_upsample_bilinear2d_aa", "grid_sampler_2d", "affine_grid_generator",
}

SHAPE_VIEW_OPS: set[str] = {
    "view", "_unsafe_view", "reshape", "_reshape_alias", "as_strided",
    "transpose", "t", "permute", "movedim", "moveaxis", "swapaxes", "swapdims",
    "squeeze", "unsqueeze", "flatten", "unflatten", "ravel",
    "expand", "expand_as", "repeat", "repeat_interleave", "tile",
    "roll", "flip", "fliplr", "flipud", "rot90", "diag", "diagonal", "tril", "triu",
    "contiguous", "broadcast_to", "broadcast_tensors", "pixel_shuffle", "pixel_unshuffle",
}

INDEX_SLICE_OPS: set[str] = {
    "slice", "select", "narrow", "index", "index_select", "masked_select",
    "masked_fill", "masked_fill_", "take", "take_along_dim",
    "gather", "scatter", "scatter_add", "scatter_reduce", "index_put", "index_add",
    "nonzero", "topk", "sort", "argsort", "kthvalue", "median",
    "embedding", "one_hot",
}

COMBINE_OPS: set[str] = {
    "cat", "concat", "concatenate", "stack", "hstack", "vstack", "dstack",
    "column_stack", "row_stack", "block_diag", "cartesian_prod",
    "constant_pad_nd", "reflection_pad1d", "reflection_pad2d",
    "replication_pad1d", "replication_pad2d", "pad",
}

SPLIT_OPS: set[str] = {
    "split", "split_with_sizes", "unsafe_split", "unsafe_split_with_sizes",
    "chunk", "unsafe_chunk", "unbind", "tensor_split", "hsplit", "vsplit", "dsplit",
}

REDUCTION_OPS: set[str] = {
    "sum", "mean", "prod", "amax", "amin", "max", "min", "argmax", "argmin",
    "var", "var_mean", "std", "std_mean", "norm", "linalg_vector_norm",
    "linalg_matrix_norm", "cumsum", "cumprod", "cummax", "cummin",
    "all", "any", "count_nonzero", "logsumexp", "nansum", "nanmean",
    "trace", "det", "logdet", "slogdet",
}

NORM_OPS: set[str] = {
    "softmax", "_softmax", "log_softmax", "_log_softmax",
    "layer_norm", "native_layer_norm",
    "batch_norm", "native_batch_norm",
    "group_norm", "native_group_norm",
    "instance_norm", "rms_norm", "_rms_norm", "normalize",
}

ATTENTION_OPS: set[str] = {
    "scaled_dot_product_attention",
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_attention_math",
    "_scaled_dot_product_attention_math_for_mps",
}

CREATION_OPS: set[str] = {
    "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
    "empty", "empty_like", "arange", "range", "linspace", "logspace",
    "eye", "rand", "rand_like", "randn", "randn_like", "randint", "randint_like",
    "normal", "normal_", "uniform_", "bernoulli", "bernoulli_", "multinomial",
    "randperm", "tensor", "scalar_tensor", "tril_indices", "triu_indices",
}

LINALG_OPS: set[str] = {
    "linalg_qr", "linalg_svd", "_linalg_svd", "linalg_eigh", "linalg_eig",
    "linalg_cholesky", "linalg_inv", "linalg_pinv", "linalg_solve", "linalg_lstsq",
    "fft_fft", "fft_ifft", "fft_rfft", "fft_irfft", "fft_fft2", "fft_ifft2",
}


def parse_op_name(func: Any) -> tuple[str, str]:
    """Return (full_name, base_op_name) from an ATen OpOverload or callable."""
    raw = str(func)
    # e.g. 'aten.add.Tensor' -> ('aten.add.Tensor', 'add')
    parts = raw.split(".")
    if len(parts) >= 2 and parts[0] in ("aten", "prims", "torchvision"):
        base = parts[1].rstrip("_")
        return raw, base
    name = getattr(func, "__name__", raw)
    return raw, name.rstrip("_")


def compute_broadcast_plan(
    input_shapes: list[list[int]],
    input_ids: list[str],
    output_shape: list[int],
) -> dict[str, Any] | None:
    """Compute exact NumPy/PyTorch right-aligned broadcast expansion per input."""
    if not input_shapes or not output_shape:
        return None
    out_ndim = len(output_shape)
    operand_plans = []
    any_broadcast = False

    for tid, shp in zip(input_ids, input_shapes):
        pad_len = out_ndim - len(shp)
        if pad_len < 0:
            return None
        padded = [1] * pad_len + list(shp)
        broadcast_dims: list[int] = []
        repeat_factors: list[int] = []
        is_added_dim: list[bool] = []
        for dim_idx, (src_d, dst_d) in enumerate(zip(padded, output_shape)):
            if src_d == dst_d:
                repeat_factors.append(1)
                is_added_dim.append(False)
            elif src_d == 1:
                broadcast_dims.append(dim_idx)
                repeat_factors.append(dst_d)
                is_added_dim.append(dim_idx < pad_len)
                if dst_d > 1:
                    any_broadcast = True
            else:
                return None
        if pad_len > 0:
            any_broadcast = True
        operand_plans.append({
            "tensor_id": tid,
            "input_shape": list(shp),
            "padded_shape": padded,
            "broadcast_dims": broadcast_dims,
            "repeat_factors": repeat_factors,
            "added_leading_dims": pad_len,
        })

    return {
        "has_broadcast": any_broadcast,
        "target_shape": list(output_shape),
        "operands": operand_plans,
    }


def _flat_strides(shape: list[int]) -> list[int]:
    if not shape:
        return []
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * max(shape[i + 1], 1)
    return strides


def compute_shape_lineage(
    op_name: str,
    in_tensor: torch.Tensor,
    out_tensor: torch.Tensor,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    max_elements: int = 2048,
) -> dict[str, Any]:
    """Compute exact per-voxel source->destination index mapping for shape/view/permutation ops."""
    in_shape = list(in_tensor.shape)
    out_shape = list(out_tensor.shape)
    in_numel = in_tensor.numel()
    out_numel = out_tensor.numel()
    same_storage = False
    try:
        same_storage = (
            in_tensor.untyped_storage() is out_tensor.untyped_storage()
        )
    except Exception:
        pass

    info: dict[str, Any] = {
        "is_view": same_storage,
        "in_shape": in_shape,
        "out_shape": out_shape,
        "in_stride": list(in_tensor.stride()),
        "out_stride": list(out_tensor.stride()),
        "src_for_dst": None,
        "perm": None,
    }

    if out_numel == 0 or in_numel == 0 or out_numel > max_elements or in_numel > max_elements:
        return info

    # Exact index tracing using integer tag tensor!
    # Running the op or analytically mapping coordinates on integer indices [0..in_numel-1]
    # guarantees exact lineage for transpose, permute, flip, roll, expand, repeat, tile, view, reshape, slice, select!
    try:
        tag_in = torch.arange(in_numel, dtype=torch.int64, device="cpu").reshape(in_shape)
        if op_name in ("view", "_unsafe_view", "reshape", "_reshape_alias", "contiguous", "flatten", "unflatten", "squeeze", "unsqueeze", "ravel"):
            src_for_dst = tag_in.reshape(out_shape).reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name == "t":
            src_for_dst = tag_in.t().contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
            if len(in_shape) == 2:
                info["perm"] = [1, 0]
        elif op_name in ("transpose", "swapaxes", "swapdims") and len(args) >= 3:
            d0, d1 = int(args[1]), int(args[2])
            ndim = len(in_shape)
            perm = list(range(ndim))
            d0_n = d0 % ndim
            d1_n = d1 % ndim
            perm[d0_n], perm[d1_n] = perm[d1_n], perm[d0_n]
            info["perm"] = perm
            src_for_dst = tag_in.transpose(d0, d1).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name == "permute" and len(args) >= 2:
            dims = [int(d) for d in args[1]]
            info["perm"] = dims
            src_for_dst = tag_in.permute(*dims).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name in ("movedim", "moveaxis") and len(args) >= 3:
            src_d, dst_d = args[1], args[2]
            src_for_dst = tag_in.movedim(src_d, dst_d).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name in ("expand", "expand_as", "broadcast_to"):
            src_for_dst = tag_in.expand(out_shape).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name == "repeat" and len(args) >= 2:
            reps = [int(r) for r in args[1]]
            src_for_dst = tag_in.repeat(*reps).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name == "flip" and len(args) >= 2:
            dims = [int(d) for d in args[1]]
            src_for_dst = tag_in.flip(dims).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name == "roll" and len(args) >= 2:
            shifts = args[1]
            dims = args[2] if len(args) > 2 else None
            src_for_dst = tag_in.roll(shifts, dims).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name == "slice" and len(args) >= 1:
            dim = int(args[1]) if len(args) > 1 else 0
            start = args[2] if len(args) > 2 else None
            end = args[3] if len(args) > 3 else None
            step = int(args[4]) if len(args) > 4 else 1
            slc = [slice(None)] * len(in_shape)
            slc[dim] = slice(start, end, step)
            src_for_dst = tag_in[tuple(slc)].contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name == "select" and len(args) >= 3:
            dim, idx = int(args[1]), int(args[2])
            src_for_dst = tag_in.select(dim, idx).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
        elif op_name == "narrow" and len(args) >= 4:
            dim, start, length = int(args[1]), int(args[2]), int(args[3])
            src_for_dst = tag_in.narrow(dim, start, length).contiguous().reshape(-1).tolist()
            info["src_for_dst"] = src_for_dst
    except Exception:
        pass

    return info


def _sanitize_scalar(val: Any) -> Any:
    if isinstance(val, float):
        if math.isnan(val):
            return "nan"
        if math.isinf(val):
            return "-inf" if val < 0 else "inf"
        return val
    if isinstance(val, (list, tuple)):
        return [_sanitize_scalar(x) for x in val]
    return val


def sanitize_scalar_kwargs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Extract small human-readable non-tensor arguments for display."""
    out: dict[str, Any] = {}
    scalars: list[Any] = []
    for a in args:
        if isinstance(a, torch.Tensor):
            continue
        if isinstance(a, (int, float, bool, str)):
            scalars.append(_sanitize_scalar(a))
        elif isinstance(a, (list, tuple)) and all(isinstance(x, (int, float, bool)) for x in a):
            scalars.append(_sanitize_scalar(list(a)))
    if scalars:
        out["args"] = scalars[:6]
    for k, v in kwargs.items():
        if isinstance(v, (int, float, bool, str)):
            out[k] = _sanitize_scalar(v)
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (int, float, bool)) for x in v):
            out[k] = _sanitize_scalar(list(v))
        elif isinstance(v, torch.dtype):
            out[k] = str(v).replace("torch.", "")
        elif isinstance(v, torch.device):
            out[k] = str(v)
    return out


def classify_and_analyze_op(
    op_full: str,
    op_name: str,
    in_tensors: list[torch.Tensor],
    out_tensors: list[torch.Tensor],
    in_ids: list[str],
    out_ids: list[str],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Classify any PyTorch ATen op into an animation category and build rich animation metadata."""
    attrs: dict[str, Any] = {"params": sanitize_scalar_kwargs(args, kwargs)}
    out0 = out_tensors[0] if out_tensors else None
    out0_shape = list(out0.shape) if out0 is not None else []
    in_shapes = [list(t.shape) for t in in_tensors]

    # 1. Attention
    if op_name in ATTENTION_OPS:
        q = in_tensors[0] if len(in_tensors) > 0 else None
        k = in_tensors[1] if len(in_tensors) > 1 else None
        attrs["attention"] = {
            "q_shape": list(q.shape) if q is not None else [],
            "k_shape": list(k.shape) if k is not None else [],
            "is_causal": bool(kwargs.get("is_causal", False)),
        }
        return "attention", attrs

    # 2. Matmul / Contraction
    if op_name in MATMUL_OPS:
        a = in_tensors[0] if len(in_tensors) > 0 else None
        b = in_tensors[1] if len(in_tensors) > 1 else None
        # addmm has (bias, mat1, mat2)
        if op_name in ("addmm", "baddbmm") and len(in_tensors) >= 3:
            a, b = in_tensors[1], in_tensors[2]
            attrs["has_bias"] = True
            attrs["bias_id"] = in_ids[0]
        elif op_name == "linear" and len(in_tensors) >= 2:
            # linear(input, weight, bias?) -> weight is [out_features, in_features]
            attrs["is_linear"] = True
            attrs["has_bias"] = len(in_tensors) >= 3
        if a is not None and b is not None:
            attrs["matmul"] = {
                "a_shape": list(a.shape),
                "b_shape": list(b.shape),
                "out_shape": out0_shape,
            }
        return "matmul", attrs

    # 3. Convolution & Pooling
    if op_name in CONV_POOL_OPS:
        in_t = in_tensors[0] if len(in_tensors) > 0 else None
        w_t = in_tensors[1] if len(in_tensors) > 1 and "pool" not in op_name and "upsample" not in op_name else None
        attrs["conv"] = {
            "in_shape": list(in_t.shape) if in_t is not None else [],
            "weight_shape": list(w_t.shape) if w_t is not None else None,
            "out_shape": out0_shape,
            "is_pool": "pool" in op_name,
            "is_transposed": "transpose" in op_name,
            "stride": _extract_int_pair(args, kwargs, "stride"),
            "padding": _extract_int_pair(args, kwargs, "padding"),
            "dilation": _extract_int_pair(args, kwargs, "dilation"),
        }
        return "conv_pool", attrs

        # 4. Normalization / Softmax
    if op_name in NORM_OPS:
        dim = kwargs.get("dim")
        if dim is None and len(args) >= 2 and isinstance(args[1], int):
            dim = args[1]
        norm_shape = None
        if len(args) >= 2 and isinstance(args[1], (list, tuple)) and all(isinstance(x, int) for x in args[1]):
            norm_shape = list(args[1])
            if dim is None and in_shapes:
                dim = list(range(len(in_shapes[0]) - len(norm_shape), len(in_shapes[0])))
        attrs["norm"] = {
            "dim": dim,
            "normalized_shape": norm_shape,
            "in_shape": in_shapes[0] if in_shapes else [],
            "out_shape": out0_shape,
        }
        return "normalization", attrs

    # 5. Reduction
    if op_name in REDUCTION_OPS:
        dims = kwargs.get("dim")
        if dims is None and len(args) >= 2 and isinstance(args[1], (int, list, tuple)):
            dims = args[1]
        if isinstance(dims, int):
            dims = [dims]
        elif isinstance(dims, (list, tuple)):
            dims = [int(d) for d in dims]
        elif in_shapes:
            dims = list(range(len(in_shapes[0])))
        keepdim = bool(kwargs.get("keepdim", args[2] if len(args)>2 and isinstance(args[2],bool) else False))
        attrs["reduce"] = {
            "dims": dims or [],
            "keepdim": keepdim,
            "in_shape": in_shapes[0] if in_shapes else [],
            "out_shape": out0_shape,
        }
        return "reduction", attrs

    # 6. Combine (cat, stack, pad)
    if op_name in COMBINE_OPS:
        dim = kwargs.get("dim", 0)
        if isinstance(args, tuple) and len(args) >= 2 and isinstance(args[1], int):
            dim = args[1]
        combine_info: dict[str, Any] = {
            "dim": dim,
            "is_stack": "stack" in op_name,
            "is_pad": "pad" in op_name,
            "in_shapes": in_shapes,
            "out_shape": out0_shape,
        }
        if out0 is not None and out0.numel() <= 2048 and all(t.numel() <= 2048 for t in in_tensors) and in_tensors:
            try:
                if op_name == "constant_pad_nd":
                    in0 = in_tensors[0]
                    tag_in = torch.arange(in0.numel(), dtype=torch.int64, device="cpu").reshape(in0.shape)
                    pad_arg = args[1] if len(args) >= 2 and isinstance(args[1], (list, tuple)) else kwargs.get("pad")
                    if pad_arg is not None:
                        padded = torch.nn.functional.pad(tag_in, tuple(int(p) for p in pad_arg), mode="constant", value=-1)
                        combine_info["src_for_dst"] = padded.reshape(-1).tolist()
                elif op_name in ("cat", "concat", "concatenate", "stack", "hstack", "vstack", "dstack"):
                    tags = [
                        (torch.arange(t.numel(), dtype=torch.int64, device="cpu").reshape(t.shape) + (idx << 20))
                        for idx, t in enumerate(in_tensors)
                    ]
                    if op_name in ("cat", "concat", "concatenate"):
                        combined = torch.cat(tags, dim=dim)
                    elif op_name == "stack":
                        combined = torch.stack(tags, dim=dim)
                    elif op_name == "hstack":
                        combined = torch.hstack(tags)
                    elif op_name == "vstack":
                        combined = torch.vstack(tags)
                    else:
                        combined = torch.dstack(tags)
                    flat = combined.reshape(-1).tolist()
                    combine_info["src_pairs"] = [[v >> 20, v & 0xFFFFF] for v in flat]
            except Exception:
                pass
        attrs["combine"] = combine_info
        return "combine", attrs

    # 7. Split / Chunk / Unbind
    if op_name in SPLIT_OPS:
        dim = kwargs.get("dim", 0)
        if len(args) >= 3 and isinstance(args[2], int):
            dim = args[2]
        split_info: dict[str, Any] = {
            "dim": dim,
            "in_shape": in_shapes[0] if in_shapes else [],
            "out_shapes": [list(t.shape) for t in out_tensors],
        }
        if in_tensors and out_tensors and in_tensors[0].numel() <= 2048:
            try:
                in0 = in_tensors[0]
                tag_in = torch.arange(in0.numel(), dtype=torch.int64, device="cpu").reshape(in0.shape)
                if "unbind" in op_name:
                    chunks = torch.unbind(tag_in, dim=dim)
                else:
                    sizes = [t.shape[dim] for t in out_tensors]
                    chunks = torch.split(tag_in, sizes, dim=dim)
                split_info["out_src_maps"] = [c.contiguous().reshape(-1).tolist() for c in chunks]
            except Exception:
                pass
        attrs["split"] = split_info
        return "split", attrs

    # 8. Shape / View / Permutation
    if op_name in SHAPE_VIEW_OPS and in_tensors and out0 is not None:
        smap = compute_shape_lineage(op_name, in_tensors[0], out0, args, kwargs)
        if op_name in ("tril", "triu") and in_tensors[0].numel() <= 2048:
            try:
                in0 = in_tensors[0]
                tag_in = (torch.arange(in0.numel(), dtype=torch.int64, device="cpu").reshape(in0.shape) + 1)
                diag = int(args[1]) if len(args) >= 2 and isinstance(args[1], int) else int(kwargs.get("diagonal", 0))
                res_tag = torch.tril(tag_in, diagonal=diag) if op_name == "tril" else torch.triu(tag_in, diagonal=diag)
                smap["keep_src_for_dst"] = [v - 1 for v in res_tag.reshape(-1).tolist()]
            except Exception:
                pass
        attrs["shape_map"] = smap
        return "shape_view", attrs

    # 9. Indexing / Slicing / Gather / Scatter / Embedding / MaskedFill
    if op_name in INDEX_SLICE_OPS:
        if in_tensors and out0 is not None and op_name in ("slice", "select", "narrow"):
            attrs["shape_map"] = compute_shape_lineage(op_name, in_tensors[0], out0, args, kwargs)
        idx_info: dict[str, Any] = {
            "in_shapes": in_shapes,
            "out_shape": out0_shape,
        }
        try:
            if op_name == "embedding" and len(in_tensors) >= 2 and out0 is not None and out0.numel() <= 2048 and all(t.numel() <= 2048 for t in in_tensors):
                idx_t = in_tensors[1].detach().cpu().reshape(-1)
                idx_info["embed_indices"] = [int(x) for x in idx_t.tolist()]
                idx_info["embed_dim"] = int(in_tensors[0].shape[-1])
            elif op_name == "masked_fill" and len(in_tensors) >= 2 and out0 is not None and out0.numel() <= 2048 and all(t.numel() <= 2048 for t in in_tensors):
                mask_t = in_tensors[1].detach().to(torch.bool).cpu().expand(out0.shape).reshape(-1)
                idx_info["mask_bits"] = [1 if b else 0 for b in mask_t.tolist()]
                idx_info["fill_value"] = _sanitize_scalar(_extract_scalar_rhs(args))
            elif op_name == "gather" and len(in_tensors) >= 2 and out0 is not None and out0.numel() <= 2048 and all(t.numel() <= 2048 for t in in_tensors):
                in0, idx_t = in_tensors[0], in_tensors[1].detach().cpu()
                dim = int(args[1]) if len(args) >= 2 and isinstance(args[1], int) else int(kwargs.get("dim", 0))
                tag_in = torch.arange(in0.numel(), dtype=torch.int64, device="cpu").reshape(in0.shape)
                gathered = torch.gather(tag_in, dim, idx_t)
                attrs["shape_map"] = {"is_view": False, "src_for_dst": gathered.reshape(-1).tolist(), "in_shape": list(in0.shape), "out_shape": out0_shape}
            elif op_name == "index_select" and len(in_tensors) >= 2 and out0 is not None and out0.numel() <= 2048 and all(t.numel() <= 2048 for t in in_tensors):
                in0 = in_tensors[0]
                dim = int(args[1]) if len(args) >= 2 and isinstance(args[1], int) else int(kwargs.get("dim", 0))
                idx_t = in_tensors[1].detach().cpu()
                tag_in = torch.arange(in0.numel(), dtype=torch.int64, device="cpu").reshape(in0.shape)
                sel = torch.index_select(tag_in, dim, idx_t)
                attrs["shape_map"] = {"is_view": False, "src_for_dst": sel.reshape(-1).tolist(), "in_shape": list(in0.shape), "out_shape": out0_shape}
        except Exception:
            pass
        attrs["index"] = idx_info
        return "index_slice", attrs

    # 10. Ternary & Binary Broadcast / Elementwise
    if op_name in TERNARY_OPS or (op_name in BINARY_BROADCAST_OPS and len(in_tensors) >= 2):
        if out0 is not None and len(in_tensors) >= 2:
            bcast = compute_broadcast_plan(in_shapes, in_ids, out0_shape)
            if bcast:
                attrs["broadcast"] = bcast
        return "broadcast_binary", attrs

    if op_name in BINARY_BROADCAST_OPS and len(in_tensors) == 1:
        # e.g., tensor + scalar! Show scalar broadcast!
        if out0 is not None:
            attrs["scalar_rhs"] = _sanitize_scalar(_extract_scalar_rhs(args))
            attrs["broadcast"] = compute_broadcast_plan(in_shapes[:1], in_ids[:1], out0_shape)
        return "broadcast_binary", attrs

    # 11. Unary Elementwise
    if op_name in UNARY_OPS:
        return "elementwise_unary", attrs

    # 12. Creation
    if op_name in CREATION_OPS or len(in_tensors) == 0:
        attrs["creation"] = {"out_shape": out0_shape}
        return "creation", attrs

    # 13. Linalg / FFT
    if op_name in LINALG_OPS:
        return "linalg", attrs

    return "generic", attrs


def _extract_int_pair(args: tuple[Any, ...], kwargs: dict[str, Any], key: str) -> list[int] | None:
    val = kwargs.get(key)
    if val is None:
        return None
    if isinstance(val, int):
        return [val]
    if isinstance(val, (list, tuple)) and all(isinstance(x, int) for x in val):
        return list(val)
    return None


def _extract_scalar_rhs(args: tuple[Any, ...]) -> float | int | bool | None:
    for a in args[1:]:
        if isinstance(a, (int, float, bool)) and not isinstance(a, torch.Tensor):
            return a
    return None
