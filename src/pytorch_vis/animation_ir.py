"""Schema-bound operation registry and serializable symbolic animation IR."""

from __future__ import annotations

from typing import Any, Callable

import torch

from . import ops
from .contractions import einsum_plan
from .storage import encode

Rule = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
_CUSTOM: dict[str, Rule] = {}
EMPTY = {"empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided"}
INITIALIZE = {
    "zero",
    "fill",
    "random",
    "uniform",
    "normal",
    "exponential",
    "cauchy",
    "geometric",
    "log_normal",
    "bernoulli",
    "copy",
    "ones",
    "zeros",
    "full",
}
SOURCE = (
    EMPTY
    | INITIALIZE
    | ops.CREATION_OPS
    | {
        "poisson",
        "new_zeros",
        "new_ones",
        "new_full",
        "randperm",
        "_standard_gamma",
    }
)
MAP = (ops.SHAPE_VIEW_OPS - {"diag", "as_strided", "broadcast_tensors"}) | {
    "slice",
    "select",
    "narrow",
    "unfold",
    "clone",
    "detach",
    "alias",
    "lift_fresh",
    "copy",
    "_to_copy",
    "contiguous",
    "view_as_real",
    "view_as_complex",
    "_conj",
    "channel_shuffle",
    "diag_embed",
    "slice_copy",
    "select_copy",
    "permute_copy",
    "transpose_copy",
    "view_copy",
    "expand_copy",
    "squeeze_copy",
    "unsqueeze_copy",
}
POINT = (
    ops.UNARY_OPS
    | ops.BINARY_BROADCAST_OPS
    | ops.TERNARY_OPS
    | {
        "threshold_backward",
        "tanh_backward",
        "sigmoid_backward",
        "gelu_backward",
        "silu_backward",
        "leaky_relu_backward",
        "hardtanh_backward",
        "relu_backward",
        "elu_backward",
        "softplus_backward",
        "mse_loss_backward",
        "complex",
        "polar",
        "signbit",
        "trunc",
        "special_erfcx",
        "special_i0e",
        "i0",
        "logit",
        "erfinv",
        "sinc",
        "hypot",
        "ldexp",
        "square",
        "positive",
        "negative",
        "isreal",
        "logical_xor",
        "bitwise_xor",
        "quantize_per_tensor",
        "dequantize",
        "glu",
        "special_erf",
        "special_erfc",
        "lgamma",
        "digamma",
    }
) - {"rrelu", "prelu", "dropout", "native_dropout", "alpha_dropout", "feature_dropout"}
REDUCE = (ops.REDUCTION_OPS - {"det", "slogdet", "logdet", "linalg_matrix_norm"}) | {
    "aminmax",
    "median",
    "nanmedian",
    "mode",
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "binary_cross_entropy",
    "nll_loss_forward",
    "logcumsumexp",
}
POOL = {x for x in ops.CONV_POOL_OPS if "pool" in x and "fractional" not in x and x != "lp_pool2d"}
POOL |= {"_adaptive_avg_pool2d", "_adaptive_avg_pool3d"}
PAD = {x for x in ops.COMBINE_OPS if x.startswith(("reflection", "replication", "constant"))}
LINEAR = {
    "mm",
    "bmm",
    "matmul",
    "addmm",
    "baddbmm",
    "mv",
    "dot",
    "vdot",
    "outer",
    "ger",
    "addr",
    "linear",
    "addmv",
}
INDEX = {"gather", "index_select", "take", "embedding", "masked_fill", "index", "masked_select"}
SCATTER = {"scatter", "scatter_reduce", "scatter_add", "index_copy", "index_add", "index_fill"}


def register_semantics(overload: str, rule: Rule) -> None:
    """Register a builder (event, snapshots) -> IR overrides for one qualified overload."""
    _CUSTOM[overload] = rule


def schema_args(
    func: Any, args: tuple, kwargs: dict, tensors: list, ids: list[str]
) -> tuple[dict, list]:
    refs = {id(t): tid for t, tid in zip(tensors, ids)}

    def bind(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return {"tensor": refs[id(x)]}
        if isinstance(x, (list, tuple)):
            return [bind(z) for z in x]
        return encode(x)

    bound, writes = {}, []
    for i, arg in enumerate(func._schema.arguments):
        val = args[i] if i < len(args) else kwargs.get(arg.name, arg.default_value)
        bound[arg.name] = bind(val)
        if arg.alias_info and arg.alias_info.is_write:
            writes.extend(
                x
                for x in (val if isinstance(val, (list, tuple)) else [val])
                if isinstance(x, torch.Tensor)
            )
    return bound, writes


def _rule(op: dict, ins: list, outs: list) -> tuple[str, str, str]:
    n, key, a = op["op_name"], op["op_full"], op["arguments"]
    if key in {"aten._local_scalar_dense.default", "aten.is_coalesced.default"} and "scalar" in op:
        return "observe", "exact", "Python scalar result"
    if (
        key.startswith("aten._to_sparse")
        and ins
        and ins[0]["layout"] == "strided"
        and outs
        and outs[0].get("sparse")
    ):
        return "sparsify", "symbolic", "Logical value and observed sparse coordinates"
    if key in (
        "aten.linalg_qr.default",
        "aten._linalg_svd.default",
        "aten.linalg_cholesky_ex.default",
        "aten.cholesky.default",
        "aten.linalg_inv_ex.default",
        "aten.linalg_inv.default",
        "aten.linalg_solve_ex.default",
        "aten._linalg_solve_ex.default",
        "aten.linalg_solve.default",
        "aten.linalg_eigh.default",
        "aten._linalg_eigh.default",
        "aten.linalg_eig.default",
    ) and len(outs) >= 1:
        if len(outs) >= 2 or n in {"linalg_inv", "cholesky"}:
            return (
                "decompose",
                "partial",
                "Reconstruction identity only. No solver steps or factor lineage inferred",
            )
    if not key.startswith("aten.") or not outs:
        return "opaque", "unsupported", "External namespace or no observable tensor result"
    if n in {
        "_sparse_coo_tensor_with_dims_and_tensors",
        "_sparse_csr_tensor_unsafe",
        "_sparse_compressed_tensor_unsafe",
        "to_sparse_csr",
        "to_sparse_csc",
        "_coalesce",
        "_to_dense",
        "_sparse_addmm",
    }:
        sparse = [t for t in ins + outs if t["layout"] != "strided"]
        if sparse and all(
            t.get("sparse") and all(len(i) == t["rank"] for i in t["sparse"]["indices"])
            for t in sparse
        ):
            return "sparse", "compositional", "Sparse structural explanation. Duplicate indices add"
    if any(t["layout"] != "strided" for t in ins + outs):
        return "opaque", "partial", "Sparse or nested layout. Structure only"
    if any(
        k.startswith("out") and isinstance(v, dict) and v.get("tensor") in op["writes"]
        for k, v in a.items()
    ):
        return "opaque", "partial", "Explicit output buffer"
    if key in ("aten.view.dtype", "aten.view_copy.dtype"):
        return "bytes", "symbolic", "Byte overlap in logical source storage"
    if n == "where" and "self" not in a:
        return "opaque", "partial", "Coordinate extraction"
    if n == "narrow" and isinstance(a.get("start"), dict):
        return "opaque", "partial", "Tensor-valued narrow start"
    if key == "aten.repeat_interleave.Tensor":
        return "repeats", "symbolic", "Prefix counts determine the repeated index"
    if n == "repeat_interleave":
        if op["attrs"].get("repeat_map"):
            return "map", "exact", "Element repetition via observed index map"
        return "opaque", "partial", "Repeat map unavailable or exceeds budget"
    if n in MAP:
        return "map", "exact", ""
    if n == "fill" and isinstance(a.get("value"), dict):
        return "point", "exact", "Fill from scalar tensor"
    if n == "normal" and op["writes"] and len(ins) == 1:
        return "source", "exact", "Observed draw only. No RNG replay"
    if n in SOURCE:
        if n in {"normal", "bernoulli", "multinomial", "poisson", "_standard_gamma"} and ins:
            return "source", "partial", "Observed sample. Distribution dependencies omitted"
        return "source", "exact", "Observed output only" if n not in EMPTY else "Uninitialized"
    if n == "index_put" and "index_map" in op["attrs"]:
        return "scatter", "symbolic", "Index domain recorded by logical tags"
    if n in {
        "embedding_dense_backward",
        "max_pool2d_with_indices_backward",
        "max_pool3d_with_indices_backward",
        "slice_backward",
        "select_backward",
    }:
        return "backscatter", "symbolic", "Scatter incoming gradients into input coordinates"
    if n == "nonzero" and len(outs) == 1:
        return "nonzero", "symbolic", "Row-major nonzero prefix"
    if n == "native_dropout":
        return "dropout", "compositional", "Observed Bernoulli mask"
    if n in INDEX:
        if n in ("index", "masked_select") and not op["attrs"].get("index_map"):
            return "opaque", "partial", "Index map unavailable or exceeds budget"
        if n in ("masked_select", "index"):
            return (
                "index",
                "symbolic",
                "Exact selected data. Mask references describe the selection domain",
            )
        return "index", "exact", ""
    if n in SCATTER:
        return "scatter", "symbolic", "Competing replacements have no inferred winner"
    if n in {"sort", "topk", "kthvalue"} and len(outs) == 2:
        return "order", "exact", "Observed indices select winners"
    if (
        n
        in {
            "cat",
            "stack",
            "hstack",
            "vstack",
            "dstack",
            "column_stack",
            "row_stack",
            "split",
            "split_with_sizes",
            "chunk",
            "unsafe_chunk",
            "tensor_split",
            "hsplit",
            "vsplit",
            "dsplit",
            "unbind",
            "unsafe_split",
            "unsafe_split_with_sizes",
        }
        | PAD
    ):
        return "assemble", "exact", ""
    if n in {"max", "min"} and len(ins) == 2:
        return "point", "exact", ""
    if n == "glu" and len(ins) == 1 and len(outs) == 1:
        return "point", "exact", "Gated linear unit"
    if (
        n in POINT
        and len(outs) == 1
        and ops.compute_broadcast_plan([x["shape"] for x in ins], op["inputs"], outs[0]["shape"])
        is not None
    ):
        return "point", "exact", ""
    if n in POINT and all(not t["shape"] for t in ins + outs):
        return "point", "exact", ""
    if n in LINEAR:
        return "contract", "compositional", "Conceptual product and sum order"
    if n in {
        "nll_loss_forward",
        "nll_loss2d_forward",
        "nll_loss_backward",
        "nll_loss2d_backward",
        "binary_cross_entropy",
        "binary_cross_entropy_backward",
    }:
        return (
            "loss",
            "compositional",
            "Class or element contributions with the specified reduction",
        )
    if n == "convolution_backward" and not a.get("transposed"):
        return "conv_vjp", "compositional", "Gradient products by spatial index"
    if n in {"native_layer_norm_backward", "native_batch_norm_backward"}:
        return "norm_vjp", "compositional", "VJP using the saved normalization statistics"
    if n in {"im2col", "col2im"}:
        return "patch", "exact", "Strided window coordinates"
    if n in {"grid_sampler_2d", "grid_sampler_3d"} and a.get("interpolation_mode") in (0, 1):
        return "grid", "compositional", "Grid coordinates and boundary weights"
    if n in {"masked_scatter", "bucketize", "searchsorted"} and not a.get("sorter"):
        return "route", "symbolic", "Observed mask or ordered comparison domain"
    if n in {"_prelu_kernel", "_prelu_kernel_backward"}:
        return "prelu", "compositional", "Channel-wise slope"
    if n in REDUCE:
        if n == "nll_loss_forward" or (
            len(ins) > 1 and n not in {"mse_loss", "l1_loss", "smooth_l1_loss"}
        ):
            return "opaque", "partial", "Weighted or indexed loss"
        return "scan" if "cum" in n else "reduce", "symbolic", ""
    if n in {
        "_softmax",
        "softmax",
        "_log_softmax",
        "log_softmax",
        "_safe_softmax",
        "_softmax_backward_data",
        "_log_softmax_backward_data",
    }:
        return "softmax", "compositional", "Conceptual normalization"
    if n in {
        "native_layer_norm",
        "layer_norm",
        "native_group_norm",
        "native_batch_norm",
        "rms_norm",
        "_rms_norm",
        "instance_norm",
    }:
        return "normalize", "compositional", "Conceptual statistics and affine map"
    if n in POOL or n in {"convolution", "_convolution", "conv1d", "conv2d", "conv3d"}:
        return "window", "compositional", "Conceptual receptive field"
    if n in {
        "upsample_nearest1d",
        "upsample_nearest2d",
        "upsample_nearest3d",
        "upsample_linear1d",
        "upsample_bilinear2d",
        "upsample_trilinear3d",
    }:
        return "interpolate", "compositional", "Conceptual sample weights"
    if n in {
        "_scaled_dot_product_flash_attention_for_cpu",
        "scaled_dot_product_attention",
    } and not a.get("dropout_p"):
        return "attention", "compositional", "Conceptual attention. Backend internals unobserved"
    if n in {"_fft_c2c", "_fft_r2c", "_fft_c2r"}:
        return "fourier", "compositional", "Direct DFT identity. FFT schedule unobserved"
    if n.startswith(("linalg_", "_linalg_")) or n in ops.LINALG_OPS:
        return "opaque", "partial", "Numerical result only. Backend algorithm unobserved"
    if n == "as_strided":
        return "bytes", "symbolic", "Overlapping storage references, possibly outside input view"
    if (
        op.get("pointwise")
        and not op["writes"]
        and len(outs) == 1
        and ins
        and ops.compute_broadcast_plan([x["shape"] for x in ins], op["inputs"], outs[0]["shape"])
    ):
        return (
            "point",
            "symbolic",
            "Dispatcher pointwise tag. Formula represented by the operator call",
        )
    return "opaque", "unsupported", "No scalar rule for this overload"


STAGES = {
    "observe": ["read", "return"],
    "conv_vjp": ["align gradients", "multiply", "accumulate"],
    "norm_vjp": ["saved statistics", "center gradients", "rescale"],
    "loss": ["select", "weight", "reduce"],
    "patch": ["window", "map", "accumulate"],
    "grid": ["unnormalize", "boundary", "weight", "interpolate"],
    "route": ["test", "locate", "select"],
    "prelu": ["branch", "scale"],
    "sparsify": ["coordinate", "store"],
    "repeats": ["count", "prefix", "index"],
    "decompose": ["observed factors", "reconstruct", "compare"],
    "lookup": ["dependencies", "result"],
    "backscatter": ["incoming gradient", "route", "accumulate"],
    "sparse": ["coordinates", "stored values", "accumulate"],
    "nonzero": ["test", "count prefix", "coordinates"],
    "dropout": ["mask", "scale"],
    "source": ["allocate", "observe"],
    "map": ["read", "reindex", "result"],
    "bytes": ["storage", "reinterpret"],
    "index": ["read index", "select", "result"],
    "order": ["compare", "select index", "result"],
    "assemble": ["partition", "place", "result"],
    "contract": ["align", "multiply", "sum", "result"],
    "scan": ["prefix", "accumulate", "result"],
    "reduce": ["group", "reduce", "result"],
    "window": ["window", "aggregate", "result"],
    "scatter": ["route", "resolve writes", "result"],
    "point": ["align", "apply", "result"],
    "softmax": ["max", "subtract", "exp", "sum", "broadcast", "normalize"],
    "normalize": ["group", "mean", "variance", "scale", "affine"],
    "attention": ["score", "scale / mask", "softmax", "weight values", "sum"],
    "interpolate": ["neighbors", "weight", "sum"],
    "fourier": ["domain", "transform"],
    "opaque": ["observed tensors"],
}


def linear_plan(n: str, inputs: list) -> dict:
    start = int(n in {"addmm", "baddbmm", "addr", "addmv"})
    x, y = inputs[start : start + 2]
    left = "...ik" if x["rank"] > 1 else "k"
    right = "...kj" if y["rank"] > 1 else "k"
    if n == "linear":
        right = "jk"
    eq = (
        left
        + ","
        + right
        + "->..."
        + ("i" if x["rank"] > 1 else "")
        + ("j" if y["rank"] > 1 else "")
    )
    if n in {"outer", "ger", "addr"}:
        eq = "i,j->ij"
    plan = einsum_plan(eq, [x["shape"], y["shape"]])
    plan["inputs"] = [x["id"], y["id"]]
    if start or len(inputs) > 2:
        plan["bias"] = inputs[0 if start else 2]["id"]
    return plan


def build_ir(op: dict, tensors: dict) -> dict:
    ins, outs = [[tensors[k] for k in op[side]] for side in ("inputs", "outputs")]
    kind, level, note = _rule(op, ins, outs)
    ir = dict(
        version=1,
        kind=kind,
        level=level,
        note=note,
        sampled=any(x["sampled"] for x in ins + outs),
        aliases=[
            [x["id"], y["id"]]
            for y in outs
            for x in ins
            if x["storage_id"] and x["storage_id"] == y["storage_id"]
        ],
        writes=op["writes"],
    )
    if kind == "contract":
        ir["plan"] = linear_plan(op["op_name"], ins)
    if op["op_full"] in _CUSTOM:
        ir.update(_CUSTOM[op["op_full"]](op, tensors))
    ir.setdefault("stages", STAGES[ir["kind"]])
    if kind == "source" and op["writes"]:
        ir["stages"] = ["destination", "write"]
    if op["op_name"] == "_fft_c2r":
        ir.update(
            level="symbolic", note="Hermitian half-spectrum domain. Backend schedule unobserved"
        )
    if "backward" in op["op_name"] and kind == "softmax":
        ir["stages"] = ["read gradients", "reduce", "local VJP"]
    return ir


def classify_overload(op_full: str, *, has_decomposition: bool = False) -> dict[str, str]:
    """Static dispatcher-level semantic classification for an ATen overload."""
    _, _, rest = op_full.partition(".")
    op_name, _, _ = rest.partition(".")
    if not op_full.startswith("aten."):
        return dict(operator=op_full, op_name=op_name or op_full, kind="opaque", level="unsupported", status="unsupported")
    if op_name in MAP or op_full in ("aten.view.dtype", "aten.view_copy.dtype"):
        kind, level = ("bytes", "symbolic") if "dtype" in op_full else ("map", "exact")
    elif op_name in SOURCE:
        kind, level = "source", "exact"
    elif op_name in POINT:
        kind, level = "point", "exact"
    elif op_name in LINEAR:
        kind, level = "contract", "compositional"
    elif op_name in REDUCE:
        kind, level = ("scan" if "cum" in op_name else "reduce"), "symbolic"
    elif op_name in INDEX:
        kind, level = "index", ("symbolic" if op_name in ("index", "masked_select") else "exact")
    elif op_name in SCATTER or op_name == "index_put":
        kind, level = "scatter", "symbolic"
    elif op_name in {"sort", "topk", "kthvalue"}:
        kind, level = "order", "exact"
    elif op_name in {"cat", "stack", "hstack", "vstack", "dstack", "column_stack", "row_stack", "split", "split_with_sizes", "chunk", "unsafe_chunk", "tensor_split", "hsplit", "vsplit", "dsplit", "unbind", "unsafe_split", "unsafe_split_with_sizes"} | PAD:
        kind, level = "assemble", "exact"
    elif op_name in POOL or op_name in {"convolution", "_convolution", "conv1d", "conv2d", "conv3d"}:
        kind, level = "window", "compositional"
    elif op_name in {"_softmax", "softmax", "_log_softmax", "log_softmax", "_safe_softmax", "_softmax_backward_data", "_log_softmax_backward_data"}:
        kind, level = "softmax", "compositional"
    elif op_name in {"native_layer_norm", "layer_norm", "native_group_norm", "native_batch_norm", "rms_norm", "_rms_norm", "instance_norm"}:
        kind, level = "normalize", "compositional"
    elif op_name in {"_scaled_dot_product_flash_attention_for_cpu", "scaled_dot_product_attention"}:
        kind, level = "attention", "compositional"
    elif op_name in {"_fft_c2c", "_fft_r2c", "_fft_c2r"}:
        kind, level = "fourier", "compositional"
    elif op_name in {"linalg_qr", "_linalg_svd", "linalg_cholesky_ex", "cholesky", "linalg_inv_ex", "linalg_inv", "linalg_solve_ex", "linalg_eigh", "linalg_eig"}:
        kind, level = "decompose", "partial"
    elif op_name in {"im2col", "col2im"}:
        kind, level = "patch", "exact"
    elif op_name in {"grid_sampler_2d", "grid_sampler_3d"}:
        kind, level = "grid", "compositional"
    elif op_name in {"native_dropout"}:
        kind, level = "dropout", "compositional"
    elif op_name in {"_sparse_coo_tensor_with_dims_and_tensors", "_sparse_csr_tensor_unsafe", "_sparse_compressed_tensor_unsafe", "to_sparse_csr", "to_sparse_csc", "_coalesce", "_to_dense", "_sparse_addmm"}:
        kind, level = "sparse", "compositional"
    elif op_name in {"embedding_dense_backward", "max_pool2d_with_indices_backward", "max_pool3d_with_indices_backward", "slice_backward", "select_backward"}:
        kind, level = "backscatter", "symbolic"
    elif op_name in {"convolution_backward", "native_layer_norm_backward", "native_batch_norm_backward", "nll_loss_forward", "nll_loss2d_forward", "nll_loss_backward", "nll_loss2d_backward", "binary_cross_entropy", "binary_cross_entropy_backward", "_prelu_kernel", "_prelu_kernel_backward"}:
        kind, level = "specialized", "compositional"
    elif op_name in {"upsample_nearest1d", "upsample_nearest2d", "upsample_nearest3d", "upsample_linear1d", "upsample_bilinear2d", "upsample_trilinear3d"}:
        kind, level = "interpolate", "compositional"
    elif op_name.startswith(("linalg_", "_linalg_")) or op_name in ops.LINALG_OPS:
        kind, level = "opaque", "partial"
    elif op_full in _CUSTOM:
        kind, level = "custom", "exact"
    else:
        kind, level = "opaque", ("decomposed" if has_decomposition else "captured_opaque")

    status_map = {
        "exact": "scalar_exact",
        "compositional": "decomposed_compositional",
        "symbolic": "specialized_symbolic",
        "partial": "partial",
        "decomposed": "decomposed_compositional",
        "captured_opaque": "captured_opaque",
    }
    return dict(
        operator=op_full,
        op_name=op_name,
        kind=kind,
        level=level,
        status=status_map.get(level, "captured_opaque"),
    )


def coverage(events: list[dict], tensors: dict) -> list[dict]:
    """Evidence per encountered overload. No claims about unobserved combinations."""
    report = {}
    for op in events:
        ir = op["ir"]
        key = (op["op_full"], ir["level"], ir["kind"], ir["note"])
        row = report.setdefault(
            key,
            dict(
                operator=key[0],
                level=key[1],
                kind=key[2],
                note=key[3],
                count=0,
                dtype=[],
                device=[],
                layout=[],
            ),
        )
        row["count"] += 1
        for tid in op["inputs"] + op["outputs"]:
            for k in ("dtype", "device", "layout"):
                val = tensors[tid][k]
                if val not in row[k]:
                    row[k].append(val)
    return list(report.values())
