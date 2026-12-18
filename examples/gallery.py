"""Export the runnable examples as one offline WebGL gallery."""

from pathlib import Path
import argparse

import torch

import pytorch_vis as pv
from pytorch_vis.presets import PRESETS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=Path("microscope.html"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    # Select a representative operation on entry. Every ATen step is still available.
    highlights = {
        "matmul": "mm",
        "einsum": "bmm",
        "spatial": "convolution",
        "fused": "_scaled_dot_product_flash_attention_for_cpu",
        "attention": "_softmax",
        "transformer": "_softmax",
        "normalization": "native_group_norm",
        "collisions": "scatter_add",
        "aliases": "t",
        "rank": "permute",
        "swiglu_rope": "silu",
        "grid": "grid_sampler_2d",
        "cnn_grad": "max_pool2d_with_indices_backward",
        "indexed_grad": "embedding_dense_backward",
        "linear_algebra": "_linalg_svd",
        "complex": "_fft_c2c",
        "sparse": "_sparse_addmm",
        "lookup": "embedding",
        "training": "addcdiv",
        "spatial_grad": "convolution_backward",
        "cross_entropy": "nll_loss_forward",
        "binary": "binary_cross_entropy",
        "permute_view": "permute",
        "precision": "_to_copy",
    }
    entries = []
    for preset in PRESETS:
        result = pv.run_live_code(preset["code"], capture_vjp=True)
        if not result["ok"]:
            raise RuntimeError(result["error"])
        tr = result["trace"]
        name = highlights.get(preset["id"])
        op = next((o for o in tr["ops"] if o["op_name"] == name), None)
        entries.append(dict(**preset, trace=tr, start=op["id"] if op else None))
    pv.export_gallery(entries, args.output, initial="matmul")
    print(f"Saved {len(entries)} traces in {args.output.resolve()}")


if __name__ == "__main__":
    main()
