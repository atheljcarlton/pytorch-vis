"""Tests for pytorch_vis tracer, op classification, broadcasting, and lineage."""

import torch
import torch.nn as nn
import torch.nn.functional as F

import pytorch_vis as pv


def test_broadcast_op_plan():
    with pv.trace() as sess:
        a = torch.tensor([[1.0], [2.0], [3.0]])
        b = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
        sess.watch(a, "a")
        sess.watch(b, "b")
        c = a + b
        sess.watch(c, "c")

    add_ops = [op for op in sess.ops if op["op_name"] == "add"]
    assert len(add_ops) == 1
    op = add_ops[0]
    assert op["category"] == "broadcast_binary"
    bcast = op["attrs"]["broadcast"]
    assert bcast["has_broadcast"] is True
    assert bcast["target_shape"] == [3, 4]
    assert bcast["operands"][0]["broadcast_dims"] == [1]
    assert bcast["operands"][1]["broadcast_dims"] == [0]


def test_shape_view_exact_voxel_lineage():
    with pv.trace() as sess:
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        y = x.t()  # (3, 2)
        z = y.reshape(6)

    t_ops = [op for op in sess.ops if op["op_name"] in ("t", "transpose")]
    assert len(t_ops) >= 1
    smap = t_ops[0]["attrs"]["shape_map"]
    assert smap["is_view"] is True
    # [[0,1,2],[3,4,5]].t() -> [[0,3],[1,4],[2,5]] -> flat [0, 3, 1, 4, 2, 5]
    assert smap["src_for_dst"] == [0, 3, 1, 4, 2, 5]


def test_inplace_mutation_snapshots_both_versions():
    with pv.trace() as sess:
        x = torch.zeros(2, 2)
        sess.watch(x, "x")
        x.add_(5.0)

    add_ops = [op for op in sess.ops if op["op_name"] == "add"]
    assert len(add_ops) == 1
    in_id = add_ops[0]["inputs"][0]
    out_id = add_ops[0]["outputs"][0]
    assert in_id != out_id
    assert sess.tensors[in_id]["values"] == [0.0, 0.0, 0.0, 0.0]
    assert sess.tensors[out_id]["values"] == [5.0, 5.0, 5.0, 5.0]


def test_trace_model_forward_and_backward():
    class MiniMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(4, 5)
            self.fc2 = nn.Linear(5, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(F.gelu(self.fc1(x)))

    model = MiniMLP()
    x = torch.randn(2, 4, requires_grad=True)
    sess = pv.trace_model(model, x, backward=True)

    assert len(sess.modules) >= 3
    assert len(sess.ops) >= 4
    assert len(sess.gradients) >= 2
    assert any(op["category"] == "matmul" for op in sess.ops)


def test_broad_pytorch_op_coverage():
    with pv.trace() as sess:
        img = torch.randn(1, 2, 5, 5)
        kern = torch.randn(2, 2, 3, 3)
        c = F.conv2d(img, kern, padding=1)
        p = F.max_pool2d(c, 2)
        s = p.sum(dim=1)
        sm = F.softmax(s.flatten(1), dim=-1)
        q = torch.randn(1, 2, 4, 3)
        att = F.scaled_dot_product_attention(q, q, q)
        idx = torch.tensor([[0, 1, 2]])
        g = torch.gather(att[0, 0], 0, idx.expand(2, 3))
        u, sv, vh = torch.linalg.svd(torch.randn(3, 3))

    cats = {op["category"] for op in sess.ops}
    assert "conv_pool" in cats
    assert "reduction" in cats
    assert "normalization" in cats
    assert "attention" in cats
    assert "index_slice" in cats


def test_large_tensor_smart_sampling():
    t = torch.arange(100 * 100, dtype=torch.float32).reshape(100, 100)
    snap = pv.snapshot_tensor(t, "big", max_elements=1024)
    assert snap["shape"] == [100, 100]
    assert snap["sampled"] is True
    assert len(snap["values"]) <= 1024
    assert snap["stats"]["min"] == 0.0
    assert snap["stats"]["max"] == 9999.0


def test_no_id_reuse_collision_after_max_pool_sum():
    res = pv.run_live_code(
        """
img = torch.randn(1, 2, 5, 5)
pooled = F.max_pool2d(img, kernel_size=2)
z = pooled.sum()
"""
    )
    assert res["ok"] is True
    z_vars = [v for v in res["trace"]["variables"] if v["name"] == "z"]
    assert len(z_vars) == 1
    assert z_vars[0]["shape"] == []
    assert z_vars[0]["dtype"] == "float32"

