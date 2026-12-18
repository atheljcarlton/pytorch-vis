"""Trace invariants, randomized contractions and native-to-browser numerical checks."""

import itertools
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

import pytorch_vis as pv
from pytorch_vis.presets import PRESETS
from pytorch_vis.serialization import json_chunks


def test_versioned_storage_and_overlap():
    with pv.trace() as s:
        x = torch.ones(6, 5)
        tail = x[1:, 2:]
        y = tail.t()
        z = y.contiguous()
        tiled = y[:1].expand(6, -1)
        x.add_(1)
        s.watch(x, "new")
        copy = y.clone()
        s.watch(copy, "copy")
    transpose = next(o for o in s.ops if o["op_name"] == "t")
    before = s.tensors[transpose["outputs"][0]]
    assert pv.offset(before, (1, 2)) == 18
    assert before["storage_id"] == s.tensors[s.named_tensors["new"]]["storage_id"]
    assert not before["contiguous"]
    assert any(t["stride"] == [0, 5] for t in s.tensors.values())
    assert s.tensors[s.named_tensors["copy"]]["storage_id"] != before["storage_id"]
    write = next(o for o in s.ops if o["op_name"] == "add")
    assert write["outputs"] == [s.named_tensors["new"]]
    old, new = (s.tensors[write[k][0]] for k in ("inputs", "outputs"))
    assert new["version"] == old["version"] + 1
    assert old["object_id"] == new["object_id"]
    assert s.tensors[s.ops[-1]["inputs"][0]]["alias_refresh"] == new["id"]
    assert s.tensors[s.ops[-1]["outputs"][0]]["values"] == [2.0] * 15


def test_lifetime_and_unknown():
    with pv.trace() as s:
        for _ in range(120):
            torch.zeros(1)
        x = torch.empty(4)
        a = x.view(2, 2)
        x.fill_(3)
        s.watch(a, "filled")
    assert len(s.storage.records) == 121
    assert s.tensors[s.ops[-2]["outputs"][0]]["values"] == [None] * 4
    assert s.tensors[s.named_tensors["filled"]]["values"] == [3] * 4


def test_inference_alias_refresh_and_resize():
    with torch.inference_mode(), pv.trace() as s:
        x = torch.ones(2, 3)
        y = x.t()
        x.zero_()
        y.sum()
        s.watch(y, "view")
        grown = torch.ones(2)
        grown.resize_(3)
    assert s.scalar("view", (0, 1))["value"] == 0
    assert s.scalar("view", (0, 1))["byte_offset"] == 12
    assert all(v is None for v in s.tensors[s.ops[-1]["outputs"][0]]["values"])


def test_representations():
    for t, v in [
        (torch.tensor([True, False]), [True, False]),
        (torch.tensor([2**60 + 1]), [str(2**60 + 1)]),
        (torch.tensor([complex(2, 3)]), [dict(re=2, im=3)]),
        (torch.tensor([torch.inf, -torch.inf, torch.nan]), ["inf", "-inf", "nan"]),
        (torch.tensor(1.123456789, dtype=torch.double), [1.123456789]),
        (torch.zeros(2, 0), []),
    ]:
        snap = pv.snapshot_tensor(t, "t")
        assert snap["values"] == v
        json.dumps(snap, allow_nan=False)
    t = torch.sparse_coo_tensor([[0, 0], [1, 1]], [2.0, 5.0], (2, 2))
    snap = pv.snapshot_tensor(t, "t")
    assert snap["sparse"]["indices"] == [[0, 1], [0, 1]]
    assert snap["values"] == [0, 7, 0, 0]
    assert snap["storage_id"] is None
    meta = pv.snapshot_tensor(torch.empty(4, device="meta"), "meta")
    assert meta["unknown"] == "meta"


def test_sampler_and_caps():
    t = torch.arange(100).view(10, 10).t()
    snap = pv.snapshot_tensor(t, "t", max_elements=11)
    u, v = snap["sample_steps"]
    assert snap["values"] == t[::u, ::v].flatten().tolist()
    with pv.trace(max_elements=5, max_total_elements=7, include_ops={"mul"}) as s:
        x = torch.arange(8)
        y = x * 2
        z = y * 3
    assert [o["op_name"] for o in s.ops] == ["mul", "mul"]
    assert s.skipped == 1 and sum(len(v["values"]) for v in s.tensors.values()) <= 7
    with torch.inference_mode(), pv.trace() as s:
        torch.ones(3) + 2
    assert s.tensors[s.ops[-1]["outputs"][0]]["version"] is None


@pytest.mark.parametrize(
    "eq,shapes",
    [
        ("ii->", [(4, 4)]),
        ("...ii,...ik->...k", [(2, 3, 3), (1, 3, 5)]),
        ("...ij,...jk->ik", [(1, 2, 3), (2, 1, 3, 4)]),
        ("ij,jk,kl->li", [(3, 4), (4, 2), (2, 5)]),
        ("ij,j", [(2, 0), (0,)]),
        ("i,->i", [(3,), ()]),
        ("ba", [(3, 2)]),
    ],
)
def test_einsum(eq, shapes):
    plan = pv.einsum_plan(eq, shapes)
    operands = [torch.randn(*s, dtype=torch.float64) if s else torch.tensor(2.0) for s in shapes]
    ref = torch.einsum(eq, *operands)
    assert plan["shape"] == list(ref.shape)
    for c in itertools.product(*(range(d) for d in ref.shape)):
        total = 0.0
        for factors in pv.contraction_terms(plan, c):
            term = 1.0
            for x, k in zip(operands, factors):
                term *= x[k].item()
            total += term
        assert total == pytest.approx(ref[c].item(), abs=1e-10)


def test_gradients_and_numerical_derivative():
    x = torch.randn(3, 1, dtype=torch.float64, requires_grad=True)
    b = torch.randn(1, 4, dtype=torch.float64, requires_grad=True)

    def loss(x, b):
        return ((x + b) * x).sum()

    with pv.trace(capture_vjp=True) as s:
        s.watch(x, "x")
        y = loss(x, b)
        y.backward(retain_graph=True)
        y.backward()
        s.capture_gradients([x, b])
    assert torch.autograd.gradcheck(loss, (x, b))
    expected = 2 * (8 * x + b.sum())
    actual = s.tensors[s.gradients[s.named_tensors["x"]]]["values"]
    assert actual == pytest.approx(expected.flatten().tolist())
    assert len([v for v in s.vjps if v["node"].startswith("MulBackward")]) == 2
    assert any(o["phase"] == "backward" for o in s.ops)


def test_unsupported_and_registration(monkeypatch):
    import pytorch_vis.animation_ir as ir

    with pv.trace() as s:
        x = torch.arange(6.0)
        y = torch.histc(x, bins=6)
    op = s.ops[-1]
    assert op["ir"]["kind"] == "opaque" and op["ir"]["level"] == "unsupported"
    monkeypatch.setattr(ir, "_CUSTOM", {})
    pv.register_semantics(op["op_full"], lambda event, tensors: dict(level="partial", note="test"))
    with pv.trace() as s:
        torch.histc(x, bins=6)
    assert s.to_dict()["coverage"][0]["note"] == "test"


def test_cache_stream_and_slice():
    c = TestClient(pv.create_app())
    res = c.post(
        "/api/run?stream=true", json=dict(code="x=torch.arange(200)", max_elements=8)
    ).json()
    trace = res["trace"]
    tid = trace["named_tensors"]["x"]
    assert len(trace["tensors"][tid]["values"]) <= 8
    url = f"/api/traces/{trace['run_id']}/{tid}"
    assert c.get(url + "?start=97&count=4").json()["values"] == [97, 98, 99, 100]
    assert c.get(url + "?count=4097").status_code == 422
    chunks = list(json_chunks(trace, 37))
    assert max(map(len, chunks)) <= 37 and json.loads(b"".join(chunks)) == trace


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda():
    with pv.trace() as s:
        x = torch.arange(10, device="cuda")
        y = x.to("cpu")
    assert s.tensors[s.ops[-1]["outputs"][0]]["values"] == list(range(10))


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for JS interpreter")
def test_viewer_against_pytorch(tmp_path):
    runs = {}
    for preset in PRESETS:
        result = pv.run_live_code(preset["code"], capture_vjp=True)
        assert result["ok"], result
        runs[preset["id"]] = result["trace"]
    rng = random.Random(42)
    for j in range(12):
        shape = [rng.randint(1, 4) for _ in range(rng.randint(2, 5))]
        order = list(range(len(shape)))
        rng.shuffle(order)
        with pv.trace() as session:
            x = torch.arange(torch.Size(shape).numel(), dtype=torch.float64).reshape(shape)
            y = x.permute(*order).flip(-1).roll(1, dims=0)
            y.sum((0, -1), keepdim=j % 2 == 1)
            y.cumsum(-1)
            y.softmax(-1)
            y[..., ::2].clone()
            y.reshape(-1).unfold(0, min(2, x.numel()), 1)
            idx = torch.randint(shape[-1], shape)
            x.gather(-1, idx)
        runs[str(j)] = session.to_dict()
    with pv.trace() as extras:
        v = torch.linspace(-2.0, 2.0, 12, dtype=torch.float64).reshape(3, 4)
        F.gelu(v)
        F.silu(v)
        F.elu(v)
        F.mish(v)
        F.softplus(v)
        F.glu(v, dim=-1)
        torch.erf(v)
        torch.atan2(v, v + 1.0)
        v.clamp(-1.0, 1.0)
        v.var(-1)
        v.std(-1)
        v.norm(dim=-1)
        v.logsumexp(-1)
        v.amax(-1)
        v.argmin(-1)
        F.rms_norm(v, (4,))
        v.repeat_interleave(2, dim=0)
        v.chunk(2, dim=-1)
        torch.hstack([v, v])
        torch.vstack([v, v])
    runs["extras"] = extras.to_dict()
    with pv.trace() as identities:
        repeated = torch.ones(2, 9)
        identities.watch(repeated.softmax(-1), "softmax")
        identities.watch(repeated.log_softmax(-1), "logsoftmax")
        identities.watch(torch.arange(1.0, 21.0).sum(), "long_sum")
        lhs = torch.tensor([[1 + 2j, 3 - 4j]])
        rhs = torch.tensor([[2 - 1j], [0 + 1j]])
        identities.watch(lhs @ rhs, "complex_mm")
        torch.einsum(repeated, [0, 1], repeated, [0, 1], [0])
        ids = torch.tensor([1, 1, 2, 0])
        torch.zeros(4).scatter_reduce(
            0, ids, torch.tensor([-1.0, -3.0, 5.0, 2.0]), "amin", include_self=False
        )
        torch.empty(0)
        torch.randn(2, 3).histc(bins=4)
    assert any(call.get("plan", {}).get("products") == 9 for call in identities.calls)
    runs["identities"] = identities.to_dict()
    medium = pv.run_live_code("x=torch.arange(100).reshape(10,10)\ny=x.t()", max_elements=10)
    runs["sample"] = medium["trace"]
    path = tmp_path / "runs.json"
    path.write_text(json.dumps(runs, allow_nan=False), encoding="utf-8")
    subprocess.run(["node", str(Path(__file__).with_name("viewer.cjs")), str(path)], check=True)


@pytest.mark.parametrize("optimizer", ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad"])
def test_training_methods(optimizer):
    res = pv.run_live_code(
        f"""
model=nn.Linear(2,1)
opt=torch.optim.{optimizer}(model.parameters(), lr=0.03, foreach=False)
x=torch.tensor([[2.,3.]])
for iteration in range(2):
    opt.zero_grad()
    model(x).square().mean().backward()
    opt.step()
""",
        capture_vjp=True,
    )
    assert res["ok"], res
    tr = res["trace"]
    steps = [call for call in tr["calls"] if call["name"] == optimizer + ".step"]
    assert len(steps) == 2
    for step in steps:
        events = tr["ops"][step["start"] : step["end"]]
        assert any(o["phase"] == "optimizer" and o["writes"] for o in events)
    assert tr["gradients"]


def test_export_gallery_and_escaping(tmp_path):
    program = "x=torch.ones(1) # </script>"
    entry = dict(id="demo", code=program, title="Demo", trace=pv.run_live_code(program)["trace"])
    text = pv.export_gallery([entry], tmp_path / "demo.html").read_text(encoding="utf8")
    assert r"\u003c/script>" in text
    assert "/static/" not in text
    with pytest.raises(ValueError):
        pv.export_gallery([entry, entry], tmp_path / "bad.html")
