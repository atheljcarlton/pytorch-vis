"""Tests for ATen dispatcher coverage, einsum contraction paths, capture modes, profiler, and linalg decompositions."""

import json
import subprocess
import tempfile
from pathlib import Path

import torch
from fastapi.testclient import TestClient

import pytorch_vis as pv
from pytorch_vis.presets import PRESETS
from pytorch_vis.server import create_app


def test_discover_aten_surface_and_api_endpoint():
    surface = pv.discover_aten_surface()
    assert surface["total_overloads"] > 100
    assert isinstance(surface["cuda_available"], bool)
    summary = surface["summary"]
    assert sum(summary.values()) == surface["total_overloads"]
    allowed = {
        "scalar_exact",
        "decomposed_compositional",
        "specialized_symbolic",
        "partial",
        "captured_opaque",
        "not_applicable_env",
    }
    assert set(summary.keys()) <= allowed
    by_op = {e["operator"]: e for e in surface["entries"]}
    assert by_op["aten.add.Tensor"]["status"] == "scalar_exact"
    assert by_op["aten.mm.default"]["status"] == "decomposed_compositional"

    app = create_app()
    client = TestClient(app)
    res = client.get("/api/coverage")
    assert res.status_code == 200
    body = res.json()
    assert body["total_overloads"] == surface["total_overloads"]


def test_contraction_paths_and_math_equation():
    plan = pv.einsum_plan("bij,bjk,kl->bil", [(2, 3, 5), (2, 5, 4), (4, 2)])
    assert plan is not None
    assert "Y[b,i,l]" in plan["math_equation"]
    assert "Σ_j" in plan["math_equation"] and "Σ_k" in plan["math_equation"]
    assert len(plan["paths"]) >= 3
    names = {p["name"] for p in plan["paths"]}
    assert {"Left-to-right", "Right-to-left", "Direct summation"} <= names
    ltr = next(p for p in plan["paths"] if p["name"] == "Left-to-right")
    direct = next(p for p in plan["paths"] if p["name"] == "Direct summation")
    assert ltr["total_flops"] < direct["total_flops"]
    assert len(ltr["steps"]) >= 2

    # Compare associativity cost difference: (M1 @ M2) @ M3 vs M1 @ (M2 @ M3)
    assoc_plan = pv.einsum_plan("ij,jk,kl->il", [(10, 2), (2, 20), (20, 1)])
    by_name = {p["name"]: p for p in assoc_plan["paths"]}
    assert by_name["Right-to-left"]["total_flops"] < by_name["Left-to-right"]["total_flops"]
    assert by_name["Right-to-left"]["peak_intermediate_elements"] < by_name["Left-to-right"]["peak_intermediate_elements"]


def test_capture_modes_and_profiler_recording():
    code = """import torch
A = torch.randn(4, 3)
B = torch.randn(3, 5)
Y = A @ B
"""
    meta = pv.run_live_code(code, capture_mode="metadata")
    assert meta["ok"] is True
    t_meta = meta["trace"]
    assert t_meta["capture_mode"] == "metadata"
    out_tensor = next(t for t in t_meta["tensors"].values() if t["shape"] == [4, 5])
    assert out_tensor["values"] == []

    prof = pv.run_live_code(code, capture_mode="profile")
    assert prof["ok"] is True
    t_prof = prof["trace"]
    assert t_prof["capture_mode"] == "profile"
    assert isinstance(t_prof["environment"]["pytorch_version"], str)
    assert isinstance(t_prof["profiler"], list)
    assert len(t_prof["profiler"]) > 0
    assert any("mm" in ev["name"] or "matmul" in ev["name"] for ev in t_prof["profiler"])


def test_linalg_decompositions_ir_and_lineage():
    with pv.trace() as tr:
        M = torch.tensor([[4.0, 2.0], [2.0, 3.0]])
        rhs = torch.tensor([[1.0], [2.0]])
        L = torch.linalg.cholesky(M)
        Minv = torch.linalg.inv(M)
        sol = torch.linalg.solve(M, rhs)
        evals, evecs = torch.linalg.eigh(M)
    tr_dict = tr.to_dict()
    kinds = {op["op_name"]: op["ir"]["kind"] for op in tr_dict["ops"]}
    assert kinds.get("linalg_cholesky_ex") == "decompose"
    assert kinds.get("linalg_inv_ex") == "decompose"
    assert kinds.get("_linalg_solve_ex") == "decompose"
    assert kinds.get("_linalg_eigh") == "decompose"

    script = r"""
const fs = require("fs");
const vm = require("vm");
globalThis.window = globalThis;
for (const f of ["factorization.js", "lineage.js", "scalar_program.js"]) {
  vm.runInThisContext(fs.readFileSync("src/pytorch_vis/web/" + f, "utf8"), f);
}
const trace = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const opNames = ["linalg_cholesky_ex", "linalg_inv_ex", "_linalg_solve_ex", "_linalg_eigh"];
for (const name of opNames) {
  const op = trace.ops.find(o => o.op_name === name);
  if (!op) throw new Error("Missing " + name);
  const dep = Lineage.inspect(trace, op.outputs[0], 0, 128, op);
  if (!dep.check || !dep.check.terms.length) throw new Error("Missing reconstruction check for " + name);
  const prog = ScalarProgram.compile(op, dep);
  const err = Math.abs(prog.total - prog.observed);
  if (!(err <= 1e-4)) {
    throw new Error(name + " residual too large: " + err + " (total=" + prog.total + ", obs=" + prog.observed + ")");
  }
}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(tr_dict, fh)
        tmp_json = fh.name
    try:
        subprocess.run(["node", "-e", script, tmp_json], check=True)
    finally:
        Path(tmp_json).unlink(missing_ok=True)


def test_transformer_train_preset():
    code = next(p["code"] for p in PRESETS if p["id"] == "transformer_train")
    res = pv.run_live_code(code)
    assert res["ok"] is True
    trace = res["trace"]
    ops = [op["op_name"] for op in trace["ops"]]
    assert any("embedding" in o for o in ops)
    assert len(trace.get("calls", [])) >= 2
    assert len(trace.get("gradients", [])) >= 7
