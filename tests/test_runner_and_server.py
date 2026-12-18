"""Tests for the live IDE runner, presets, FastAPI server, WebSocket, and HTML export."""

from fastapi.testclient import TestClient

import pytorch_vis as pv
from pytorch_vis.presets import PRESETS
from pytorch_vis.server import create_app


def test_all_presets_run_cleanly():
    for preset in PRESETS:
        res = pv.run_live_code(preset["code"])
        assert res["ok"] is True, f"Preset {preset['id']} failed: {res.get('error')}"
        trace = res["trace"]
        assert len(trace["ops"]) > 0
        assert len(trace["tensors"]) > 0


def test_live_syntax_and_runtime_errors():
    syn = pv.run_live_code("a = torch.tensor([1, 2\n")
    assert syn["ok"] is False
    assert syn["error"]["type"] == "SyntaxError"
    assert syn["error"]["line"] is not None

    rt = pv.run_live_code("a = torch.zeros(2, 3)\nb = torch.zeros(4, 5)\nc = a + b\n")
    assert rt["ok"] is False
    assert rt["error"]["type"] == "RuntimeError"
    assert rt["error"]["line"] == 3


def test_server_http_and_websocket():
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_boot = client.get("/api/bootstrap")
    assert r_boot.status_code == 200
    boot = r_boot.json()
    assert boot["result"]["ok"] is True

    r_run = client.post("/api/run", json={"code": "x = torch.ones(2, 3)\ny = x * 4\n"})
    assert r_run.status_code == 200
    assert r_run.json()["ok"] is True

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "run", "seq": 1, "code": "a = torch.arange(6).reshape(2, 3)\nb = a.t()"})
        msg = ws.receive_json()
        assert msg["type"] == "run_result"
        assert msg["seq"] == 1
        assert msg["result"]["ok"] is True
        assert len(msg["result"]["trace"]["ops"]) >= 2


def test_export_standalone_html(tmp_path):
    res = pv.run_live_code(PRESETS[0]["code"])
    out_file = tmp_path / "trace_snapshot.html"
    pv.export_html(res["trace"], out_file, code=PRESETS[0]["code"])
    content = out_file.read_text(encoding="utf-8")
    assert "window.__PYTORCH_VIS_BOOTSTRAP__" in content
    assert "VoxelEngine" in content
    assert "PYTORCH-VIS" in content


def test_masked_fill_neg_inf_valid_json_over_http_and_ws():
    import json

    code = """import torch, torch.nn as nn, torch.nn.functional as F
s = torch.randn(1, 2, 4, 4)
m = torch.tril(torch.ones(4, 4, dtype=torch.bool)).reshape(1, 1, 4, 4)
masked = s.masked_fill(~m, float("-inf"))
attn = F.softmax(masked, dim=-1)
"""
    res = pv.run_live_code(code)
    assert res["ok"] is True
    # Must serialize strictly with allow_nan=False (no -Infinity or NaN)
    serialized = json.dumps(res, allow_nan=False)
    assert "-Infinity" not in serialized

    app = create_app()
    client = TestClient(app)
    r = client.post("/api/run", json={"code": code})
    assert r.status_code == 200
    assert r.json()["ok"] is True

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "run", "seq": 1, "code": code})
        msg = ws.receive_json()
        assert msg["result"]["ok"] is True

