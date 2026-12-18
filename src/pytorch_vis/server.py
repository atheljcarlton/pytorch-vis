"""FastAPI + WebSocket server for the pytorch-vis 3D retro IDE and library viewer."""

from __future__ import annotations

import json
import math
import pathlib
import threading
import webbrowser
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .serialization import TraceCache, json_chunks
from .coverage import discover_aten_surface
from .presets import PRESETS
from .runner import run_live_code
from .tracer import TraceSession


WEB_DIR = pathlib.Path(__file__).resolve().parent / "web"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "-inf" if obj < 0 else "inf"
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_json_dumps(obj: Any) -> str:
    try:
        return json.dumps(obj, allow_nan=False)
    except ValueError:
        return json.dumps(_sanitize_json(obj), allow_nan=False)


class RunRequest(BaseModel):
    code: str
    seed: int | None = 42
    max_elements: int = Field(default=16384, ge=0)
    max_ops: int = Field(default=1200, ge=0)
    max_total_elements: int = Field(default=1_000_000, ge=0)
    capture_vjp: bool = True
    capture_mode: str = "full"


class AppState:
    def __init__(
        self, initial_trace: dict[str, Any] | None = None, initial_code: str | None = None
    ) -> None:
        self.initial_trace = initial_trace
        self.initial_code = initial_code or PRESETS[0]["code"]
        self.cache = TraceCache()
        self.clients: set[WebSocket] = set()


def create_app(
    initial_trace: dict[str, Any] | None = None,
    initial_code: str | None = None,
) -> FastAPI:
    app = FastAPI(title="pytorch-vis", version="0.1.0")
    state = AppState(initial_trace=initial_trace, initial_code=initial_code)
    app.state.vis = state

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> FileResponse:
        return FileResponse(str(WEB_DIR / "index.html"))

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "engine": "pytorch-vis"}

    @app.get("/api/presets")
    async def get_presets() -> dict[str, Any]:
        return {"presets": PRESETS}

    @app.get("/api/coverage")
    async def get_coverage() -> Response:
        return Response(content=_safe_json_dumps(discover_aten_surface()), media_type="application/json")

    @app.get("/api/bootstrap")
    async def bootstrap() -> Response:
        if state.initial_trace is not None:
            return Response(
                content=_safe_json_dumps(
                    {
                        "mode": "trace",
                        "code": state.initial_code,
                        "trace": state.initial_trace,
                        "presets": PRESETS,
                    }
                ),
                media_type="application/json",
            )
        # Run default preset once so viewport opens immediately populated
        res = run_live_code(state.initial_code)
        return Response(
            content=_safe_json_dumps(
                {
                    "mode": "ide",
                    "code": state.initial_code,
                    "result": res,
                    "presets": PRESETS,
                }
            ),
            media_type="application/json",
        )

    def execute(req: RunRequest) -> dict:
        details: dict[str, list] = {}
        result = run_live_code(**req.model_dump(), retain_elements=200_000, detail_store=details)
        if result.get("ok"):
            state.cache.store(result["trace"], details)
        return result

    @app.post("/api/run")
    async def api_run(req: RunRequest, stream: bool = False) -> Response:
        result = execute(req)
        if stream:
            return StreamingResponse(json_chunks(result), media_type="application/json")
        return Response(content=_safe_json_dumps(result), media_type="application/json")

    @app.get("/api/traces/{run_id}/{tid}")
    async def slice_values(
        run_id: str, tid: str, start: int = Query(0, ge=0), count: int = Query(256, ge=1, le=4096)
    ) -> dict:
        record = state.cache.runs.get(run_id)
        if record is None:
            raise HTTPException(404, "Trace expired")
        trace, details = record
        snap = trace["tensors"].get(tid)
        if not snap:
            raise HTTPException(404, "Unknown tensor")
        values = details.get(tid) if snap["sampled"] else snap["values"]
        if values is None or len(values) != snap["numel"]:
            raise HTTPException(404, "Detail was not retained")
        return dict(start=start, values=values[start : start + count])

    @app.post("/api/push")
    async def api_push(payload: dict[str, Any]) -> dict[str, Any]:
        state.initial_trace = payload
        dead: list[WebSocket] = []
        msg = _safe_json_dumps({"type": "pushed_trace", "trace": payload})
        for ws in list(state.clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            state.clients.discard(ws)
        return {"ok": True, "clients": len(state.clients)}

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        state.clients.add(websocket)
        try:
            while True:
                raw = await websocket.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "run":
                    seq = msg.get("seq", 0)
                    result = execute(RunRequest(**msg))
                    await websocket.send_text(
                        _safe_json_dumps({"type": "run_result", "seq": seq, "result": result})
                    )
                elif mtype == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
        except WebSocketDisconnect:
            state.clients.discard(websocket)
        except Exception:
            state.clients.discard(websocket)

    return app


def serve_session(
    session: TraceSession | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    initial_code: str | None = None,
) -> None:
    """Start the pytorch-vis server blocking until interrupted."""
    import uvicorn

    trace_dict = session.to_dict() if session is not None else None
    code_str = session.source_code if session and session.source_code else initial_code
    app = create_app(initial_trace=trace_dict, initial_code=code_str)

    if open_browser:
        url = f"http://{host}:{port}"
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=host, port=port, log_level="warning")
