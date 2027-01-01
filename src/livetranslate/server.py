from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .audio import list_alsa_capture_devices, list_sample_files
from .config import Settings
from .pipeline import LiveTranslatePipeline

log = logging.getLogger("livetranslate.server")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SourceRequest(BaseModel):
    source: str
    loop_file: bool = False


class PauseRequest(BaseModel):
    paused: bool


class PrefsRequest(BaseModel):
    zh_size: int | None = None
    show_src: bool | None = None
    show_meta: bool | None = None
    auto_scroll: bool | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    pipeline = LiveTranslatePipeline(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await pipeline.start()
        try:
            yield
        finally:
            await pipeline.stop()

    app = FastAPI(title="LiveTranslate", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.settings = cfg

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        return pipeline.status_dict()

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        devices_raw, samples = await asyncio.gather(
            asyncio.to_thread(list_alsa_capture_devices),
            asyncio.to_thread(list_sample_files, cfg.root),
        )
        return {
            "status": pipeline.status_dict(),
            "prefs": dict(pipeline.prefs),
            "devices": [asdict(d) for d in devices_raw],
            "samples": samples,
        }

    @app.post("/api/prefs")
    async def api_set_prefs(req: PrefsRequest) -> dict[str, Any]:
        prefs = await pipeline.update_prefs(
            zh_size=req.zh_size,
            show_src=req.show_src,
            show_meta=req.show_meta,
            auto_scroll=req.auto_scroll,
        )
        return {"ok": True, "prefs": prefs}

    @app.post("/api/source")
    async def api_set_source(req: SourceRequest) -> dict[str, Any]:
        await pipeline.set_source(req.source, loop_file=req.loop_file)
        return {"ok": True, "status": pipeline.status_dict()}

    @app.post("/api/pause")
    async def api_set_pause(req: PauseRequest) -> dict[str, Any]:
        await pipeline.set_paused(req.paused)
        return {"ok": True, "status": pipeline.status_dict()}

    @app.post("/api/clear")
    async def api_clear() -> dict[str, Any]:
        await pipeline.clear_history()
        return {"ok": True}

    @app.post("/api/sleep")
    async def api_sleep() -> dict[str, Any]:
        await pipeline.request_sleep()
        return {"ok": True, "status": pipeline.status_dict()}

    @app.post("/api/wake")
    async def api_wake() -> dict[str, Any]:
        await pipeline.wake()
        return {"ok": True, "status": pipeline.status_dict()}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        queue = pipeline.subscribe()
        try:
            await ws.send_json({
                "type": "init",
                "history": pipeline.get_history(),
                "status": pipeline.status_dict(),
                "prefs": dict(pipeline.prefs),
            })
            while True:
                event = await queue.get()
                await ws.send_json(event)
        except WebSocketDisconnect:
            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("WebSocket closed with %s", exc)
        finally:
            pipeline.unsubscribe(queue)

    return app
