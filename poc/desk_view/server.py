"""FastAPI server for the MacBook Desk View webcam PoC."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from poc.desk_view.decoder import BaseDecoder, DeskViewGeometricDecoder
from poc.desk_view.native_camera import list_native_desk_view_cameras, stream_native_camera

NativeCameraLister = Callable[[], list[dict[str, str]]]
NativeCameraStreamer = Callable[[str | None], AsyncIterator[bytes]]

STATIC_DIR = Path(__file__).resolve().parent / "static"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_CACHE_PATH = Path.home() / ".cache" / "ghost-type" / "hand_landmarker.task"


def _download_model(url: str, destination: Path, timeout_s: float = 30.0) -> None:
    """Download MediaPipe hand_landmarker.task once into destination atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(".task.part")
    req = urllib.request.Request(url, headers={"User-Agent": "ghost-type-desk-view-poc/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) >= 400:
                raise RuntimeError(f"HTTP {resp.status} while downloading model")
            data = resp.read()
        if not data:
            raise RuntimeError("Downloaded model file was empty")
        tmp_path.write_bytes(data)
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _parse_xy(raw: Any) -> tuple[float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (float(raw[0]), float(raw[1]))
    if isinstance(raw, dict) and "x" in raw and "y" in raw:
        return (float(raw["x"]), float(raw["y"]))
    return None


def create_app(
    decoder: BaseDecoder | None = None,
    *,
    model_cache_path: Path | None = None,
    model_url: str = MODEL_URL,
    native_camera_lister: NativeCameraLister | None = None,
    native_camera_streamer: NativeCameraStreamer | None = None,
) -> FastAPI:
    """Create the FastAPI application for the Desk View PoC."""
    active_decoder: BaseDecoder = decoder if decoder is not None else DeskViewGeometricDecoder()
    cache_path = model_cache_path if model_cache_path is not None else MODEL_CACHE_PATH
    camera_lister: NativeCameraLister = (
        native_camera_lister if native_camera_lister is not None else list_native_desk_view_cameras
    )
    camera_streamer: NativeCameraStreamer = (
        native_camera_streamer if native_camera_streamer is not None else stream_native_camera
    )

    app = FastAPI(title="GhostType Desk View PoC", version="0.1.0")
    app.state.decoder = active_decoder
    download_lock = asyncio.Lock()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        return active_decoder.get_state()

    @app.get("/api/native-cameras")
    async def api_native_cameras() -> JSONResponse:
        try:
            cameras = await asyncio.to_thread(camera_lister)
        except Exception as exc:
            return JSONResponse(status_code=500, content={"cameras": [], "error": str(exc)})
        return JSONResponse(content={"cameras": cameras})

    @app.websocket("/ws/native-camera")
    async def native_camera_websocket(ws: WebSocket, device_id: str | None = None) -> None:
        await ws.accept()
        stream = camera_streamer(device_id or None)
        try:
            async for frame in stream:
                await ws.send_bytes(frame)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            try:
                await ws.send_json({"type": "error", "error": str(exc)})
                await ws.close(code=1011)
            except Exception:
                pass
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                await aclose()

    @app.get("/assets/hand_landmarker.task")
    async def hand_landmarker_asset() -> Any:
        if not cache_path.exists() or cache_path.stat().st_size == 0:
            async with download_lock:
                if not cache_path.exists() or cache_path.stat().st_size == 0:
                    try:
                        await asyncio.to_thread(_download_model, model_url, cache_path)
                    except (urllib.error.URLError, OSError, RuntimeError, TimeoutError) as exc:
                        return JSONResponse(
                            status_code=502,
                            content={
                                "error": (
                                    f"Failed to download hand_landmarker.task from {model_url}. "
                                    f"Check network access or place the file at {cache_path}. "
                                    f"Details: {exc}"
                                )
                            },
                        )
        return FileResponse(
            cache_path,
            media_type="application/octet-stream",
            filename="hand_landmarker.task",
        )

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_json({"type": "state", **active_decoder.get_state()})

        try:
            while True:
                raw_text = await ws.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "error": "Invalid JSON message."})
                    continue

                if not isinstance(msg, dict):
                    await ws.send_json({"type": "error", "error": "Message must be a JSON object."})
                    continue

                msg_type = msg.get("type")
                if msg_type == "frame":
                    taps = active_decoder.decode(msg)
                    state = active_decoder.get_state()
                    await ws.send_json(
                        {
                            "type": "update",
                            "taps": [tap.to_dict() for tap in taps],
                            "text": state["text"],
                            "hands": state["hands"],
                            "calibrated": state["calibrated"],
                        }
                    )
                elif msg_type == "calibrate":
                    try:
                        f_xy = _parse_xy(msg.get("f_xy"))
                        j_xy = _parse_xy(msg.get("j_xy"))
                        raw_ar = msg.get("aspect_ratio")
                        aspect_ratio = float(raw_ar) if raw_ar is not None else None
                        active_decoder.calibrate(f_xy=f_xy, j_xy=j_xy, aspect_ratio=aspect_ratio)
                        await ws.send_json({"type": "state", **active_decoder.get_state()})
                    except (ValueError, TypeError) as exc:
                        await ws.send_json({"type": "error", "error": str(exc)})
                elif msg_type == "config":
                    cfg = msg.get("config") if isinstance(msg.get("config"), dict) else msg
                    active_decoder.update_config(cfg)
                    await ws.send_json({"type": "state", **active_decoder.get_state()})
                elif msg_type == "clear":
                    active_decoder.clear_text()
                    await ws.send_json({"type": "state", **active_decoder.get_state()})
                elif msg_type == "backspace":
                    active_decoder.backspace_text()
                    await ws.send_json({"type": "state", **active_decoder.get_state()})
                elif msg_type == "reset":
                    active_decoder.reset()
                    await ws.send_json({"type": "state", **active_decoder.get_state()})
                else:
                    await ws.send_json(
                        {"type": "error", "error": f"Unknown message type: {msg_type!r}"}
                    )
        except WebSocketDisconnect:
            return

    return app
