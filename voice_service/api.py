"""Loopback speech API. HTTP returns WAV, WebSocket carries PCM16 frames."""

import asyncio
import json
from contextlib import asynccontextmanager
from io import BytesIO
import logging
import os
import wave

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .engine import Busy, running_engine
from .devices import available_devices
from .dialogue import handle_dialogue
from .delivery import deliver
from .requests import Speech, Stream

log = logging.getLogger(__name__)


def allowed_origin(connection):
    origin = connection.headers.get("origin")
    return not origin or origin == "http://" + connection.headers.get("host", "")


async def send_audio(ws, engine, request):
    header = {"type": "start", "sample_rate": engine.rate, "format": "pcm_s16le", "channels": 1}
    if request.rejected:
        header["gate"] = "rejected"
    await deliver(ws, engine, request, header)
    await ws.send_json({"type": "done"})


async def handle_stream(ws, engine):
    first = await ws.receive()
    if first["type"] == "websocket.disconnect":
        return
    request = Stream.model_validate_json(first.get("text") or "")
    output = asyncio.create_task(send_audio(ws, engine, request))
    control = asyncio.create_task(ws.receive())
    try:
        await asyncio.wait((output, control), return_when=asyncio.FIRST_COMPLETED)
        if output.done():
            await output
            return
        message = control.result()
        if message["type"] == "websocket.disconnect":
            return
        output.cancel()
        await asyncio.gather(output, return_exceptions=True)
        if json.loads(message.get("text") or "null") == {"type": "cancel"}:
            await ws.send_json({"type": "cancelled"})
        else:
            raise ValueError("合成中只接受 cancel")
    finally:
        for task in (output, control):
            task.cancel()
        await asyncio.gather(output, control, return_exceptions=True)


async def wait_for_disconnect(connection):
    # FastAPI has already consumed the entire JSON request body.
    while (await connection.receive())["type"] != "http.disconnect":
        pass


def create_app(factory, root, cache_size=10, max_jobs=8, warm_voice=None):
    @asynccontextmanager
    async def lifespan(app):
        async with running_engine(factory, root, cache_size, max_jobs, warm_voice) as engine:
            app.state.engine = engine
            try:
                yield
            finally:
                del app.state.engine

    app = FastAPI(title="Voice Maker", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def local_only(request, call_next):
        if not allowed_origin(request):
            return Response(status_code=403)
        return await call_next(request)

    @app.get("/v1/health")
    async def health():
        return {"service": "voice-maker", "ready": True, "pid": os.getpid(),
                "device": app.state.engine.backend.device}

    @app.get("/v1/status")
    async def status():
        return {**app.state.engine.status(), "available_devices": available_devices()}

    @app.get("/v1/voices")
    def voices():
        return app.state.engine.library.names()

    async def render_wav(request: Speech):
        engine = app.state.engine
        output = BytesIO()
        try:
            async with engine.job(request, streaming=False) as chunks:
                with wave.open(output, "wb") as wav:
                    wav.setparams((1, 2, engine.rate, 0, "NONE", ""))
                    async for packet in engine.packets(chunks, "realtime", 0):
                        wav.writeframesraw(packet)
        except Busy as exc:
            raise HTTPException(429, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            log.exception("Speech inference failed")
            raise HTTPException(500, "语音合成失败") from exc
        headers = {"X-Voice-Gate": "rejected"} if request.rejected else {}
        return Response(output.getvalue(), media_type="audio/wav", headers=headers)

    @app.post("/v1/audio/speech")
    async def speech(request: Speech, connection: Request):
        disconnect = asyncio.create_task(wait_for_disconnect(connection))
        output = asyncio.create_task(render_wav(request))
        try:
            await asyncio.wait((disconnect, output), return_when=asyncio.FIRST_COMPLETED)
            if output.done():
                return output.result()
            disconnect.result()
            return Response(status_code=499)
        finally:
            disconnect.cancel()
            output.cancel()
            await asyncio.gather(disconnect, output, return_exceptions=True)

    @app.websocket("/v1/dialogue")
    @app.websocket("/v1/speech")
    async def websocket(ws: WebSocket):
        if not allowed_origin(ws):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            handler = handle_dialogue if ws.url.path.endswith("/dialogue") else handle_stream
            await handler(ws, app.state.engine)
        except WebSocketDisconnect:
            return
        except TimeoutError:
            try:
                async with asyncio.timeout(1):
                    await ws.close(code=1013)
            except (TimeoutError, WebSocketDisconnect):
                pass
            return
        except ValidationError:
            await ws.send_json({"type": "error", "message": "无效的合成请求"})
        except (Busy, ValueError) as exc:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            log.exception("Speech stream failed")
            await ws.send_json({"type": "error", "message": "语音合成失败"})
        if ws.client_state.name == ws.application_state.name == "CONNECTED":
            await ws.close()

    return app
