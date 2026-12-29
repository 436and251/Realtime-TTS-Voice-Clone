"""One cancellable assistant reply per WebSocket."""

import asyncio
import json
import re
from typing import Literal

from starlette.websockets import WebSocketState

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .backend import Continuation
from .buffer import ClauseJoin
from .metrics import GenerationMetrics
from .notices import language_code
from .delivery import deliver
from .requests import Options, Stream, Timing
from .segmentation import Segmenter


class Start(Options, Timing):
    type: Literal["start"]
    metrics: bool = Field(False, strict=True)

    @field_validator("language")
    @classmethod
    def validate_language(cls, value):
        return language_code(value)


class Delta(BaseModel):
    # Whitespace-only chunks can separate two words.
    model_config = ConfigDict(extra="forbid")
    type: Literal["delta"]
    text: str = Field(max_length=16384)


async def receive_text(ws, queue, strategy, metrics=None):
    parser = Segmenter(early_clause=strategy == "realtime")
    remaining = 16384
    ended = False
    while True:
        frame = await ws.receive()
        if frame["type"] == "websocket.disconnect":
            return None
        if not frame.get("text"):
            raise ValueError("需要 JSON 文本帧")
        message = json.loads(frame["text"])
        if message == {"type": "cancel"}:
            return "cancelled"
        if ended:
            raise ValueError("end 后只接受 cancel")
        if message in ({"type": "flush"}, {"type": "end"}):
            parts = parser.flush()
            ended = message["type"] == "end"
        else:
            delta = Delta.model_validate(message)
            remaining -= len(delta.text)
            if remaining < 0:
                raise ValueError("单次回复超过 16384 字符")
            if metrics and metrics.origin is None and delta.text.strip():
                metrics.text()
            parts = parser.feed(delta.text)
        # Admission must never block the reader behind a pending cancel.
        if queue.qsize() + len(parts) > 128:
            raise ValueError("待合成分段超过 128 段")
        for part in parts:
            if metrics:
                metrics.segment()
            queue.put_nowait((part, parser.early))
        if ended:
            queue.put_nowait(None)


async def deliver_clause(ws, engine, request, event, join, link, metrics=None):
    adjust = join.tail if event["index"] == 0 else join.head
    heard = False

    def checked(pcm):
        nonlocal heard
        output = adjust(pcm)
        heard = heard or join.audible(output)
        return output

    await deliver(ws, engine, request, event, checked, link, metrics)
    if not heard:
        # The segment header and quiet PCM are already on the wire.
        link = None
        await deliver(ws, engine, request, None, checked, metrics=metrics)
        if not heard:
            raise ValueError("连续两次合成未检测到有效音频")
    return link


async def synthesize(ws, engine, queue, options, metrics=None):
    index = 0
    join = None
    link = Continuation()
    while (part := await queue.get()) is not None:
        text, early = part
        request = Stream(input=text, **options)
        if index == 0:
            chinese = request.language == "zh" or (
                request.language == "auto" and re.fullmatch(r"[\u3400-\u9fff]+，", text) is not None
            )
            join = ClauseJoin(engine.rate, compact=chinese and request.strategy == "realtime")
        event = {"type": "segment", "index": index}
        if request.rejected:
            event["gate"] = "rejected"
        if early and index < 2 and not request.rejected:
            link = await deliver_clause(ws, engine, request, event, join, link, metrics)
        else:
            if not early or request.rejected or not link or link.rng is None:
                link = None
            await deliver(ws, engine, request, event, link=link, metrics=metrics)
        if request.rejected:
            # Do not speak the rest of a multi-line code block.
            break
        index += 1
    return "done"


async def handle_dialogue(ws, engine):
    first = await ws.receive()
    if first["type"] == "websocket.disconnect":
        return
    start = Start.model_validate_json(first.get("text") or "")
    options = start.model_dump(exclude={"type", "metrics"})
    header = {"type": "start", "sample_rate": engine.rate, "format": "pcm_s16le", "channels": 1}
    # Keep generation and the wire stream incremental. Only the local player
    # needs to defer startup when later segments can arrive slower than speech.
    if start.strategy == "auto" and engine.backend.device == "cpu":
        header["playback"] = "turn"
    metrics = None
    if start.metrics:
        metrics = GenerationMetrics(engine.rate, engine.backend.device, start.steps)
        header["trace_id"] = metrics.trace_id
    await ws.send_json(header)
    queue = asyncio.Queue()
    reader = asyncio.create_task(receive_text(ws, queue, start.strategy, metrics))
    writer = asyncio.create_task(synthesize(ws, engine, queue, options, metrics))
    try:
        await asyncio.wait((reader, writer), return_when=asyncio.FIRST_COMPLETED)
    finally:
        reader.cancel()
        writer.cancel()
        await asyncio.gather(reader, writer, return_exceptions=True)
    result = writer.result() if reader.cancelled() else reader.result()
    # A failed PCM send can close the socket in the same tick as a cancel.
    if result and ws.application_state == WebSocketState.CONNECTED:
        event = {"type": result}
        if metrics:
            event["metrics"] = metrics.report()
        await ws.send_json(event)
