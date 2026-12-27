"""A blocked transport must not monopolize the single inference thread."""
import asyncio

import numpy as np
import pytest

from conftest import ToneBackend
from voice_service.api import send_audio
from voice_service.dialogue import synthesize
from voice_service.engine import running_engine
from voice_service.requests import Stream


class SlowSocket:
    def __init__(self):
        self.started = asyncio.Event()
        self.resume = asyncio.Event()
        self.events = []

    async def send_json(self, event):
        self.events.append(event["type"])

    async def send_bytes(self, packet):
        self.started.set()
        await self.resume.wait()
        self.events.append(packet)


@pytest.mark.parametrize("dialogue", [True, False])
def test_next_job_can_start_before_slow_socket_drains(tmp_path, dialogue):
    async def exercise():
        ws = SlowSocket()
        request = Stream(input="hello", strategy="realtime")
        async with running_engine(ToneBackend, tmp_path, 1, 2) as engine:
            queue = asyncio.Queue()
            queue.put_nowait(("hello", False))
            queue.put_nowait(None)
            output = asyncio.create_task(
                synthesize(ws, engine, queue, {"strategy": "realtime"}) if dialogue
                else send_audio(ws, engine, request)
            )
            try:
                await asyncio.wait_for(ws.started.wait(), 1)
                async with asyncio.timeout(0.5):
                    async with engine.job(request, streaming=True) as chunks:
                        assert b"".join([p async for p in engine.packets(chunks, "realtime", 1)])
            finally:
                ws.resume.set()
                await output
            packets = [bytes.fromhex("0000 0040"), bytes.fromhex("0080 0000")]
            expected = ["segment", *packets] if dialogue else ["start", *packets, "done"]
            assert ws.events == expected

    asyncio.run(exercise())


def test_stalled_connection_bounds_generation_and_releases_slot(tmp_path, monkeypatch):
    from voice_service import delivery
    monkeypatch.setattr(delivery, "SEND_TIMEOUT", 0.1)

    class LongBackend(ToneBackend):
        produced = 0

        def generate(self, *args):
            try:
                for _ in range(200):
                    self.produced += 1
                    yield np.zeros(1600, dtype=np.float32)
            finally:
                self.closed.set()

    async def exercise():
        async with running_engine(LongBackend, tmp_path, 1, 1) as engine:
            async with asyncio.timeout(1):
                with pytest.raises(TimeoutError):
                    await send_audio(SlowSocket(), engine, Stream(input="x", strategy="realtime"))
            assert engine.pending == 0
            assert await asyncio.to_thread(engine.backend.closed.wait, 1)
            assert 1 <= engine.backend.produced <= 10

    asyncio.run(exercise())
