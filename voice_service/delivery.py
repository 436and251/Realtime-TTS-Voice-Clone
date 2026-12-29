"""Bounded WebSocket delivery shared by speech and dialogue."""
import asyncio
from time import perf_counter

from .buffer import LeadingTrim, MAX_PACKET_BYTES
from .tempo import Tempo

SEND_TIMEOUT = 1.0


async def deliver(ws, engine, request, header, adjust=None, link=None, metrics=None):
    """Release the model as soon as the last packet is queued."""
    packets = asyncio.Queue(maxsize=8)

    async def enqueue(pcm):
        for offset in range(0, len(pcm), MAX_PACKET_BYTES):
            async with asyncio.timeout(SEND_TIMEOUT):
                await packets.put(pcm[offset:offset + MAX_PACKET_BYTES])

    async def produce():
        tempo = None
        trim = LeadingTrim(engine.rate) if (
            header and header.get("index") == 0 and request.strategy == "realtime"
        ) else None
        async with engine.job(request, streaming=True, link=link, metrics=metrics) as chunks:
            if header is not None:
                packets.put_nowait(header)
            async for pcm in engine.packets(chunks, request.strategy, request.initial_ms):
                # The worker resolves the reviewed seed when generating the first chunk.
                if tempo is None and link is not None and link.tempo != 1:
                    tempo = Tempo(engine.rate, link.tempo, startup_ms=180 if trim else 0)
                if trim:
                    pcm = trim(pcm, extra_windows=5 if tempo else 0)
                    if not pcm:
                        continue
                if adjust:
                    pcm = adjust(pcm)
                await enqueue(tempo.push(pcm) if tempo else pcm)
            if trim and trim.pending and (trim.started or not adjust):
                pcm = adjust(trim.pending) if adjust else trim.pending
                await enqueue(tempo.push(pcm) if tempo else pcm)
            if tempo:
                await enqueue(tempo.finish())
        await packets.put(None)

    async def send():
        if header is not None:
            event = await packets.get()
            async with asyncio.timeout(SEND_TIMEOUT):
                await ws.send_json(event)
        while (pcm := await packets.get()) is not None:
            async with asyncio.timeout(SEND_TIMEOUT):
                if metrics and metrics.sent is None:
                    metrics.sent = perf_counter()
                await ws.send_bytes(pcm)

    producer = asyncio.create_task(produce())
    sender = asyncio.create_task(send())
    try:
        await asyncio.gather(producer, sender)
    finally:
        producer.cancel()
        sender.cancel()
        await asyncio.gather(producer, sender, return_exceptions=True)
