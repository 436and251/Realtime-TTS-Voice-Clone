"""Bounded WebSocket delivery shared by speech and dialogue."""
import asyncio

from .buffer import LeadingTrim, MAX_PACKET_BYTES

SEND_TIMEOUT = 1.0


async def deliver(ws, engine, request, header, adjust=None, link=None):
    """Release the model as soon as the last packet is queued."""
    packets = asyncio.Queue(maxsize=8)

    async def produce():
        trim = LeadingTrim(engine.rate) if (
            header and header.get("index") == 0 and request.strategy == "realtime"
        ) else None
        async with engine.job(request, streaming=True, link=link) as chunks:
            if header is not None:
                packets.put_nowait(header)
            async for pcm in engine.packets(chunks, request.strategy, request.initial_ms):
                if trim:
                    pcm = trim(pcm)
                    if not pcm:
                        continue
                if adjust:
                    pcm = adjust(pcm)
                for offset in range(0, len(pcm), MAX_PACKET_BYTES):
                    async with asyncio.timeout(SEND_TIMEOUT):
                        await packets.put(pcm[offset:offset + MAX_PACKET_BYTES])
            if trim and trim.pending and not adjust:
                await packets.put(trim.pending)
        await packets.put(None)

    async def send():
        if header is not None:
            event = await packets.get()
            async with asyncio.timeout(SEND_TIMEOUT):
                await ws.send_json(event)
        while (pcm := await packets.get()) is not None:
            async with asyncio.timeout(SEND_TIMEOUT):
                await ws.send_bytes(pcm)

    producer = asyncio.create_task(produce())
    sender = asyncio.create_task(send())
    try:
        await asyncio.gather(producer, sender)
    finally:
        producer.cancel()
        sender.cancel()
        await asyncio.gather(producer, sender, return_exceptions=True)
