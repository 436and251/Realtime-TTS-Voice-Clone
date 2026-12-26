"""Single-turn PCM16 playback. Only the audio callback consumes the deque."""

import asyncio
from collections import deque


class Player:
    def __init__(self, rate):
        import sounddevice as sd

        self.blocks = deque()
        self.block_bytes = 2 * (rate // 50)  # 20 ms of mono PCM16
        self.started = self.ending = False
        self.finished = asyncio.Event()
        loop = asyncio.get_running_loop()

        def signal_finished():
            loop.call_soon_threadsafe(self.finished.set)

        self.stop = sd.CallbackStop
        self.stream = sd.RawOutputStream(
            samplerate=rate, channels=1, dtype="int16", latency="low",
            callback=self._render,
            finished_callback=signal_finished,
        )

    def _render(self, out, frames, timing, status):
        target = memoryview(out).cast("B")
        offset = 0
        while self.blocks and offset < len(target):
            block = self.blocks[0]
            count = min(len(block), len(target) - offset)
            target[offset:offset + count] = block[:count]
            offset += count
            if count == len(block):
                self.blocks.popleft()
            else:
                self.blocks[0] = block[count:]
        if offset < len(target):
            target[offset:] = bytes(len(target) - offset)
        if self.ending and not self.blocks:
            raise self.stop

    async def write(self, pcm):
        if len(pcm) % 2:
            raise ValueError("PCM16 数据不完整")
        data = memoryview(pcm)
        for offset in range(0, len(data), self.block_bytes):
            while len(self.blocks) >= 100:  # At most two seconds ahead
                if self.finished.is_set():
                    raise RuntimeError("音频设备意外停止")
                await asyncio.sleep(0.01)
            self.blocks.append(data[offset:offset + self.block_bytes])
            if not self.started:
                self.stream.start()
                self.started = True

    async def finish(self):
        self.ending = True
        if self.started:
            await self.finished.wait()

    def close(self):
        try:
            if self.started and not self.finished.is_set():
                self.stream.abort()
        finally:
            self.stream.close()
            self.blocks.clear()
