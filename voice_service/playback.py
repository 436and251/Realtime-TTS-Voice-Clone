"""PCM16 playback. Restart only after draining or a confirmed device abort."""

import asyncio
import logging
import sys
from collections import deque


def open_output(sd, **options):
    # Avoid MME buffering without redirecting audio to another endpoint.
    if sys.platform == "win32" and hasattr(sd, "query_hostapis"):
        try:
            current = sd.query_devices(kind="output")
            hosts = sd.query_hostapis()
            if hosts[current["hostapi"]]["name"] == "MME":
                for host in hosts:
                    if host["name"] == "Windows WASAPI":
                        index = host["default_output_device"]
                        if index >= 0 and sd.query_devices(index)["name"] == current["name"]:
                            return sd.RawOutputStream(device=index, latency=0.04, **options)
        except (sd.PortAudioError, OSError, ValueError):
            logging.getLogger(__name__).debug("Cannot use shared WASAPI", exc_info=True)
    return sd.RawOutputStream(latency="low", **options)


class Player:
    def __init__(self, rate):
        import sounddevice as sd

        self.rate = rate
        self.metrics = None
        self.blocks = deque()
        self.block_bytes = 2 * (rate // 50)  # 20 ms of mono PCM16
        self.started = self.ending = False
        self.finished = asyncio.Event()
        loop = asyncio.get_running_loop()

        def signal_finished():
            loop.call_soon_threadsafe(self.finished.set)

        self.stop = sd.CallbackStop
        self.stream = open_output(
            sd, samplerate=rate, channels=1, dtype="int16",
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
        if self.metrics:
            self.metrics.render(offset // 2, frames)
        if offset < len(target):
            target[offset:] = bytes(len(target) - offset)
        if self.ending and not self.blocks:
            raise self.stop

    async def write(self, pcm):
        if len(pcm) % 2:
            raise ValueError("PCM16 数据不完整")
        data = memoryview(pcm)
        for offset in range(0, len(data), self.block_bytes):
            while len(self.blocks) >= 100 and not self.finished.is_set():
                await asyncio.sleep(0.01)
            if self.finished.is_set():
                raise RuntimeError("音频设备意外停止")
            block = data[offset:offset + self.block_bytes]
            if self.metrics:
                self.metrics.enqueue(len(block) // 2)
            self.blocks.append(block)
            # Some drivers request more than 20 ms synchronously during start().
            if not self.started and (len(self.blocks) == 100 or offset + self.block_bytes >= len(data)):
                self.stream.start()
                self.started = True

    async def finish(self):
        self.ending = True
        if self.started:
            # Allow for two seconds of queued PCM plus device latency.
            await asyncio.wait_for(self.finished.wait(), timeout=5)
            if self.blocks:
                raise RuntimeError("音频设备意外停止")

    def reset(self):
        if self.started:
            # PortAudio requires stop after CallbackStop before restarting.
            self.stream.stop()
        self.started = self.ending = False
        self.finished = asyncio.Event()

    def discard(self):
        """Stop pending hardware playback before dropping the old PCM queue."""
        if self.started:
            try:
                self.stream.abort(ignore_errors=False)
            except Exception:
                logging.getLogger(__name__).warning("Cannot reuse audio device", exc_info=True)
                return False
        self.blocks.clear()
        self.started = self.ending = False
        # abort() can schedule a delayed finished.set on the event loop.
        # Its bound method must only signal the previous turn.
        self.finished = asyncio.Event()
        return True

    def close(self):
        try:
            if self.started and not self.finished.is_set():
                self.stream.abort()
        finally:
            self.stream.close()
            self.blocks.clear()
