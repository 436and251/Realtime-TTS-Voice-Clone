"""PCM16 playback. Restart only after draining or a confirmed device abort."""

import asyncio
import logging
import sys
from collections import deque


# Bound both PCM and per-packet overhead without spilling private speech to disk.
MAX_TURN_BYTES = 256 * 1024 * 1024
MAX_TURN_PACKETS = 65536
STALL_SECONDS = 5
STALL_MESSAGE = "播放设备未响应，请检查默认输出设备后重试"


def _output_routes(sd, **options):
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
                            original = current["index"]
                            stream = sd.RawOutputStream(device=index, latency=0.04, **options)
                            return stream, lambda: sd.RawOutputStream(device=original, latency="low", **options)
        except (sd.PortAudioError, OSError, ValueError):
            logging.getLogger(__name__).debug("Cannot use shared WASAPI", exc_info=True)
    return sd.RawOutputStream(latency="low", **options), None


def open_output(sd, **options):
    return _output_routes(sd, **options)[0]


class Player:
    def __init__(self, rate):
        import sounddevice as sd

        self.rate = rate
        self.metrics = None
        self.blocks = deque()
        self.turn_bytes = 0
        self.block_bytes = 2 * (rate // 50)  # 20 ms of mono PCM16
        self.started = self.ending = False
        self.finished = asyncio.Event()
        loop = asyncio.get_running_loop()

        def signal_finished():
            loop.call_soon_threadsafe(self.finished.set)

        self.stop = sd.CallbackStop
        self._device_errors = (getattr(sd, "PortAudioError", OSError), OSError)
        self.stream, self._fallback = _output_routes(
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

    def buffer_turn(self, pcm):
        """Retain original packet views until the complete reply is ready."""
        if not pcm:
            return
        if len(pcm) % 2:
            raise ValueError("PCM16 数据不完整")
        if self.turn_bytes + len(pcm) > MAX_TURN_BYTES or len(self.blocks) >= MAX_TURN_PACKETS:
            raise ValueError("整轮音频超过缓冲上限，请拆分回复或改用 buffered 策略")
        self.blocks.append(memoryview(pcm))
        self.turn_bytes += len(pcm)
        if self.metrics:
            self.metrics.enqueue(len(pcm) // 2)

    def _start(self):
        first = self.blocks[0]
        try:
            self.stream.start()
        except self._device_errors:
            if not self._fallback:
                raise
            self.stream.close()
            self.stream = None
            # A synchronous callback may already have played part of the reply.
            # Never replay or skip that prefix on another stream.
            if not self.blocks or self.blocks[0] is not first:
                raise
            self.finished = asyncio.Event()
            fallback, self._fallback = self._fallback, None
            logging.getLogger(__name__).warning("WASAPI 启动失败，正在用同一设备的 MME 接口重试")
            self.stream = fallback()
            self.stream.start()
        self.started = True

    def start_turn(self):
        # No further writes. Even a synchronous first callback can drain the
        # entire turn without depending on the event loop to feed more PCM.
        if self.blocks:
            self.ending = True
            self._start()

    async def _wait_for_space(self):
        # A disconnected device may stop invoking both callbacks. Bound the
        # wait only when the streaming queue is full, never on normal writes.
        try:
            async with asyncio.timeout(STALL_SECONDS):
                while len(self.blocks) >= 100 and not self.finished.is_set():
                    await asyncio.sleep(0.01)
        except TimeoutError as exc:
            raise TimeoutError(STALL_MESSAGE) from exc

    async def write(self, pcm):
        if len(pcm) % 2:
            raise ValueError("PCM16 数据不完整")
        data = memoryview(pcm)
        for offset in range(0, len(data), self.block_bytes):
            if len(self.blocks) >= 100:
                await self._wait_for_space()
            if self.finished.is_set():
                raise RuntimeError("音频设备意外停止")
            block = data[offset:offset + self.block_bytes]
            if self.metrics:
                self.metrics.enqueue(len(block) // 2)
            self.blocks.append(block)
            # Some drivers request more than 20 ms synchronously during start().
            if not self.started and (len(self.blocks) == 100 or offset + self.block_bytes >= len(data)):
                self._start()

    async def finish(self):
        self.ending = True
        if self.started:
            # Keep the original stall deadline, but allow a long preloaded
            # turn to take as many intervals as needed while it drains.
            while True:
                remaining = len(self.blocks)
                try:
                    await asyncio.wait_for(self.finished.wait(), timeout=STALL_SECONDS)
                    break
                except TimeoutError as exc:
                    if not self.turn_bytes or len(self.blocks) >= remaining:
                        raise TimeoutError(STALL_MESSAGE) from exc
            if self.blocks:
                raise RuntimeError("音频设备意外停止")

    def reset(self):
        if self.started:
            # PortAudio requires stop after CallbackStop before restarting.
            self.stream.stop()
        self.started = self.ending = False
        self.turn_bytes = 0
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
        self.turn_bytes = 0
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
            if self.stream is not None:
                self.stream.close()
            self.blocks.clear()
