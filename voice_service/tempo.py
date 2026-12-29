"""Pitch-preserving PCM16 slowdown for reviewed voice presets."""
import av
import numpy as np


class Tempo:
    def __init__(self, rate, factor, *, startup_ms=0):
        self.rate = rate
        self.factor = factor
        self.startup_bytes = rate * 2 * startup_ms // 1000
        self.startup = bytearray()
        self.graph = None
        self.prefix = bytearray()

    def _start(self):
        graph = av.filter.Graph()
        graph.threads = 1
        source = graph.add_abuffer(sample_rate=self.rate, format="s16", layout="mono")
        graph.link_nodes(source, graph.add("atempo", str(self.factor)), graph.add("abuffersink"))
        graph.configure()
        self.graph = graph

    def _pull(self):
        output = bytearray()
        while True:
            try:
                frame = self.graph.pull()
            except (BlockingIOError, EOFError):
                return output
            output.extend(frame.to_ndarray().tobytes())

    def push(self, pcm):
        data = self._process(pcm)
        if not self.startup_bytes:
            return data
        # A 160 ms input may yield only 110 ms before the next GPU packet.
        self.startup.extend(data)
        if len(self.startup) < self.startup_bytes:
            return b""
        data = self._compact_startup()
        self.startup_bytes = 0
        self.startup.clear()
        return data

    def _compact_startup(self):
        # Keep at least one 160 ms packet plus 50 ms of device prefetch.
        window = 2 * (self.rate // 100)
        spare = len(self.startup) - max(self.startup_bytes, 21 * window)
        if spare < window:
            return bytes(self.startup)
        # A faint decoder tail can precede a long run of digital zeros.
        # Preserve the tail, all nonzero samples and pauses after speech.
        start = 8 * window
        prefix = np.frombuffer(self.startup, "<i2", count=start // 2)
        if prefix.min() <= -64 or prefix.max() >= 64:
            return bytes(self.startup)
        end = start
        silence = bytes(window)
        while end + window <= start + spare and self.startup.startswith(silence, end):
            end += window
        return bytes(self.startup[:start] + self.startup[end:])

    def _process(self, pcm):
        if not pcm:
            return b""
        samples = np.frombuffer(pcm, "<i2")
        if len(samples) >= self.rate // 10 and samples.min() >= -7 and samples.max() <= 7:
            return self._drain() + pcm
        if self.graph is None:
            # FFmpeg can discard inputs shorter than its analysis window.
            if self.prefix or len(samples) < self.rate // 20:
                self.prefix.extend(pcm)
                if len(self.prefix) < self.rate // 10:
                    return b""
                samples = np.frombuffer(bytes(self.prefix), "<i2")
                self.prefix.clear()
            self._start()
        output = bytearray()
        # Small frames let FFmpeg release audio without waiting for another packet.
        step = self.rate // 100
        for pos in range(0, len(samples), step):
            frame = av.AudioFrame.from_ndarray(samples[None, pos:pos + step], format="s16", layout="mono")
            frame.sample_rate = self.rate
            self.graph.push(frame)
            output.extend(self._pull())
        return bytes(output)

    def finish(self):
        data = bytes(self.startup) + self._drain()
        self.startup.clear()
        return data

    def _drain(self):
        if self.graph is None:
            data = bytes(self.prefix)
            self.prefix.clear()
            return data
        self.graph.push(None)
        data = bytes(self._pull())
        self.graph = None
        return data
