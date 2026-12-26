"""Gate the first PCM packets using measured synthesis speed."""

import numpy as np


def pcm16(samples):
    return np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()


class PlaybackBuffer:
    def __init__(self, strategy, rate, initial_ms):
        self.strategy = strategy
        self.rate = rate
        self.threshold = rate * initial_ms / 1000
        self.pending = bytearray()
        self.elapsed = 0.0
        self.chunks = 0
        self.started = strategy == "realtime"

    def push(self, packet, seconds):
        if self.started:
            return [packet]
        self.pending.extend(packet)
        self.elapsed += seconds
        self.chunks += 1
        frames = len(self.pending) // 2
        if self.strategy == "auto" and self.chunks >= 3 and frames:
            rtf = self.elapsed * self.rate / frames
            if rtf >= 1:
                self.strategy = "complete"
            elif rtf < 0.8:
                self.strategy = "realtime"
            else:
                self.strategy = "buffered"
        if self.strategy == "realtime" or (
            self.strategy == "buffered" and frames >= self.threshold
        ):
            self.started = True
            return self.finish()
        return []

    def finish(self):
        if not self.pending:
            return []
        packet = bytes(self.pending)
        self.pending.clear()
        return [packet]
