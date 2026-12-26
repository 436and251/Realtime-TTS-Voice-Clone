"""Gate the first PCM packets using measured synthesis speed."""

import numpy as np

MAX_PACKET_BYTES = 64 * 1024


def pcm16(samples):
    return np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()


class PlaybackBuffer:
    def __init__(self, strategy, rate, initial_ms):
        self.strategy = strategy
        self.rate = rate
        self.threshold = rate * initial_ms / 1000
        self.pending = bytearray()
        self.elapsed = 0.0
        self.timed_frames = 0
        self.chunks = 0
        self.started = strategy == "realtime"

    def push(self, packet, seconds):
        if self.started:
            return [packet]
        self.pending.extend(packet)
        # The first chunk also pays for prompt encoding and model prefill.
        if self.chunks:
            self.elapsed += seconds
            self.timed_frames += len(packet) // 2
        self.chunks += 1
        frames = len(self.pending) // 2
        if self.strategy == "auto" and self.chunks >= 3 and self.timed_frames:
            rtf = self.elapsed * self.rate / self.timed_frames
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
        # A complete sentence can exceed the desktop WebSocket message limit.
        # Release the buffer without copying the entire sentence a second time.
        data = memoryview(self.pending)
        self.pending = bytearray()
        return (bytes(data[i:i + MAX_PACKET_BYTES]) for i in range(0, len(data), MAX_PACKET_BYTES))
