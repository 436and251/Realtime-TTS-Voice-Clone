"""Gate the first PCM packets using measured synthesis speed."""

from time import monotonic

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


class ClauseJoin:
    """Shorten duplicated quiet padding at one adaptive split, in PCM16 bytes."""

    def __init__(self, rate):
        self.window = 2 * (rate // 100)  # 10 ms
        self.bytes_per_second = 2 * rate
        self.start = None
        self.lagged = False
        self.sent = 0
        self.quiet = 0
        self.voiced = False
        self.held = bytearray()
        self.onset = bytearray()
        self.finished = False

    def _active(self, pcm):
        samples = np.frombuffer(pcm, "<i2").astype(np.float32).reshape(-1, self.window // 2)
        return np.flatnonzero(np.mean(samples * samples, axis=1) >= 35 ** 2)

    def audible(self, pcm):
        if len(pcm) % self.window:
            return any(pcm)
        return bool(len(self._active(pcm)))

    def _has_reserve(self, extra=0):
        if self.start is None or self.lagged:
            return False
        ahead = self.sent / self.bytes_per_second - (monotonic() - self.start)
        if self.sent and ahead <= 0:
            # Once playback has caught up, preserve all remaining padding.
            self.lagged = True
            return False
        return ahead + extra / self.bytes_per_second > 0.24

    def tail(self, pcm):
        if self.start is None:
            self.start = monotonic()
        if len(pcm) % self.window:
            end = len(pcm)
        else:
            active = self._active(pcm)
            end = (active[-1] + 1) * self.window if len(active) else 0
        if end:
            self.voiced = True
            self.quiet = 0
        keep = min(len(pcm), end + max(0, 22 * self.window - self.quiet))
        self.quiet += len(pcm) - end
        if not self.voiced or not self._has_reserve(keep) or len(self.held) >= self.bytes_per_second:
            keep = len(pcm)
        # Restore a pause in full if speech resumes inside the first clause.
        if keep and self.held:
            output = bytes(self.held) + pcm[:keep]
            self.held.clear()
        else:
            output = pcm[:keep]
        self.held.extend(pcm[keep:])
        self.sent += len(output)
        return output

    def head(self, pcm):
        if self.finished:
            return pcm
        self.held.clear()
        if not self._has_reserve() or len(pcm) % self.window:
            self.finished = True
            return bytes(self.onset) + pcm
        active = self._active(pcm)
        end = active[0] * self.window if len(active) else len(pcm)
        self.onset.extend(pcm[:end])
        del self.onset[:-8 * self.window]
        if not len(active):
            return b""
        self.finished = True
        return bytes(self.onset) + pcm[end:]
