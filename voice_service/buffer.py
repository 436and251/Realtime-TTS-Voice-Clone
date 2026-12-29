"""Gate the first PCM packets using measured synthesis speed."""

from math import ceil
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


def _onset(pcm, window):
    frames = np.frombuffer(pcm, "<i2").astype(np.float32).reshape(-1, window // 2)
    amplitude = np.abs(frames)
    # Protect sustained quiet consonants even when window RMS is low.
    active = np.flatnonzero((amplitude.max(axis=1) >= 64)
                            | (np.mean(frames * frames, axis=1) >= 8 ** 2)
                            | (np.mean(amplitude >= 8, axis=1) >= 0.2))
    if not len(active):
        return None
    # A VAE startup click can precede the voice by an entire silent packet.
    # Only ignore isolated, low-level impulses shorter than 2 ms.
    if len(frames) >= 15 and active[0] < 4 and amplitude[:4].max() < 320:
        peaks = np.flatnonzero(amplitude[:4] >= 8)
        if peaks[-1] - peaks[0] + 1 < frames.shape[1] / 5:
            later = active[active >= 4]
            if not len(later):
                return None
            if later[0] - active[0] > 8:
                active = later
    return active[0] * window


class LeadingTrim:
    """Drop only near-silent leading windows, preserving weak attacks."""

    def __init__(self, rate):
        self.window = 2 * (rate // 100)
        self.pending = b""
        self.previous = None
        self.started = False

    def __call__(self, pcm, *, extra_windows=0):
        if self.started:
            prefix, self.pending = self.pending, b""
            return prefix + pcm
        now = monotonic()
        # A partial window could contain a consonant. Keep it unchanged.
        offset = 0
        if not len(pcm) % self.window:
            offset = _onset(pcm, self.window)
            if offset is None:
                self.pending = (self.pending + pcm)[-20 * self.window:]
                self.previous = now
                return b""
        self.started = True
        # A late attack leaves room to wait for one packet instead of
        # starving the device during its initial prefetch. Keep the attack.
        if self.previous is None and 12 * self.window <= offset < len(pcm) <= 16 * self.window:
            self.pending = pcm[offset - 8 * self.window:]
            return b""
        # Budget 50 ms of device prefetch plus 10 ms of scheduling jitter.
        minimum = 16
        if self.previous is not None:
            interval = ceil(round((now - self.previous) * 100, 6))
            minimum = min(26, max(14, interval + 6))
        # Compensate for the tempo filter’s lookahead using existing quiet audio.
        minimum += extra_windows
        prefix = self.pending + pcm[:offset]
        guard = 8 * self.window
        # Save 40 ms only when the discarded part is at the noise floor.
        if len(prefix) >= guard and len(pcm) - offset >= self.window:
            quiet = np.frombuffer(prefix[-guard:-guard // 2], "<i2")
            attack = np.frombuffer(pcm[offset:offset + self.window], "<i2")
            if (quiet.min() >= -4 and quiet.max() <= 4
                    and (attack.min() <= -24 or attack.max() >= 24)):
                guard //= 2
        keep = max(guard, minimum * self.window - (len(pcm) - offset))
        self.pending = b""
        return prefix[-keep:] + pcm[offset:]


class ClauseLevel:
    """Estimate one gain for a loud restart. Never boost quiet speech."""

    def __init__(self, rate):
        self.frames = rate // 100
        self.power = self.count = 0
        self.restart = []
        self.gain = None
        self.fade = 0

    def _speech(self, pcm):
        samples = np.frombuffer(pcm, "<i2")
        length = len(samples) // self.frames * self.frames
        windows = samples[:length].astype(np.float32).reshape(-1, self.frames)
        energy = np.mean(windows * windows, axis=1)
        return energy[energy > 180 ** 2]

    def observe(self, pcm):
        speech = self._speech(pcm)
        self.power += float(speech.sum())
        self.count += len(speech)

    def match(self, pcm):
        if self.count < 10 or self.gain == 1 or not pcm:
            return pcm
        if self.gain is None:
            self.restart.extend(self._speech(pcm)[:10 - len(self.restart)])
            if len(self.restart) < 10:
                return pcm
            ratio = np.sqrt(np.mean(self.restart) / (self.power / self.count))
            # Allow ordinary emphasis. Above 4 dB attenuate by at most 3 dB.
            self.gain = max(0.708, 1.33 / ratio) if ratio > 1.585 else 1
            if self.gain == 1:
                return pcm
        samples = np.frombuffer(pcm, "<i2").astype(np.float32)
        duration = 2 * self.frames
        n = min(len(samples), duration - self.fade)
        if n:
            progress = (self.fade + np.arange(n)) / duration
            samples[:n] *= 1 + (self.gain - 1) * progress
            self.fade += n
        samples[n:] *= self.gain
        return np.rint(samples).astype("<i2").tobytes()


class ClauseJoin:
    """Shorten duplicated quiet padding at one adaptive split, in PCM16 bytes."""

    def __init__(self, rate, *, compact=False):
        self.compact = compact
        self.join_quiet = 0
        self.window = 2 * (rate // 100)  # 10 ms
        self.bytes_per_second = 2 * rate
        self.start = self.previous = None
        self.lagged = False
        self.sent = 0
        self.quiet = 0
        self.voiced = False
        self.held = bytearray()
        self.onset = bytearray()
        self.head_done = False
        self.level = ClauseLevel(rate)

    def _active(self, pcm, *, protect_end=False):
        samples = np.frombuffer(pcm, "<i2").astype(np.float32).reshape(-1, self.window // 2)
        power = np.mean(samples * samples, axis=1)
        if protect_end:
            # Protect weak endings and isolated transients in the cut region.
            return np.flatnonzero((power >= 8 ** 2) | (np.abs(samples).max(axis=1) >= 150))
        return np.flatnonzero(power >= 35 ** 2)

    def audible(self, pcm):
        if len(pcm) % self.window:
            return any(pcm)
        return bool(len(self._active(pcm)))

    def _reserve_needed(self):
        """Keep a packet plus jitter margin while shortening quiet edges."""
        if self.start is None or self.lagged:
            return None
        now = monotonic()
        target = 0.24
        if self.compact and self.previous is not None:
            target = min(0.24, max(0.18, now - self.previous + 0.06))
        self.previous = now
        ahead = self.sent / self.bytes_per_second - (now - self.start)
        if self.sent and ahead <= 0:
            # Once playback has caught up, preserve all remaining padding.
            self.lagged = True
            return None
        return max(0, ceil(round((target - ahead) * 100, 6))) * self.window

    def tail(self, pcm):
        self.level.observe(pcm)
        if self.start is None:
            self.start = monotonic()
        output = self._tail(pcm, 14 if self.compact else 22, self._reserve_needed())
        self.join_quiet = self.quiet - len(self.held)
        return output

    def _tail(self, pcm, padding, needed):
        if len(pcm) % self.window:
            end = len(pcm)
        else:
            active = self._active(pcm, protect_end=self.compact)
            end = (active[-1] + 1) * self.window if len(active) else 0
        if end:
            self.voiced = True
            self.quiet = 0
        keep = min(len(pcm), end + max(0, padding * self.window - self.quiet))
        self.quiet += len(pcm) - end
        if not self.voiced or needed is None or len(self.held) >= self.bytes_per_second:
            keep = len(pcm)
        elif not end and self.held:
            # A temporary dip in reserve need not flush the entire quiet tail.
            self.held.extend(pcm)
            output = bytes(self.held[:needed])
            del self.held[:needed]
            self.sent += len(output)
            return output
        else:
            keep = min(len(pcm), max(keep, needed))
        # Restore a pause in full if speech resumes inside a clause.
        if keep and self.held:
            output = bytes(self.held) + pcm[:keep]
            self.held.clear()
        else:
            output = pcm[:keep]
        self.held.extend(pcm[keep:])
        self.sent += len(output)
        return output

    def head(self, pcm):
        if self.head_done:
            audio = self.level.match(pcm)
            return self._tail(audio, 22, self._reserve_needed()) if self.compact else audio
        needed = self._reserve_needed()
        audio = self.level.match(self._trim_head(pcm, needed))
        if not self.compact or not self.head_done or not audio:
            return audio
        # Start counting trailing silence again, keeping the playback clock.
        self.quiet = 0
        self.voiced = False
        return self._tail(audio, 22, needed)

    def _trim_head(self, pcm, needed):
        self.held.clear()
        if needed is None or len(pcm) % self.window:
            self.head_done = True
            return bytes(self.onset) + pcm
        guard = 8 * self.window
        if self.compact:
            # Padding already released for playback counts toward the same pause.
            guard = max(4 * self.window, 25 * self.window - self.join_quiet)
        end = _onset(pcm, self.window)
        if end is None:
            self.onset.extend(pcm)
            output = bytes(self.onset[:needed])
            del self.onset[:needed]
            self.join_quiet += len(output)
            del self.onset[:-guard]
            self.sent += len(output)
            return output
        self.onset.extend(pcm[:end])
        keep = max(guard, needed - (len(pcm) - end))
        self.head_done = True
        return bytes(self.onset[-keep:]) + pcm[end:]
