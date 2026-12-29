"""Desktop measurements for one reply, independent of the server clock."""

from time import perf_counter

from .metrics import elapsed_ms


class PlaybackMetrics:
    def __init__(self, options, ttft_ms):
        self.start = perf_counter()
        self.options = {
            "voice": options.get("voice"), "strategy": options.get("strategy", "auto"),
            "steps": options.get("steps", 6), "ttft_ms": ttft_ms,
        }
        self.rate = None
        self.playback_policy = "stream"
        self.trace_id = self.server = None
        self.text = self.packet = self.playback = self.signal = None
        self.interrupted = self.stopped = None
        self.received = self.queued = self.played = self.peak = 0
        self.underruns = self.missing = self.pending = 0
        self.first_active = self.last_active = self.max_gap = None
        self.new_segment = False
        self.rejected = False

    def receive(self, pcm):
        # Scan on the receiver, never in PortAudio. Compare both signs to avoid abs(-32768).
        if self.packet is None:
            self.packet = perf_counter()
        import numpy as np

        samples = np.frombuffer(pcm, "<i2")
        active = (samples >= 128) | (samples <= -128)
        if active.any():
            first = self.received + int(active.argmax())
            if self.first_active is None:
                self.first_active = first
            if self.new_segment and self.last_active is not None:
                gap = first - self.last_active - 1
                self.max_gap = max(self.max_gap or 0, gap)
            self.last_active = self.received + len(samples) - 1 - int(active[::-1].argmax())
            self.new_segment = False
        self.received += len(samples)

    def enqueue(self, frames):
        self.queued += frames
        self.peak = max(self.peak, self.queued - self.played)

    def render(self, frames, capacity):
        # A shortage only counts once PCM resumes. Ignore trailing device padding.
        if frames:
            if self.playback is None:
                self.playback = perf_counter()
            if self.pending:
                self.missing += self.pending
                self.underruns += 1
                self.pending = 0
            if (self.signal is None and self.first_active is not None
                    and self.first_active < self.played + frames):
                self.signal = perf_counter() + (self.first_active - self.played) / self.rate
            self.played += frames
        if self.played:
            self.pending += capacity - frames

    def report(self, outcome):
        def duration(frames):
            if frames is not None and self.rate:
                return round(frames * 1000 / self.rate, 3)

        return {
            **self.options, "outcome": outcome, "trace_id": self.trace_id,
            "server": self.server, "gate_rejected": self.rejected,
            "playback": self.playback_policy,
            "turn_wait_ms": elapsed_ms(self.packet, self.playback) if self.playback_policy == "turn" else None,
            "first_text_ms": elapsed_ms(self.start, self.text),
            "first_packet_ms": elapsed_ms(self.start, self.packet),
            "first_playback_ms": elapsed_ms(self.start, self.playback),
            "first_signal_ms": elapsed_ms(self.start, self.signal),
            "text_to_signal_ms": elapsed_ms(self.text, self.signal),
            "total_ms": elapsed_ms(self.start, perf_counter()),
            "interrupt_ms": elapsed_ms(self.interrupted, self.stopped),
            "played_ms": duration(self.played),
            "peak_buffer_ms": duration(self.peak),
            "buffer_ms": duration(self.queued - self.played),
            "underruns": self.underruns,
            "underrun_ms": duration(self.missing),
            "max_gap_ms": duration(self.max_gap),
        }
