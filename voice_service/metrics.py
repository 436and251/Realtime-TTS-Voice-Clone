"""Per-reply generation measurements. Only the worker times generator advancement."""

import logging
from time import perf_counter
from uuid import uuid4


def elapsed_ms(start, end):
    if start is not None and end is not None:
        return round((end - start) * 1000, 3)


class GenerationMetrics:
    def __init__(self, rate, device, steps):
        self.trace_id = uuid4().hex
        self.rate = rate
        self.device = device
        self.steps = steps
        self.origin = self.split = self.inference = self.generated = self.sent = None
        self.segments = 0
        self.queue = 0.
        self.compute = 0.
        self.frames = 0

    def text(self):
        if self.origin is None:
            self.origin = perf_counter()

    def segment(self):
        if self.split is None:
            self.split = perf_counter()
        self.segments += 1

    def measure(self, source, queued):
        # Never include downstream backpressure or the time spent suspended at yield.
        start = perf_counter()
        self.queue += start - queued
        if self.inference is None:
            self.inference = start
        try:
            while True:
                chunk = next(source, None)
                end = perf_counter()
                self.compute += end - start
                if chunk is None:
                    return
                if self.generated is None and len(chunk):
                    self.generated = end
                self.frames += len(chunk)
                yield chunk
                start = perf_counter()
        finally:
            source.close()

    def close_cancelled(self, chunks, cancelled_at):
        # Runs behind outstanding native work, without delaying the cancel response.
        chunks.close()
        logging.getLogger("uvicorn.error").info(
            "trace_id=%s cancel_release_ms=%.3f", self.trace_id,
            (perf_counter() - cancelled_at) * 1000,
        )

    def report(self):
        seconds = self.frames / self.rate
        return {
            "trace_id": self.trace_id, "device": self.device, "steps": self.steps,
            "segments": self.segments,
            "first_segment_ms": elapsed_ms(self.origin, self.split),
            "first_inference_ms": elapsed_ms(self.origin, self.inference),
            "first_generated_ms": elapsed_ms(self.origin, self.generated),
            "first_send_ms": elapsed_ms(self.origin, self.sent),
            "queue_ms": round(self.queue * 1000, 3),
            "generation_ms": round(self.compute * 1000, 3),
            "generated_ms": round(seconds * 1000, 3),
            "rtf": round(self.compute / seconds, 4) if seconds else None,
        }
