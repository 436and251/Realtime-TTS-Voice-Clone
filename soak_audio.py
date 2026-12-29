"""Isolated test doubles for soak.py. No driver, audio files or model downloads."""

import asyncio
import hashlib
from time import monotonic

import numpy as np


class SyntheticBackend:
    rate = 16000
    device = "cpu"

    def prepare(self, path, transcript):
        return None

    def generate(self, text, voice, steps, streaming):
        # Distinct markers make repeated control audio sensitive to stale samples.
        yield np.full(320, .1 + (len(text) % 10) / 50, dtype=np.float32)
        yield np.full(320, -.15, dtype=np.float32)


class VirtualAudio:
    class CallbackStop(Exception):
        pass

    def __init__(self):
        self.open_count = 0
        self.digest = None

    def RawOutputStream(self, **options):
        return Output(self, **options)


class Output:
    """Request 20 ms blocks on a monotonic schedule and discard the rendered bytes."""

    def __init__(self, driver, samplerate, callback, finished_callback, **options):
        self.driver = driver
        self.frames = samplerate // 50
        self.render = callback
        self.finished = finished_callback
        self.task = None
        self.closed = False
        driver.open_count += 1

    def start(self):
        if self.closed or self.task is not None:
            raise RuntimeError("Invalid virtual output restart")
        self.driver.digest = hashlib.sha256()
        self.task = asyncio.create_task(self._pump())

    async def _pump(self):
        target = monotonic()
        block = bytearray(2 * self.frames)
        while True:
            try:
                self.render(block, self.frames, None, None)
            except self.driver.CallbackStop:
                self.driver.digest.update(block)
                self.finished()
                return
            self.driver.digest.update(block)
            target += .02
            await asyncio.sleep(max(0., target - monotonic()))

    def abort(self, ignore_errors=True):
        if self.task:
            self.task.cancel()
            self.task = None

    def stop(self):
        self.abort()

    def close(self):
        if not self.closed:
            self.abort()
            self.driver.open_count -= 1
            self.closed = True
