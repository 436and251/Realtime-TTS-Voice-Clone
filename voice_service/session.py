"""State and bounded input for a single desktop reply."""

import asyncio
import logging
import traceback
from collections import deque
from enum import StrEnum
from uuid import uuid4


FLUSH = object()


class VoiceState(StrEnum):
    IDLE = "idle"
    RECEIVING = "receiving"
    GENERATING = "generating"
    BUFFERING = "buffering"
    PLAYING = "playing"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class VoiceSession:
    """One event loop owns the input buffer and all state transitions."""

    def __init__(self, speaker, limit, on_state, push, on_cancel=None):
        self.id = uuid4().hex
        self.state = VoiceState.IDLE
        self.error = None
        self.rejected = False
        self.cancel_reason = None
        self._on_cancel = on_cancel
        self._speaker = speaker
        self._notify = on_state
        self._limit = limit
        self._push = push
        self._sealed = False
        self._pending = deque()
        self._readable = asyncio.Event()
        self._writable = asyncio.Event()
        self._writable.set()

    def _change(self, state):
        self.state = state
        if self._notify:
            try:
                self._notify(self, state)
            except Exception:
                logging.getLogger(__name__).exception("Voice state callback failed")

    def _attach(self, task):
        self._task = task
        task.add_done_callback(self._done)
        self._change(VoiceState.RECEIVING)

    def _segment(self, rejected):
        if rejected:
            self.rejected = True
            self._stop_input("rejected")
        if self.state == VoiceState.RECEIVING:
            self._change(VoiceState.GENERATING)

    def _buffering(self):
        self._change(VoiceState.BUFFERING)

    def _playing(self):
        self._change(VoiceState.PLAYING)

    def _done(self, task):
        self._seal(discard=True)
        if task.cancelled():
            # Consume the task's saved cancellation traceback. Future awaits
            # still raise CancelledError without retaining the closed socket.
            try:
                task.exception()
            except asyncio.CancelledError:
                pass
            self._stop_input("interrupted")
            self._change(VoiceState.INTERRUPTED)
        elif task.exception() is not None:
            self.error = task.exception()
            traceback.clear_frames(self.error.__traceback__)
            self._stop_input("failed")
            self._change(VoiceState.FAILED)
        else:
            self._change(VoiceState.COMPLETED)
        # A saved history item must not own the live player or producer callbacks.
        self._speaker = self._notify = self._on_cancel = None

    def _stop_input(self, reason):
        if self.cancel_reason is not None:
            return
        self.cancel_reason = reason
        self._seal(discard=True)
        if self._on_cancel:
            try:
                self._on_cancel(self, reason)
            except Exception:
                logging.getLogger(__name__).exception("Voice cancellation callback failed")

    def _seal(self, *, discard=False):
        self._sealed = True
        if discard:
            self._pending.clear()
        # Both the sender and blocked producers must wake even if the queue is full.
        self._writable.set()
        self._readable.set()

    async def _stream(self):
        while True:
            while self._pending:
                item = self._pending.popleft()
                self._writable.set()
                yield item
            if self._sealed:
                return
            self._readable.clear()
            await self._readable.wait()

    async def _put(self, item):
        if not self._push:
            raise RuntimeError("Cannot write to an iterator-driven session")
        while not self._sealed and len(self._pending) >= self._limit:
            self._writable.clear()
            await self._writable.wait()
        if self.rejected:
            return False
        if self._sealed or self._task.done() or self._task.cancelling():
            raise RuntimeError("Voice session input is closed")
        self._pending.append(item)
        self._readable.set()
        return True

    async def write(self, text: str) -> bool:
        """Queue an exact text delta. False means the speech gate rejected this turn."""
        if not isinstance(text, str):
            raise TypeError("Expected a text delta")
        if len(text) > 16384:
            raise ValueError("Text delta exceeds 16384 characters")
        return await self._put(text)

    async def flush(self) -> bool:
        """Ask the server to synthesize pending text without ending the reply."""
        return await self._put(FLUSH)

    async def finish(self):
        """Seal input and wait for playback, including the device drain."""
        self._seal()
        return await self.wait()

    async def wait(self):
        """Cancelling a passive waiter does not cancel other waiters or playback."""
        return await asyncio.shield(self._task)

    async def interrupt(self):
        """Only stop this turn, even if another turn has already replaced it."""
        self._seal(discard=True)
        if self._speaker is not None and self._speaker.current is self._task and not self._task.cancelling():
            self._speaker.interrupt()
        await asyncio.shield(asyncio.gather(self._task, return_exceptions=True))

    async def close(self):
        await self.interrupt()
