"""Async client for Voice Maker's local dialogue service."""

import asyncio
from collections.abc import AsyncIterable

from desktop import Speaker
from voice_service.config import VoiceConfig
from voice_service.lifecycle import LocalService, ServiceState
from voice_service.session import VoiceSession, VoiceState

__all__ = ["LocalService", "ServiceState", "VoiceClient", "VoiceConfig", "VoiceSession", "VoiceState"]


class VoiceClient:
    """Use one client per playback channel and asyncio event loop."""

    @classmethod
    def from_config(cls, config, **overrides):
        """Snapshot a JSON file or VoiceConfig. Explicit SDK options take priority."""
        if not isinstance(config, VoiceConfig):
            config = VoiceConfig.load(config)
        settings = config.model_dump()
        for key in settings:
            if key in overrides:
                settings[key] = overrides.pop(key)
        validated = VoiceConfig(**settings)
        return cls(**validated.model_dump(), **overrides)

    def __init__(self, port=9880, *, queue_size=64, on_state=None, auto_start=False,
                 device="auto", warm_voice=None, startup_timeout=180, **defaults):
        if type(queue_size) is not int or queue_size < 1:
            raise ValueError("queue_size must be a positive integer")
        self.service = None
        if auto_start:
            self.service = LocalService(port, device=device, warm_voice=warm_voice,
                                        startup_timeout=startup_timeout)
        self._speaker = Speaker(port)
        self._defaults = defaults
        self._on_state = on_state
        self._limit = queue_size
        self._closed = False
        self._tasks = set()
        self.current: VoiceSession | None = None

    @property
    def state(self) -> VoiceState:
        return self.current.state if self.current else VoiceState.IDLE

    async def __aenter__(self):
        self._check_open()
        if self.service:
            await self.service.start()
        try:
            await self._speaker.__aenter__()
        except BaseException:
            if self.service:
                await self.service.close()
            raise
        return self

    async def __aexit__(self, *exc):
        await self.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("VoiceClient is closed")

    def _begin(self, source, options):
        self._check_open()
        settings = self._defaults | options
        listener = settings.pop("on_state", self._on_state)
        on_cancel = settings.pop("on_cancel", None)
        turn = VoiceSession(self._speaker, self._limit, listener, source is None, on_cancel)
        stream = turn._stream() if source is None else source
        task = self._speaker.play(stream, _listener=turn, **settings)
        # Replaced sockets may still be closing while the next reply starts.
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        self.current = turn
        turn._attach(task)
        return turn

    async def start(self, **options) -> VoiceSession:
        """Start a push session. The first write need not wait for the handshake."""
        if self.service and self.service.state != ServiceState.READY:
            self._check_open()
            await self.service.start()
        return self._begin(None, options)

    async def replace(self, **options) -> VoiceSession:
        return await self.start(**options)

    async def play(self, deltas: AsyncIterable[str], **options):
        """Play an existing asynchronous text stream and wait for completion."""
        if not isinstance(deltas, AsyncIterable):
            raise TypeError("Expected an async iterable of text deltas")
        if self.service and self.service.state != ServiceState.READY:
            self._check_open()
            await self.service.start()
        source = aiter(deltas)
        turn = self._begin(source, options)
        try:
            return await turn._task
        finally:
            # Cancellation can land in socket.send while the generator is at yield.
            close = getattr(source, "aclose", None)
            if close:
                await close()

    async def interrupt(self):
        if self.current:
            await self.current.interrupt()

    async def close(self):
        """Stop playback and release all outstanding sockets and the idle device."""
        if self._closed:
            return
        self._closed = True
        try:
            await self._close_playback()
        finally:
            if self.service:
                await self.service.close()

    async def _close_playback(self):
        self._speaker._stop("closed")
        await self.interrupt()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._speaker.__aexit__(None, None, None)
        self.current = None
        self._defaults.clear()
        self._on_state = None
