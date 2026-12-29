"""Replacing an active turn must discard old PCM and stale device events."""

import asyncio
import json

import pytest

import desktop
from test_desktop import Socket, devices, tokens


@pytest.mark.parametrize("failure", [False, True])
def test_replacement_reuses_only_successfully_aborted_device(devices, monkeypatch, failure):
    async def exercise():
        sockets = [Socket(), Socket()]
        for socket, pcm in zip(sockets, [b"older!", b"next"]):
            socket.events.put_nowait(json.dumps({"type": "start", "sample_rate": 16000}))
            socket.events.put_nowait(pcm)
        sockets[1].events.put_nowait('{"type":"done"}')
        connections = iter(sockets)
        monkeypatch.setattr(desktop, "connect", lambda url: next(connections))
        async with desktop.Speaker() as speaker:
            first = speaker.play(tokens())
            while not devices or not devices[0].started:
                await asyncio.sleep(0)
            old = devices[0]
            assert old.read(2) == b"ol"

            def abort(ignore_errors=True):
                old.aborted = True
                old.started = False
                if failure and not ignore_errors:
                    raise RuntimeError("device gone")
                old.config["finished_callback"]()

            old.abort = abort
            second = speaker.play(tokens())
            await asyncio.gather(first, return_exceptions=True)
            assert first.cancelled() and old.aborted
            while not devices[-1].started:
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert len(devices) == (2 if failure else 1)
            assert old.closed == failure
            assert devices[-1].read(4) == b"next"
            await second
        assert all(d.closed for d in devices)

    asyncio.run(asyncio.wait_for(exercise(), 3))


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_speaker_initializes_driver_on_platform_thread_without_opening_device(monkeypatch, platform):
    import sys
    monkeypatch.setattr(sys, "platform", platform)
    import threading
    import importlib
    main_thread = threading.get_ident()
    observed = []
    original = importlib.import_module

    def load(name, *args):
        if name == "sounddevice":
            observed.append(threading.get_ident())
            return object()
        return original(name, *args)

    async def exercise():
        monkeypatch.setattr(importlib, "import_module", load)
        speaker = desktop.Speaker()
        assert not observed
        async with speaker:
            assert speaker.idle_player is None
            assert len(observed) == 1
            assert (observed[0] == main_thread) == (platform == "win32")

    asyncio.run(exercise())
