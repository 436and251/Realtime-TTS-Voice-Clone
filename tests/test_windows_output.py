"""Windows PortAudio startup and safe same-speaker recovery."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

from test_desktop import Device, Stop
from voice_service.playback import Player


@pytest.fixture
def outputs(monkeypatch):
    opened = []

    def create(**options):
        device = Device(**options)
        opened.append(device)
        return device

    hosts = [dict(name="MME"), dict(name="Windows WASAPI", default_output_device=4)]
    sd = SimpleNamespace(RawOutputStream=create, CallbackStop=Stop, PortAudioError=OSError,
                         query_hostapis=lambda: hosts,
                         query_devices=lambda index=None, **kw: dict(name="Phones", hostapi=0, index=index or 1))
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(sys, "platform", "win32")
    return opened


def fail():
    raise OSError("Error starting stream -9999")


@pytest.mark.parametrize("turn", [False, True])
def test_start_failure_retries_original_mme_without_losing_pcm(outputs, turn):
    async def exercise():
        player = Player(48000)
        first, = outputs
        assert first.config["device"] == 4
        first.start = fail
        if turn:
            player.buffer_turn(b"abcd")
            player.start_turn()
        else:
            await player.write(b"abcd")
        assert first.closed and player.started
        second = outputs[1]
        assert second.config["device"] == 1 and second.started
        assert second.config["samplerate"] == 48000 and second.config["dtype"] == "int16"
        assert second.read(4) == b"abcd"
        player.reset()
        second.start = fail
        with pytest.raises(OSError):
            await player.write(b"ef")
        player.close()
        assert len(outputs) == 2 and second.closed

    asyncio.run(exercise())


def test_no_retry_when_driver_already_consumed_audio(outputs):
    async def exercise():
        player = Player(48000)
        first, = outputs

        def partial():
            assert first.read(2) == b"ab"
            fail()

        first.start = partial
        with pytest.raises(OSError):
            await player.write(b"abcd")
        player.close()
        assert len(outputs) == 1 and first.closed

    asyncio.run(exercise())


def test_fallback_open_failure_reports_error_and_closes_first_stream(outputs, monkeypatch):
    async def exercise():
        player = Player(48000)
        first, = outputs
        first.start = fail

        def unavailable(**options):
            raise OSError("MME unavailable")

        monkeypatch.setattr(sys.modules["sounddevice"], "RawOutputStream", unavailable)
        with pytest.raises(OSError, match="MME unavailable"):
            await player.write(b"abcd")
        player.close()
        assert first.closed

    asyncio.run(exercise())
