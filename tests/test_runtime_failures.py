"""Startup and device failures that synthetic successful turns do not exercise."""

import asyncio
import os
import sys
import tempfile

import pytest

from test_desktop import devices
from voice_service import playback
from voice_service.backend import VoxBackend


@pytest.mark.parametrize("resident", [False, True])
def test_windows_model_load_prepares_cache_before_imports(monkeypatch, tmp_path, resident):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    load = VoxBackend.resident if resident else VoxBackend.load
    with pytest.raises(ModuleNotFoundError, match="torch"):
        load("cpu", 8)
    assert os.getenv("NUMBA_CACHE_DIR") == str(tmp_path / "voice-maker-numba")


@pytest.mark.parametrize("turn", [False, True])
def test_stalled_device_fails_instead_of_hanging(devices, monkeypatch, turn):
    monkeypatch.setattr(playback, "STALL_SECONDS", .03, raising=False)

    async def exercise():
        player = playback.Player(48000)
        try:
            with pytest.raises(TimeoutError, match="播放设备"):
                if turn:
                    player.buffer_turn(bytes(1920))
                    player.start_turn()
                    await player.finish()
                else:
                    await player.write(bytes(1920 * 101))
        finally:
            player.close()
        assert devices[0].aborted and devices[0].closed

    asyncio.run(asyncio.wait_for(exercise(), 1))


def test_start_failure_reports_missing_runtime_packages(monkeypatch):
    from importlib import util
    from voice_service import lifecycle

    monkeypatch.setattr(util, "find_spec", lambda name: None if name in {"fastapi", "voxcpm"} else True)
    message = lifecycle.startup_failure(1, None)
    assert "fastapi" in message and "voxcpm" in message
    assert sys.executable in message and "1" in message


def test_start_failure_explains_missing_warm_voice(monkeypatch, tmp_path):
    from importlib import util
    from voice_service import lifecycle

    monkeypatch.setattr(util, "find_spec", lambda name: True)
    monkeypatch.setattr(lifecycle, "__file__", str(tmp_path / "voice_service" / "lifecycle.py"))
    assert "找不到参考音频" in lifecycle.startup_failure(3, "missing-test-template")
