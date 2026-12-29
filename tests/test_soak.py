"""Offline tests for the endurance runner, without network or model access."""

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
from starlette.websockets import WebSocketState

import desktop
from test_desktop import Socket
from voice_client import VoiceClient
from voice_service.dialogue import handle_dialogue
from voice_service.engine import running_engine


class Loopback(Socket):
    def __init__(self, engine):
        super().__init__()
        self.inbox = asyncio.Queue()
        ws = SimpleNamespace(receive=self.inbox.get, send_json=self.json, send_bytes=self.events.put,
                             application_state=WebSocketState.CONNECTED)
        self.server = asyncio.create_task(handle_dialogue(ws, engine))

    async def json(self, event):
        await self.events.put(json.dumps(event))

    async def send(self, data):
        await self.inbox.put({"type": "websocket.receive", "text": data})

    async def __aexit__(self, *args):
        await self.inbox.put({"type": "websocket.disconnect"})
        await self.server


def test_repeated_cycle_recovers_without_retaining_sessions(tmp_path, monkeypatch):
    from soak import exercise_cycle
    from soak_audio import SyntheticBackend, VirtualAudio

    async def run():
        driver = VirtualAudio()
        monkeypatch.setitem(sys.modules, "sounddevice", driver)
        async with running_engine(SyntheticBackend, tmp_path, 1, 2) as engine:
            monkeypatch.setattr(desktop, "connect", lambda url: Loopback(engine))
            async with VoiceClient(language="zh", metrics=True) as client:
                first = await exercise_cycle(client, driver, engine)
                second = await exercise_cycle(client, driver, engine)
                assert first["digest"] == second["digest"]
                assert first["underruns"] == second["underruns"] == 0
                assert engine.pending == 0 and not client._tasks
                assert driver.open_count == 1
            assert driver.open_count == 0

    asyncio.run(asyncio.wait_for(run(), 5))


def test_resource_limits_distinguish_growth_and_normal_variation():
    from soak import check_resources
    base = dict(rss_mib=100, handles=15, tasks=3, threads=6)
    check_resources(base, dict(base, rss_mib=102), 2, 0)
    for key in ("handles", "tasks", "rss_mib", "threads"):
        with pytest.raises(RuntimeError, match=key):
            check_resources(base, dict(base, **{key: base[key] + 20}), 2, 0)


def test_server_error_invalidates_soak_even_after_recovery():
    import logging
    from soak import monitor_errors

    with pytest.raises(RuntimeError, match="server"):
        with monitor_errors():
            logging.getLogger("voice_service.api").error("lost connection")


def test_silent_playback_is_not_counted_as_success():
    from soak import check_audio

    with pytest.raises(RuntimeError):
        check_audio(dict(outcome="done", played_ms=100, first_signal_ms=None, gate_rejected=False))


@pytest.mark.parametrize("args", [["--cycles", "0"], ["--seconds", "-1"], ["--cycles", "1", "--seconds", "1"]])
def test_invalid_soak_duration(args):
    from soak import parse_args

    with pytest.raises(SystemExit):
        parse_args(args)
