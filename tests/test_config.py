"""Configuration boundaries for the CLI, persistent storage and dialogue SDK."""

import asyncio
import json
import os
import sys

import pytest

import chat
import desktop
import server
from test_desktop import devices
from test_voice_client import sockets, until
from voice_client import VoiceClient, VoiceConfig


def test_roundtrip_and_atomic_failure(tmp_path, monkeypatch):
    path = tmp_path / "profiles" / "my.json"
    original = VoiceConfig(voice="测试", device="cuda:1", strategy="buffered", auto_start=True)
    original.save(path)
    assert VoiceConfig.load(path) == original

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        VoiceConfig().save(path)
    assert VoiceConfig.load(path) == original
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("bad", [
    "[]", "{", '{"voice":"../x"}', '{"warm_voice":".."}', '{"port":true}', '{"device":"gpu"}',
    '{"strategy":"slow"}', '{"startup_timeout":NaN}', '{"steps":0}', '{"auto_start":"false"}',
    '{"api_key":"SECRET"}', '{"language":"invalid"}', '{"steps":2,"steps":5}',
])
def test_invalid_files_fail_without_exposing_values(tmp_path, bad):
    path = tmp_path / "config.json"
    path.write_text(bad, encoding="utf8")
    with pytest.raises(ValueError) as error:
        VoiceConfig.load(path)
    assert "SECRET" not in str(error.value)
    assert path.read_text(encoding="utf8") == bad


def test_save_only_does_not_start_service_or_store_secrets(tmp_path, monkeypatch):
    path = tmp_path / "voice.json"
    monkeypatch.setenv("VOICE_LLM_API_KEY", "SECRET")
    monkeypatch.setattr(sys, "argv", ["desktop.py", "--save-config", str(path), "--auto-start",
                                      "--voice", "amy", "--device", "cpu", "--strategy", "complete"])
    monkeypatch.setattr(desktop, "service_context", lambda _: pytest.fail("started"))
    asyncio.run(desktop.console())
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["auto_start"] and data["voice"] == "amy"
    assert data["device"] == "cpu" and data["strategy"] == "complete"
    assert "SECRET" not in path.read_text(encoding="utf8")


@pytest.mark.parametrize("module", [desktop, chat])
def test_cli_overrides_file_without_mutating_it(tmp_path, monkeypatch, module):
    path = tmp_path / "prefs.json"
    config = VoiceConfig(voice="amy", auto_start=True, device="mps", port=9876, steps=8, metrics=True)
    config.save(path)
    argv = ["client", "--config", str(path), "--no-auto-start", "--no-metrics", "--device", "cpu"]
    if module is chat:
        argv.extend(["hello", "--model", "demo"])
    monkeypatch.setattr(sys, "argv", argv)

    async def inspect(args):
        assert not args.auto_start and not args.metrics
        assert args.device == "cpu" and args.port == 9876
        assert args.steps == 8 and args.voice == "amy"

    monkeypatch.setattr(module, "run_console", inspect)
    asyncio.run(chat.main() if module is chat else desktop.console())
    assert VoiceConfig.load(path) == config


def test_server_reads_only_service_fields(tmp_path):
    path = tmp_path / "prefs.json"
    VoiceConfig(device="cuda:1", warm_voice="amy", port=9876, strategy="complete").save(path)
    args = server.parse_args(["--config", str(path), "--port", "9877"])
    assert (args.device, args.warm_voice, args.port) == ("cuda:1", "amy", 9877)
    assert not hasattr(args, "strategy")
    assert args.cuda_graphs and args.cpu_optimizations and args.dit_preconvert


def test_sdk_reads_once_and_only_sends_dialogue_fields(tmp_path, devices, sockets):
    path = tmp_path / "settings.json"
    VoiceConfig(voice="amy", device="mps", strategy="complete", port=9876, steps=8).save(path)

    async def exercise():
        async with VoiceClient.from_config(path, steps=9) as client:
            path.unlink()
            await client.start(voice="bob")
            await until(lambda: sockets and sockets[0].sent)
            assert sockets[0].url == "ws://127.0.0.1:9876/v1/dialogue"
            assert sockets[0].sent[0] == dict(type="start", voice="bob", steps=9, mode="auto",
                                            language="auto", strategy="complete", initial_ms=500)

    asyncio.run(asyncio.wait_for(exercise(), 3))


def test_invalid_save_never_overwrites_user_files(tmp_path):
    for name in ("prompt.wav", "settings.json"):
        path = tmp_path / name
        path.write_bytes(b"original")
        with pytest.raises(ValueError):
            VoiceConfig().save(path)
        assert path.read_bytes() == b"original"


def test_update_in_place_preserves_unspecified_settings(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    VoiceConfig(voice="amy", strategy="complete", auto_start=True).save(path)
    monkeypatch.setattr(sys, "argv", ["desktop.py", "--config", str(path), "--strategy", "auto",
                                     "--no-auto-start", "--save-config", str(path)])
    asyncio.run(desktop.console())
    assert VoiceConfig.load(path) == VoiceConfig(voice="amy")


def test_missing_file_fails_before_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["desktop.py", "--config", str(tmp_path / "missing.json")])
    monkeypatch.setattr(desktop, "service_context", lambda _: pytest.fail("started"))
    with pytest.raises(SystemExit) as error:
        asyncio.run(desktop.console())
    assert error.value.code == 2


def test_no_file_keeps_original_client_frame():
    import argparse
    from voice_service.config_cli import client_args, dialogue_options

    args = client_args(argparse.ArgumentParser(), [])
    assert dialogue_options(args) == dict(voice=None, language="auto", strategy="auto")
    assert args.port == 9880 and not args.auto_start and not args.metrics


def test_sdk_accepts_config_object_and_explicit_device():
    config = VoiceConfig(auto_start=True, device="cpu", port=8999)
    client = VoiceClient.from_config(config, device="cuda", queue_size=1)
    assert client.service.requested == "cuda:0" and client.service.port == 8999
    assert config.device == "cpu"
