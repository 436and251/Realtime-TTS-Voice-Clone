import asyncio
import sys
from types import SimpleNamespace

import pytest

from voice_service import buffer
from voice_service.playback import Player


@pytest.mark.parametrize("rate", [16000, 48000])
def test_keep_weak_onset_and_interior_pause_across_packets(rate):
    trim = buffer.LeadingTrim(rate)
    quiet = b"\x01\0" * (rate // 100)
    weak = b"\x0a\0" * (rate // 100)
    voice = b"\x10\x07" * (rate // 100)
    assert trim(quiet * 32) == b""
    assert trim(quiet * 3 + weak * 8 + voice * 5) == quiet * 8 + weak * 8 + voice * 5
    assert trim(quiet * 30 + voice) == quiet * 30 + voice


def test_preserve_immediate_attack_short_packets_and_minimum_buffer():
    voice = b"\x01\x03" * 160
    silence = bytes(320)
    assert buffer.LeadingTrim(16000)(voice + silence * 20) == voice + silence * 20
    assert buffer.LeadingTrim(16000)(voice[:2]) == voice[:2]
    trim = buffer.LeadingTrim(16000)
    assert trim(silence * 16) == b""
    assert trim(silence * 15 + voice) == silence * 13 + voice


@pytest.mark.parametrize("other,fail,device", [(False, False, 7), (True, False, None), (False, True, None)])
def test_prefer_matching_shared_output_with_fallback(monkeypatch, other, fail, device):
    def open_stream(**kwargs):
        if kwargs.get("device") == 7 and fail:
            raise OSError("unsupported device format")
        return kwargs

    def query_devices(index=None, kind=None):
        if index == 7:
            return dict(name="Other" if other else "Phones", index=7, hostapi=1)
        return dict(name="Phones", index=4, hostapi=0)

    sd = SimpleNamespace(RawOutputStream=open_stream, query_devices=query_devices,
                         query_hostapis=lambda: [dict(name="MME"), dict(name="Windows WASAPI",
                                                                         default_output_device=7)],
                         CallbackStop=Exception, PortAudioError=OSError)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(sys, "platform", "win32")

    async def exercise():
        assert Player(48000).stream.get("device") == device

    asyncio.run(exercise())


@pytest.mark.parametrize("strategy,windows", [("realtime", 8), ("auto", 35)])
def test_dialogue_preserves_first_consonant_and_buffered_audio(tmp_path, strategy, windows):
    import numpy as np
    from fastapi.testclient import TestClient
    from conftest import ToneBackend
    from voice_service.api import create_app

    weak = b"\x0c\0" * 1600
    voiced = b"\x11\x01" * 1600

    class Padded(ToneBackend):
        def generate(self, *args):
            yield np.frombuffer(bytes(320 * 35) + weak + voiced, "<i2") / 32768

    with TestClient(create_app(Padded, tmp_path), base_url="http://localhost") as client:
        with client.websocket_connect("ws://localhost/v1/dialogue") as ws:
            ws.send_json({"type": "start", "strategy": strategy})
            ws.send_json({"type": "delta", "text": "静かな朝です。"})
            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "start"
            assert ws.receive_json()["type"] == "segment"
            assert ws.receive_bytes() == bytes(320 * windows) + weak + voiced
            assert ws.receive_json()["type"] == "done"


def test_first_callback_can_consume_the_available_packet(monkeypatch):
    from test_desktop import Device, Stop

    rendered = []

    class Immediate(Device):
        def start(self):
            super().start()
            rendered.append(self.read(1600))  # 50 ms at 16 kHz

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        RawOutputStream=Immediate, CallbackStop=Stop))

    async def exercise():
        player = Player(16000)
        await player.write(b"\x10\x01" * 2560)
        assert rendered == [b"\x10\x01" * 800]
        assert player.stream.read(3520) == b"\x10\x01" * 1760
        player.close()

    asyncio.run(exercise())


def test_weak_decoder_click_with_long_quiet_tail_does_not_start_playback():
    click = bytes(940) + b"\x28\x01" * 10 + bytes(4160)
    trim = buffer.LeadingTrim(16000)
    assert trim(click) == b""
    consonant = b"\x0a\0" * 800
    vowel = b"\x20\x08" * 1760
    assert trim(consonant + vowel) == bytes(2560) + consonant + vowel


@pytest.mark.parametrize("prefix", [
    b"\x20\x01" * 10 + bytes(320) + b"\x0a\0" * 400,
    b"\x0a\0" * 80,
    b"\x20\x08" * 10,
])
def test_preserve_bursts_followed_by_speech_and_sustained_weak_starts(prefix):
    pcm = prefix.ljust(5120, b"\0")
    assert buffer.LeadingTrim(16000)(pcm) == pcm


def test_slow_second_packet_preserves_extra_quiet_for_device_prefetch(monkeypatch):
    ticks = iter([1.0, 1.19])
    monkeypatch.setattr(buffer, "monotonic", lambda: next(ticks))
    trim = buffer.LeadingTrim(16000)
    window = bytes(320)
    assert trim(window * 16) == b""
    speech = b"\x01\x08" * 1600
    assert trim(window * 6 + speech) == window * 15 + speech


def test_long_silence_with_clear_attack_keeps_short_preroll_and_complete_audio():
    trim = buffer.LeadingTrim(16000)
    assert trim(bytes(320 * 16)) == b""
    attack = b"\x20\x02" * 1920
    assert trim(bytes(320 * 4) + attack) == bytes(320 * 4) + attack


def test_keep_full_guard_for_low_level_breath_before_attack():
    trim = buffer.LeadingTrim(16000)
    breath = b"\x06\0" * 640
    assert trim(bytes(320 * 12) + breath) == b""
    attack = b"\x20\x02" * 1920
    assert trim(bytes(320 * 4) + attack) == breath + bytes(320 * 4) + attack

@pytest.mark.parametrize("interval,expected", [(0.119, 18), (0.121, 19), (0.14, 20), (0.40, 26)])
def test_keep_device_and_jitter_reserve_for_normal_packet_times(monkeypatch, interval, expected):
    ticks = iter([0., interval])
    monkeypatch.setattr(buffer, "monotonic", lambda: next(ticks))
    trim = buffer.LeadingTrim(48000)
    window = bytes(960)
    assert trim(window * 16) == b""
    voice = b"\x40\x01" * 480 * 10
    assert trim(window * 6 + voice) == window * (expected - 10) + voice


def test_first_packet_without_speed_estimate_keeps_available_160ms():
    pcm = bytes(960 * 10) + b"\x40\x01" * 480 * 6
    assert buffer.LeadingTrim(48000)(pcm) == pcm


def test_late_first_attack_waits_for_reserve_without_losing_weak_audio():
    trim = buffer.LeadingTrim(48000)
    window = bytes(960)
    weak = b"\x0d\0" * 96 + bytes(768)
    click = bytes(2700) + b"\x23\x01" * 42
    packet = click.ljust(15 * 960, b"\0") + weak
    assert trim(packet) == b""
    assert trim.pending == window * 8 + weak
    speech = b"\x10\x01" * 7680
    assert trim(speech) == window * 8 + weak + speech
    assert not trim.pending
    assert trim(speech) == speech


def test_single_packet_late_onset_is_flushed_through_clause_join(tmp_path, monkeypatch):
    import numpy as np
    from fastapi.testclient import TestClient
    from conftest import ToneBackend
    from voice_service.api import create_app

    from voice_service import segmentation

    ticks = iter([1., 1.5])
    monkeypatch.setattr(segmentation, "monotonic", lambda: next(ticks))
    attack = b"\x11\x01" * 160

    class Short(ToneBackend):
        def generate(self, *args):
            yield np.frombuffer(bytes(320 * 15) + attack, "<i2") / 32768

    with TestClient(create_app(Short, tmp_path), base_url="http://localhost") as client:
        with client.websocket_connect("ws://localhost/v1/dialogue") as ws:
            ws.send_json({"type": "start", "strategy": "realtime"})
            ws.send_json({"type": "delta", "text": "雨がやんだら"})
            ws.send_json({"type": "delta", "text": "、"})
            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "start"
            assert ws.receive_json()["type"] == "segment"
            assert ws.receive_bytes() == bytes(320 * 8) + attack
            assert ws.receive_json()["type"] == "done"
