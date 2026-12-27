"""Only trim quiet edges when the client has enough audio in reserve."""
from voice_service import buffer

# One 10 ms window at 16 kHz.
VOICE = b"\x00\x08" * 160
QUIET = b"\x04\x00" * 160


def test_join_shortens_double_padding_and_keeps_onset():
    join = buffer.ClauseJoin(16000)
    assert join.tail(VOICE * 100) == VOICE * 100
    assert join.tail(QUIET * 60) == QUIET * 22
    assert join.head(QUIET * 16) == b""
    assert join.head(QUIET * 4 + VOICE) == QUIET * 8 + VOICE
    assert join.head(QUIET * 50) == QUIET * 50


def test_keep_internal_pause_and_first_packet():
    join = buffer.ClauseJoin(16000)
    assert join.tail(QUIET * 50) == QUIET * 50
    assert join.tail(VOICE * 90 + QUIET * 40) == VOICE * 90 + QUIET * 22
    assert join.tail(VOICE) == QUIET * 18 + VOICE
    assert join.head(QUIET * 3 + VOICE) == QUIET * 3 + VOICE


def test_slow_inference_keeps_playback_reserve(monkeypatch):
    monkeypatch.setattr(buffer, "monotonic", lambda: 1)
    join = buffer.ClauseJoin(16000)
    join.tail(VOICE * 100)
    monkeypatch.setattr(buffer, "monotonic", lambda: 2)
    assert join.tail(QUIET * 30) == QUIET * 30
    assert join.head(QUIET * 16 + VOICE) == QUIET * 16 + VOICE


def test_only_adaptive_join_reduces_padding(tmp_path, monkeypatch):
    import numpy as np
    from fastapi.testclient import TestClient
    from conftest import ToneBackend
    from voice_service import segmentation
    from voice_service.api import create_app

    class Padded(ToneBackend):
        def generate(self, text, *args):
            pcm = VOICE * 100 + QUIET * 50 if text.endswith("，") else QUIET * 40 + VOICE
            yield np.frombuffer(pcm, "<i2") / 32768

    app = create_app(Padded, tmp_path)
    with TestClient(app, base_url="http://localhost") as client:
        for explicit, language, pause in (
            (False, "auto", 25), (False, "zh-CN", 25), (False, "ja", 30), (True, "zh", 90),
        ):
            with client.websocket_connect("ws://localhost/v1/dialogue") as ws:
                times = iter([1, 1 if explicit else 1.5])
                monkeypatch.setattr(segmentation, "monotonic", lambda: next(times))
                ws.send_json({"type": "start", "strategy": "realtime", "language": language})
                assert ws.receive_json()["type"] == "start"
                for text in ("今天的天气", "真好，"):
                    ws.send_json({"type": "delta", "text": text})
                if explicit:
                    ws.send_json({"type": "flush"})
                ws.send_json({"type": "delta", "text": "我们出发。"})
                ws.send_json({"type": "end"})
                assert ws.receive_json()["index"] == 0
                first = ws.receive_bytes()
                assert ws.receive_json()["index"] == 1
                second = ws.receive_bytes()
                assert ws.receive_json()["type"] == "done"
                assert first + second == VOICE * 100 + QUIET * pause + VOICE


def test_non_aligned_packet_preserves_last_sample():
    join = buffer.ClauseJoin(16000)
    join.tail(VOICE * 100)
    packet = QUIET * 40 + b"\x00\x11"
    assert join.tail(packet) == packet


def test_moderate_playback_reserve_still_allows_shortening(monkeypatch):
    monkeypatch.setattr(buffer, "monotonic", lambda: 1)
    join = buffer.ClauseJoin(16000)
    join.tail(VOICE * 100)
    monkeypatch.setattr(buffer, "monotonic", lambda: 1.7)
    assert join.head(QUIET * 30 + VOICE) == QUIET * 8 + VOICE


def test_replenish_only_missing_reserve_and_restore_internal_pause(monkeypatch):
    now = 1.
    monkeypatch.setattr(buffer, "monotonic", lambda: now)
    join = buffer.ClauseJoin(16000)
    join.tail(VOICE * 100)
    assert join.tail(QUIET * 50) == QUIET * 22
    now = 2.10  # 120 ms of buffered audio remain
    assert join.tail(QUIET * 16) == QUIET * 12
    assert join.tail(VOICE) == QUIET * 32 + VOICE


def test_second_voice_already_buffered_can_trim_even_if_reserve_is_low(monkeypatch):
    now = 1.
    monkeypatch.setattr(buffer, "monotonic", lambda: now)
    join = buffer.ClauseJoin(16000)
    join.tail(VOICE * 100)
    now = 1.88
    assert join.head(QUIET * 25 + VOICE * 20) == QUIET * 8 + VOICE * 20


def test_head_does_not_drop_a_soft_consonant():
    join = buffer.ClauseJoin(16000)
    join.tail(VOICE * 100)
    soft = b"\x0c\0" * 160
    assert join.head(QUIET * 20 + soft * 12 + VOICE) == QUIET * 8 + soft * 12 + VOICE


def test_second_clause_skips_isolated_decoder_click_but_keeps_quiet_attack():
    join = buffer.ClauseJoin(16000)
    join.tail(VOICE * 100)
    spike = bytes(940) + b"\x28\x01" * 10 + bytes(4160)
    assert join.head(spike) == b""
    assert join.head(QUIET * 9 + VOICE) == QUIET * 8 + VOICE


def test_isolated_click_and_voice_can_share_a_single_packet():
    join = buffer.ClauseJoin(16000)
    join.tail(VOICE * 100)
    spike = bytes(940) + b"\x28\x01" * 10 + bytes(320 * 9)
    assert join.head(spike + VOICE * 4) == bytes(320 * 8) + VOICE * 4


def test_compact_join_preserves_voice_and_restores_interior_pause():
    join = buffer.ClauseJoin(16000, compact=True)
    assert join.tail(VOICE * 100 + QUIET * 50) == VOICE * 100 + QUIET * 14
    assert join.head(QUIET * 30) == b""
    assert join.head(VOICE * 50 + QUIET * 30) == QUIET * 11 + VOICE * 50 + QUIET * 22
    assert join.head(QUIET * 30) == b""
    assert join.head(VOICE + QUIET * 45) == QUIET * 38 + VOICE + QUIET * 22


def test_compact_join_protects_weak_ending_and_does_not_pad_short_gaps():
    join = buffer.ClauseJoin(16000, compact=True)
    assert join.tail(VOICE * 100 + QUIET * 3) == VOICE * 100 + QUIET * 3
    soft = b"\x0c\0" * 160
    phrase = QUIET * 3 + VOICE * 40 + soft * 32
    assert join.head(phrase + QUIET * 40) == phrase + QUIET * 22


def test_compact_join_keeps_padding_when_playback_catches_up(monkeypatch):
    now = 0.
    monkeypatch.setattr(buffer, "monotonic", lambda: now)
    join = buffer.ClauseJoin(16000, compact=True)
    join.tail(VOICE * 100)
    now = 1.1
    assert join.tail(QUIET * 40) == QUIET * 40
    assert join.head(QUIET * 40 + VOICE + QUIET * 40) == QUIET * 40 + VOICE + QUIET * 40


def test_compact_counts_smaller_first_tail_and_sent_silence_once(monkeypatch):
    now = 0.
    monkeypatch.setattr(buffer, "monotonic", lambda: now)
    join = buffer.ClauseJoin(16000, compact=True)
    join.tail(VOICE * 100 + QUIET * 9)
    assert join.head(QUIET * 30 + VOICE) == QUIET * 16 + VOICE

    join = buffer.ClauseJoin(16000, compact=True)
    join.tail(VOICE * 100 + QUIET * 45)
    now = 0.97
    released = join.head(QUIET * 30)
    assert released
    assert released + join.head(VOICE * 40) == QUIET * 11 + VOICE * 40


def test_compact_silence_reserve_follows_packet_time_plus_60ms(monkeypatch):
    now = 0.
    monkeypatch.setattr(buffer, "monotonic", lambda: now)
    join = buffer.ClauseJoin(16000, compact=True)
    join.tail(VOICE * 16)
    now = .13
    assert join.tail(QUIET * 32) == QUIET * 16
    now = .31
    assert join.tail(QUIET * 32) == QUIET * 23
