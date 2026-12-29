"""Exercise the real in-process tempo filter on CPU."""
import numpy as np

from voice_service.tempo import Tempo


RATE = 48000


def tone(ms, hz=300):
    t = np.arange(ms * 48) / RATE
    return np.rint(6000 * np.sin(2 * np.pi * hz * t)).astype("<i2").tobytes()


def test_tempo_keeps_pitch_drains_and_streams_before_end():
    change = Tempo(RATE, .92)
    chunks = [change.push(tone(200)) for _ in range(5)]
    assert len(chunks[0]) >= 140 * 96
    end = change.finish()
    assert end and not change.finish()
    samples = np.frombuffer(b"".join(chunks) + end, "<i2")
    assert abs(len(samples) - RATE / .92) < RATE * .02
    spectrum = np.abs(np.fft.rfft(samples))
    assert abs(spectrum.argmax() * RATE / len(samples) - 300) < 2


def test_tempo_preserves_silence_and_very_short_speech():
    change = Tempo(RATE, .92)
    quiet = bytes(320 * 96)
    assert change.push(quiet) == quiet
    assert change.push(tone(10)) + change.finish() == tone(10)
    assert change.finish() == b""


def test_restarting_after_silence_does_not_drop_last_sound():
    change = Tempo(RATE, .92)
    pieces = [change.push(tone(400)), change.push(bytes(300 * 96)),
              change.push(tone(240, 420)), change.finish()]
    audio = np.frombuffer(b"".join(pieces), "<i2")
    assert np.max(audio[-480:]) > 3000
    assert np.max(np.abs(audio[48*470:48*700])) < 10
    assert 965 < len(audio) / 48 < 1010


def test_delivery_reads_tempo_after_inference_starts_and_flushes_before_done():
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from voice_service.delivery import deliver

    link = SimpleNamespace(tempo=1.0)
    output = []

    @asynccontextmanager
    async def job(*args, **kwargs):
        yield None

    async def packets(*args):
        link.tempo = .92
        for _ in range(5):
            yield tone(200)

    async def record(frame):
        output.append(frame)

    engine = SimpleNamespace(rate=RATE, job=job, packets=packets)
    ws = SimpleNamespace(send_json=record, send_bytes=record)
    req = SimpleNamespace(strategy="realtime", initial_ms=1)
    asyncio.run(deliver(ws, engine, req, {"index": 0}, link=link))
    assert output[0] == {"index": 0}
    assert len(output[1]) >= 180 * 96
    assert 1070 < sum(map(len, output[1:])) / 96 < 1100


def test_cancellation_discards_delayed_audio_without_sending_tail():
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    import pytest

    from voice_service.delivery import deliver

    async def exercise():
        active = asyncio.Event()
        released = asyncio.Event()
        output = []

        @asynccontextmanager
        async def job(*args, **kwargs):
            try:
                yield None
            finally:
                released.set()

        async def packets(*args):
            yield tone(200)
            await asyncio.Event().wait()

        async def send(pcm):
            output.append(pcm)
            active.set()

        engine = SimpleNamespace(rate=RATE, job=job, packets=packets)
        req = SimpleNamespace(strategy="realtime", initial_ms=1)
        ws = SimpleNamespace(send_bytes=send)
        task = asyncio.create_task(deliver(ws, engine, req, None, link=SimpleNamespace(tempo=.92)))
        await asyncio.wait_for(active.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert released.is_set() and len(output) == 1
        assert len(output[0]) < len(tone(200))

    asyncio.run(exercise())


def test_startup_holds_short_filtered_output_and_flushes_short_reply():
    change = Tempo(RATE, .92, startup_ms=180)
    assert not change.push(tone(160))
    first = change.push(tone(160))
    assert len(first) >= 180 * 96
    assert len(first + change.finish()) > len(tone(320))
    change = Tempo(RATE, .92, startup_ms=180)
    assert not change.push(tone(160))
    assert len(change.finish()) >= len(tone(160))
    assert not change.finish()


def test_startup_removes_only_digital_padding_after_quiet_decoder_tail(monkeypatch):
    change = Tempo(RATE, .92, startup_ms=180)
    tail = b"\x32\0" * (48 * 70)
    weak = b"\x0a\0" * (48 * 40)
    data = tail + bytes(190 * 96) + weak
    monkeypatch.setattr(change, "_process", lambda pcm: pcm)
    assert change.push(data) == tail + bytes(100 * 96) + weak
    assert change.push(data) == data


def test_startup_preserves_real_pause_and_short_reserve(monkeypatch):
    for pcm in (tone(70) + bytes(230 * 96), bytes(200 * 96), b"\x01\0" * (48 * 300)):
        change = Tempo(RATE, .92, startup_ms=180)
        monkeypatch.setattr(change, "_process", lambda data: data)
        assert change.push(pcm) == pcm
