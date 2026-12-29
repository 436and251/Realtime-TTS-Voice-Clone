"""Turn scheduling must not change PCM, hold accelerators or replay a cancelled reply."""

import asyncio
import json

import pytest

import desktop
from test_desktop import Socket, devices, tokens
from test_dialogue import URL
from voice_client import VoiceClient


@pytest.mark.parametrize("device,strategy,hold", [
    ("cpu", "auto", True), ("cuda:0", "auto", False), ("mps", "auto", False),
    ("cpu", "realtime", False), ("cpu", "buffered", False), ("cpu", "complete", False),
])
def test_only_cpu_auto_advertises_turn_buffering(service, device, strategy, hold):
    client, backend = service
    backend.device = device
    with client.websocket_connect(URL) as ws:
        ws.send_json({"type": "start", "strategy": strategy})
        header = ws.receive_json()
        assert header.get("playback") == ("turn" if hold else None)
        # Even when holding playback, the server keeps delivering before end.
        ws.send_json({"type": "delta", "text": "第一句。"})
        assert ws.receive_json() == {"type": "segment", "index": 0}
        audio = ws.receive_bytes()
        if len(audio) < 8:
            audio += ws.receive_bytes()
        assert audio == bytes.fromhex("0000 0040 0080 0000")
        ws.send_json({"type": "end"})
        assert ws.receive_json() == {"type": "done"}


def socket(turn=True):
    ws = Socket()
    header = {"type": "start", "sample_rate": 16000}
    if turn:
        header["playback"] = "turn"
    ws.events.put_nowait(json.dumps(header))
    ws.events.put_nowait('{"type":"segment","index":0}')
    return ws


async def until(predicate):
    while not predicate():
        await asyncio.sleep(0)


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 3))


def test_slow_multiple_segments_wait_for_done_then_play_exact_pcm(devices, monkeypatch):
    ws = socket()
    monkeypatch.setattr(desktop, "connect", lambda url: ws)
    first = b"\x00\x80" * 16000
    second = b"\xff\x7f" * 32000

    async def exercise():
        states = []
        async with VoiceClient(on_state=lambda s, state: states.append(state)) as client:
            session = await client.start(metrics=True)
            await session.write("one")
            await session.flush()
            ws.events.put_nowait(first)
            await until(lambda: devices and ws.events.empty())
            assert not devices[0].started
            assert session.state == "buffering"
            await session.write("two")
            ws.events.put_nowait('{"type":"segment","index":1}')
            ws.events.put_nowait(second[:2])
            ws.events.put_nowait(second[2:])
            await until(lambda: ws.events.empty())
            assert not devices[0].started
            drained = asyncio.create_task(session.finish())
            await until(lambda: ws.sent[-1]["type"] == "end")
            ws.events.put_nowait('{"type":"done"}')
            await until(lambda: devices[0].started)
            assert session.state == "playing" and not drained.done()
            # Consume more than the normal two-second queue without yielding.
            assert devices[0].read(32002) + devices[0].read(63998) == first + second
            report = await drained
            assert report["playback"] == "turn"
            assert report["turn_wait_ms"] >= 0
            assert report["played_ms"] == report["peak_buffer_ms"] == 3000
            assert report["underruns"] == 0
            assert states.count("playing") == 1

    run(exercise())


@pytest.mark.parametrize("outcome", ["cancel", "error", "replace"])
def test_buffered_old_audio_cannot_escape(devices, monkeypatch, outcome):
    old, new = socket(), socket(False)
    sockets = iter([old, new])
    monkeypatch.setattr(desktop, "connect", lambda url: next(sockets))

    async def exercise():
        async with desktop.Speaker() as speaker:
            pending = speaker.play(tokens())
            old.events.put_nowait(b"old!")
            await until(lambda: devices and old.events.empty())
            assert not devices[0].started
            if outcome == "error":
                old.events.put_nowait('{"type":"error","message":"busy"}')
                with pytest.raises(RuntimeError, match="busy"):
                    await pending
            if outcome == "cancel":
                speaker.interrupt()
                await asyncio.gather(pending, return_exceptions=True)
            fresh = speaker.play(tokens())
            await asyncio.gather(pending, return_exceptions=True)
            new.events.put_nowait(b"next")
            await until(lambda: devices[-1].started)
            assert devices[-1].read(4) == b"next"
            new.events.put_nowait('{"type":"done"}')
            await until(lambda: new.events.empty())
            devices[-1].read(4)
            await fresh

    run(exercise())


def test_interruption_during_playout_discards_the_rest_of_the_turn(devices, monkeypatch):
    ws = socket()
    ws.events.put_nowait(bytes(64000))
    ws.events.put_nowait('{"type":"done"}')
    monkeypatch.setattr(desktop, "connect", lambda url: ws)

    async def exercise():
        reports = []
        async with VoiceClient() as client:
            session = await client.start(on_metrics=reports.append)
            await until(lambda: session.state == "playing")
            devices[0].read(32000)
            await client.interrupt()
            assert session.state == "interrupted"
            assert devices[0].aborted and devices[0].closed
            assert reports[0]["buffer_ms"] == 1000

    run(exercise())


def test_packet_limit_and_completed_turn_reset(devices, monkeypatch):
    from voice_service import playback

    monkeypatch.setattr(playback, "MAX_TURN_PACKETS", 1)
    monkeypatch.setattr(playback, "MAX_TURN_BYTES", 4)
    first, second, third = socket(), socket(), socket()
    sockets = iter([first, second, third])
    monkeypatch.setattr(desktop, "connect", lambda url: next(sockets))

    async def exercise():
        async with desktop.Speaker() as speaker:
            for ws, pcm in [(first, b"1234"), (second, b"abcd")]:
                ws.events.put_nowait(pcm)
                ws.events.put_nowait('{"type":"done"}')
                task = speaker.play(tokens())
                await until(lambda: devices and devices[0].started)
                assert devices[0].read(4) == pcm
                await task
            assert len(devices) == 1
            third.events.put_nowait(b"12")
            third.events.put_nowait(b"34")
            with pytest.raises(ValueError):
                await speaker.play(tokens())
            assert not devices[0].started

    run(exercise())


def test_stalled_turn_still_times_out(devices, monkeypatch):
    ws = socket()
    ws.events.put_nowait(bytes(64000))
    ws.events.put_nowait('{"type":"done"}')
    monkeypatch.setattr(desktop, "connect", lambda url: ws)

    async def exercise():
        async def deadline(coro, timeout):
            coro.close()
            raise TimeoutError

        monkeypatch.setattr(asyncio, "wait_for", deadline)
        with pytest.raises(TimeoutError):
            await desktop.Speaker().play(tokens())
        assert devices[0].aborted and devices[0].closed

    run(exercise())


def test_empty_turn_finishes_without_opening_stream(devices, monkeypatch):
    ws = socket()
    ws.events.put_nowait('{"type":"done"}')
    monkeypatch.setattr(desktop, "connect", lambda url: ws)

    async def exercise():
        report = await desktop.Speaker().play(tokens(), metrics=True)
        assert not devices[0].started
        assert report["playback"] == "turn" and report["turn_wait_ms"] is None

    run(exercise())


def test_long_reply_keeps_draining_while_device_makes_progress(devices, monkeypatch):
    ws = socket()
    ws.events.put_nowait(bytes(64000))
    ws.events.put_nowait(bytes(64000))
    ws.events.put_nowait(bytes(64000))
    ws.events.put_nowait('{"type":"done"}')
    monkeypatch.setattr(desktop, "connect", lambda url: ws)
    wait_for = asyncio.wait_for

    async def exercise():
        polls = []

        async def simulate_deadline(coro, timeout):
            polls.append(timeout)
            devices[0].read(64000)
            if len(polls) < 3:
                coro.close()
                raise TimeoutError
            await wait_for(coro, 1)

        monkeypatch.setattr(asyncio, "wait_for", simulate_deadline)
        await desktop.Speaker().play(tokens())
        assert len(polls) == 3

    run(exercise())


def test_malformed_and_excess_pcm_fail_before_playback(devices, monkeypatch):
    from voice_service import playback

    monkeypatch.setattr(playback, "MAX_TURN_BYTES", 8)
    async def exercise():
        for pcm in (b"x", bytes(10)):
            ws = socket()
            ws.events.put_nowait(pcm)
            monkeypatch.setattr(desktop, "connect", lambda url: ws)
            with pytest.raises(ValueError):
                await desktop.Speaker().play(tokens())
            assert devices[-1].closed and not devices[-1].started

    run(exercise())
