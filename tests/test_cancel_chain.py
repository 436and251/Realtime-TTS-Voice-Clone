"""Cancellation races across the producer, websocket and playback device."""

import asyncio
import json

import pytest

import desktop
from test_desktop import Socket, devices, tokens
from test_voice_client import run, sockets, until
from voice_client import VoiceClient


START = '{"type":"start","sample_rate":16000}'
CANCEL = {"type": "cancel"}


def test_queued_dialogue_cancel_skips_inference_and_releases_capacity(tmp_path):
    from types import SimpleNamespace
    from starlette.websockets import WebSocketState
    from conftest import ToneBackend
    from voice_service.dialogue import handle_dialogue
    from voice_service.engine import running_engine

    async def exercise():
        async with running_engine(ToneBackend, tmp_path, 1, 1) as engine:
            events = asyncio.Queue()
            replies = asyncio.Queue()
            ws = SimpleNamespace(receive=events.get, send_json=replies.put,
                                 application_state=WebSocketState.CONNECTED)

            def send(**message):
                events.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})

            async with engine.lock:
                task = asyncio.create_task(handle_dialogue(ws, engine))
                send(type="start")
                send(type="delta", text="first。second。")
                send(type="end")
                assert (await replies.get())["type"] == "start"
                await until(lambda: engine.pending == 1)
                send(type="cancel")
                await task
                assert await replies.get() == {"type": "cancelled"}
                assert engine.pending == 0
            assert not engine.backend.utterances
            assert replies.empty()

    run(exercise())


def test_legacy_sender_cancelled_by_upstream_does_not_wait_for_done(sockets):
    async def source():
        yield "one"
        raise asyncio.CancelledError

    async def exercise():
        task = desktop.Speaker().play(source())
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        assert sockets[0].sent[-1] == CANCEL
        assert sockets[0].closed

    run(exercise())


def test_legacy_interrupt_closes_source_suspended_at_yield(sockets, monkeypatch):
    closed = asyncio.Event()

    async def stream():
        try:
            yield "one"
        finally:
            closed.set()

    async def exercise():
        sending = asyncio.Event()
        original = Socket.send

        async def send(ws, data):
            if json.loads(data)["type"] == "delta":
                sending.set()
                await asyncio.Event().wait()
            await original(ws, data)

        monkeypatch.setattr(Socket, "send", send)
        speaker = desktop.Speaker()
        source = stream()
        task = speaker.play(source)
        await sending.wait()
        speaker.interrupt()
        await asyncio.gather(task, return_exceptions=True)
        assert closed.is_set() and sockets[0].sent[-1] == CANCEL

    run(exercise())


def test_source_failure_keeps_original_error_and_notifies_push_hook(sockets, devices):
    async def source():
        yield "one"
        raise ValueError("producer failed")

    async def exercise():
        reasons = []
        async with VoiceClient(on_cancel=lambda s, r: reasons.append(r)) as client:
            with pytest.raises(ValueError, match="producer failed"):
                await client.play(source())
            assert client.state == "failed"
            assert reasons == ["failed"] and sockets[0].sent[-1] == CANCEL

    run(exercise())


def test_stop_beats_ready_pcm_and_never_starts_an_old_device(sockets, devices):
    async def exercise():
        speaker = desktop.Speaker()
        task = speaker.play(tokens())
        await until(lambda: sockets and len(sockets[0].sent) == 4)
        ws = sockets[0]
        ws.events.put_nowait(START)
        await until(lambda: devices)
        # The receiver is already scheduled ahead of the parent task.
        ws.events.put_nowait(b"late")
        speaker.interrupt()
        speaker.interrupt()
        await asyncio.gather(task, return_exceptions=True)
        assert not devices[0].started
        assert ws.sent.count(CANCEL) == 1
        assert devices[0].closed and ws.closed

    run(exercise())


def test_cancel_precedes_upstream_cleanup_and_follows_device_abort(sockets, devices, monkeypatch):
    async def exercise():
        release = asyncio.Event()
        cleaning = asyncio.Event()
        notified = asyncio.Event()

        async def source():
            try:
                yield "one"
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()

        speaker = desktop.Speaker()
        task = speaker.play(source())
        await until(lambda: sockets and len(sockets[0].sent) == 2)
        ws = sockets[0]
        send = ws.send

        async def record(data):
            if json.loads(data) == CANCEL and devices[0].aborted:
                notified.set()
            await send(data)

        monkeypatch.setattr(ws, "send", record)
        ws.events.put_nowait(START)
        ws.events.put_nowait(b"abcd")
        await until(lambda: devices and devices[0].started)
        speaker.interrupt()
        try:
            await asyncio.wait_for(cleaning.wait(), 1)
            await asyncio.wait_for(notified.wait(), 1)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled() and ws.closed

    run(exercise())


@pytest.mark.parametrize("stall", [True, False])
def test_cancel_send_failure_does_not_replace_cancelled_error(sockets, monkeypatch, stall):
    async def exercise():
        speaker = desktop.Speaker()
        task = speaker.play(tokens())
        await until(lambda: sockets and len(sockets[0].sent) == 4)
        ws = sockets[0]
        attempts = []

        async def fail(data):
            attempts.append(json.loads(data))
            if stall:
                await asyncio.Event().wait()
            raise OSError("closed")

        monkeypatch.setattr(ws, "send", fail)
        speaker.interrupt()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        assert attempts == [CANCEL] and ws.closed

    run(exercise())


def test_rapid_replacements_stop_each_producer_once_even_before_connect(sockets, devices):
    async def exercise():
        cancelled = []
        async with VoiceClient(on_cancel=lambda turn, reason: cancelled.append((turn.id, reason))) as client:
            old = await client.start()
            middle = await client.replace()
            active = await client.start()
            await until(lambda: sockets and sockets[0].sent)
            await old.interrupt()
            await middle.interrupt()
            assert cancelled == [(old.id, "replaced"), (middle.id, "replaced")]
            assert old.cancel_reason == middle.cancel_reason == "replaced"
            assert sockets[0].sent == [{"type": "start"}]
            await asyncio.gather(active.interrupt(), client.interrupt())
            assert cancelled[-1] == (active.id, "interrupted")
            assert len(cancelled) == 3
            assert sockets[0].sent.count(CANCEL) == 1

    run(exercise())


@pytest.mark.parametrize("reason", ["closed", "failed", "rejected", "server_cancelled", "completed"])
def test_push_cancel_hook_and_terminal_frames(sockets, devices, reason):
    async def exercise():
        calls = []
        async with VoiceClient() as client:
            turn = await client.start(on_cancel=lambda s, why: calls.append((s.id, why)))
            await until(lambda: sockets and sockets[0].sent)
            ws = sockets[0]
            ws.events.put_nowait(START)
            if reason == "closed":
                await client.close()
                assert ws.sent[-1] == CANCEL
            elif reason == "failed":
                ws.events.put_nowait('{"type":"error","message":"busy"}')
                with pytest.raises(RuntimeError, match="busy"):
                    await turn.wait()
            elif reason == "server_cancelled":
                ws.events.put_nowait('{"type":"cancelled"}')
                with pytest.raises(asyncio.CancelledError):
                    await turn.wait()
            else:
                if reason == "rejected":
                    ws.events.put_nowait('{"type":"segment","gate":"rejected"}')
                    await until(lambda: calls)
                    assert not await turn.write("late")
                ws.events.put_nowait('{"type":"done"}')
                await turn.finish()
                assert turn.state == "completed"
            assert calls == ([] if reason == "completed" else [(turn.id, reason)])
            if reason != "closed":
                assert CANCEL not in ws.sent

    run(exercise())


def test_late_delta_from_cancel_suppressing_iterator_is_discarded(sockets, devices):
    async def source():
        yield "first"
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            yield "stale"

    async def exercise():
        async with VoiceClient() as client:
            playing = asyncio.create_task(client.play(source()))
            await until(lambda: sockets and len(sockets[0].sent) == 2)
            await asyncio.sleep(0)
            await client.interrupt()
            await asyncio.gather(playing, return_exceptions=True)
            assert sockets[0].sent[1:] == [{"type": "delta", "text": "first"}, CANCEL]

    run(exercise())
