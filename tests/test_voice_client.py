"""Exercise the SDK through real sender, receiver and player with fake I/O."""

import asyncio

import pytest

import desktop
from test_desktop import Socket, devices, tokens


@pytest.fixture
def sockets(monkeypatch):
    opened = []

    def connect(url):
        ws = Socket()
        ws.url = url
        opened.append(ws)
        return ws

    monkeypatch.setattr(desktop, "connect", connect)
    return opened


async def until(ready):
    while not ready():
        await asyncio.sleep(0)


def run(exercise):
    asyncio.run(asyncio.wait_for(exercise, 3))


def test_push_flush_drain_state_order_and_metrics(sockets, devices):
    from voice_client import VoiceClient, VoiceState

    async def exercise():
        history = []
        async with VoiceClient(port=9901, voice="amy", on_state=lambda s, v: history.append((s.id, v))) as client:
            assert client.state is VoiceState.IDLE
            turn = await client.start(language="zh", metrics=True)
            assert turn.state == "receiving"
            await turn.write("hello")
            await turn.write(" ")
            await turn.flush()
            await until(lambda: sockets and len(sockets[0].sent) == 4)
            ws = sockets[0]
            assert ws.url == "ws://127.0.0.1:9901/v1/dialogue"
            assert ws.sent == [
                {"type": "start", "voice": "amy", "language": "zh", "metrics": True},
                {"type": "delta", "text": "hello"}, {"type": "delta", "text": " "},
                {"type": "flush"},
            ]
            ws.events.put_nowait('{"type":"start","sample_rate":16000}')
            ws.events.put_nowait('{"type":"segment","index":0}')
            await until(lambda: client.state == "generating")
            ws.events.put_nowait(b"abcd")
            await until(lambda: client.state == "playing")
            await turn.write("again")
            first = asyncio.create_task(turn.finish())
            second = asyncio.create_task(turn.finish())
            await until(lambda: len(ws.sent) == 6)
            assert ws.sent[-2:] == [{"type": "delta", "text": "again"}, {"type": "end"}]
            ws.events.put_nowait('{"type":"segment","index":1}')
            ws.events.put_nowait('{"type":"done","metrics":{"device":"cpu"}}')
            await until(lambda: ws.events.empty())
            assert not first.done()
            assert devices[0].read(4) == b"abcd"
            report = await first
            assert report == await second == await turn.wait()
            assert report["server"]["device"] == "cpu"
            assert history == [(turn.id, v) for v in
                               ["receiving", "generating", "buffering", "playing", "completed"]]
            with pytest.raises(RuntimeError):
                await turn.write("late")
        assert devices[0].closed and client.state is VoiceState.IDLE
        await client.close()
        with pytest.raises(RuntimeError):
            await client.start()

    run(exercise())


def test_replacement_and_stale_interrupt_never_cancel_new_reply(sockets, devices):
    from voice_client import VoiceClient

    async def exercise():
        async with VoiceClient(voice="amy") as client:
            old = await client.start()
            await until(lambda: sockets)
            ws = sockets[0]
            ws.events.put_nowait('{"type":"start","sample_rate":16000}')
            ws.events.put_nowait(b"old!")
            await until(lambda: devices and devices[0].started)
            new = await client.replace(voice="bob")
            await old.interrupt()
            assert old.state == "interrupted" and new.id != old.id
            assert devices[0].aborted and ws.closed
            assert client.current is new and client.state == "receiving"
            with pytest.raises(asyncio.CancelledError):
                await old.wait()
            await until(lambda: len(sockets) == 2 and sockets[1].sent)
            assert sockets[1].sent[0] == {"type": "start", "voice": "bob"}
            await client.interrupt()
            await client.interrupt()
            assert new.state == "interrupted"

    run(exercise())


def test_full_input_queue_releases_writer_on_close(sockets, devices, monkeypatch):
    from voice_client import VoiceClient

    async def exercise():
        client = VoiceClient(queue_size=1)
        turn = await client.start()
        await turn.write("first")

        async def stalled(self, data):
            await asyncio.Event().wait()

        monkeypatch.setattr(Socket, "send", stalled)
        pending = asyncio.create_task(turn.write("second"))
        await asyncio.sleep(0)
        assert not pending.done()
        await client.close()
        with pytest.raises(RuntimeError):
            await pending
        assert turn.state == "interrupted"

    run(exercise())


def test_gate_closes_input_and_still_plays_notice(sockets, devices):
    from voice_client import VoiceClient

    async def exercise():
        async with VoiceClient() as client:
            turn = await client.start()
            await turn.write("print(123)\n")
            await until(lambda: sockets and len(sockets[0].sent) == 2)
            ws = sockets[0]
            ws.events.put_nowait('{"type":"start","sample_rate":16000}')
            ws.events.put_nowait('{"type":"segment","index":0,"gate":"rejected"}')
            ws.events.put_nowait(b"abcd")
            ws.events.put_nowait('{"type":"done"}')
            await until(lambda: turn.rejected and devices[0].started and ws.events.empty())
            assert not await turn.write("must never speak")
            assert devices[0].read(4) == b"abcd"
            await turn.finish()
            assert turn.state == "completed" and len(ws.sent) == 2

    run(exercise())


def test_failure_does_not_poison_next_turn(sockets, devices):
    from voice_client import VoiceClient

    async def exercise():
        async with VoiceClient() as client:
            turn = await client.start()
            await until(lambda: sockets)
            sockets[0].events.put_nowait('{"type":"error","message":"busy"}')
            with pytest.raises(RuntimeError, match="busy"):
                await turn.finish()
            assert turn.state == "failed" and str(turn.error) == "busy"
            playing = asyncio.create_task(client.play(tokens(), steps=6))
            await until(lambda: len(sockets) == 2 and len(sockets[1].sent) == 4)
            ws = sockets[1]
            assert ws.sent[1:3] == [{"type": "delta", "text": "你"}, {"type": "delta", "text": "好。"}]
            ws.events.put_nowait('{"type":"start","sample_rate":16000}')
            ws.events.put_nowait('{"type":"done"}')
            assert await playing is None
            assert client.state == "completed"

    run(exercise())


@pytest.mark.parametrize("value", [False, 0, -1, 1.5])
def test_unbounded_or_non_integer_queue_is_refused(value):
    from voice_client import VoiceClient

    with pytest.raises(ValueError):
        VoiceClient(queue_size=value)


def test_invalid_input_and_cancelled_wait_do_not_close_turn(sockets, devices):
    from voice_client import VoiceClient

    async def exercise():
        async with VoiceClient() as client:
            turn = await client.start()
            with pytest.raises(TypeError):
                await turn.write(b"invalid")
            with pytest.raises(ValueError):
                await turn.write("a" * 16385)
            with pytest.raises(TypeError):
                await client.play("not an async iterator")
            waiter = asyncio.create_task(turn.wait())
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert await turn.write("still open")
            await until(lambda: len(sockets[0].sent) == 2)
            await turn.close()
            assert turn.state == "interrupted"

    run(exercise())


def test_cancelled_upstream_does_not_wait_forever_for_server_end(sockets, devices):
    from voice_client import VoiceClient

    async def exercise():
        async def cancelled():
            yield "hello"
            raise asyncio.CancelledError

        async with VoiceClient() as client:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(client.play(cancelled()), 1)
            assert client.state == "interrupted" and sockets[0].closed

    run(exercise())


def test_gate_cancels_iterator_suspended_during_send(sockets, devices, monkeypatch):
    from voice_client import VoiceClient

    async def exercise():
        stopped = asyncio.Event()

        async def stream():
            try:
                yield "hello"
                yield "next"
            finally:
                stopped.set()

        async def send(ws, data):
            if "delta" in data:
                ws.events.put_nowait('{"type":"start","sample_rate":16000}')
                ws.events.put_nowait('{"type":"segment","gate":"rejected"}')
                ws.events.put_nowait('{"type":"done"}')
                await asyncio.Event().wait()

        monkeypatch.setattr(Socket, "send", send)
        source = stream()
        async with VoiceClient() as client:
            await client.play(source)
            assert stopped.is_set() and client.current.rejected

    run(exercise())


def test_client_interrupt_cancels_blocked_upstream(sockets, devices):
    from voice_client import VoiceClient

    async def exercise():
        stopped = asyncio.Event()

        async def stream():
            try:
                yield "hello"
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async with VoiceClient() as client:
            playing = asyncio.create_task(client.play(stream()))
            await until(lambda: sockets and len(sockets[0].sent) == 2)
            await client.interrupt()
            with pytest.raises(asyncio.CancelledError):
                await playing
            assert stopped.is_set() and client.state == "interrupted"

    run(exercise())
