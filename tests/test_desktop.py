import asyncio
import json
import sys
from io import BytesIO
from types import SimpleNamespace

import pytest

import desktop
from voice_service.playback import Player


class Stop(Exception):
    pass


class Device:
    def __init__(self, **options):
        self.config = options
        self.started = self.aborted = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def abort(self):
        self.aborted = True

    def close(self):
        self.closed = True

    def read(self, size):
        data = bytearray(size)
        try:
            self.config["callback"](data, size // 2, None, None)
        except Stop:
            assert self.config["finished_callback"]() is None
        return data


@pytest.fixture
def devices(monkeypatch):
    devices = []

    def create(**kwargs):
        devices.append(Device(**kwargs))
        return devices[-1]

    driver = SimpleNamespace(RawOutputStream=create, CallbackStop=Stop)
    monkeypatch.setitem(sys.modules, "sounddevice", driver)
    return devices


def test_fifo_partial_read_underrun_and_drain(devices):
    async def exercise():
        player = Player(16000)
        await player.write(b"abcd")
        await player.write(b"efgh")
        device = devices[0]
        assert device.started
        assert device.read(6) == b"abcdef"
        assert device.read(4) == b"gh\0\0"
        await player.write(b"ij")
        drain = asyncio.create_task(player.finish())
        await asyncio.sleep(0)
        assert not drain.done()
        assert device.read(4) == b"ij\0\0"
        await asyncio.wait_for(drain, 1)
        player.close()
        assert device.closed and not device.aborted

    asyncio.run(exercise())


def test_backpressure_and_interrupt(devices):
    async def exercise():
        player = Player(16000)
        writing = asyncio.create_task(player.write(bytes(16000 * 10)))
        await asyncio.sleep(0)
        assert not writing.done()
        writing.cancel()
        await asyncio.gather(writing, return_exceptions=True)
        player.close()
        assert devices[0].aborted and devices[0].closed

    asyncio.run(exercise())


class Socket:
    def __init__(self):
        self.sent = []
        self.events = asyncio.Queue()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def recv(self):
        return await self.events.get()


async def tokens():
    yield "你"
    yield "好。"


def test_new_reply_aborts_old_audio_and_stops_sender(devices, monkeypatch):
    async def exercise():
        first, second = Socket(), Socket()
        connections = iter([first, second])
        monkeypatch.setattr(desktop, "connect", lambda url: next(connections))
        speaker = desktop.Speaker()
        first.events.put_nowait('{"type":"start","sample_rate":16000}')
        first.events.put_nowait(b"abcd")
        task = speaker.play(tokens(), voice="amy")
        while not devices or not first.sent or first.sent[-1]["type"] != "end":
            await asyncio.sleep(0)
        replacement = speaker.play(tokens())
        await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled() and devices[0].aborted and first.closed
        assert first.sent[:4] == [
            {"type": "start", "voice": "amy"},
            {"type": "delta", "text": "你"}, {"type": "delta", "text": "好。"},
            {"type": "end"},
        ]
        speaker.interrupt()
        await asyncio.gather(replacement, return_exceptions=True)
        assert replacement.cancelled()

    asyncio.run(asyncio.wait_for(exercise(), 2))


def test_utf8_pipe_preserves_split_characters():
    class Pipe(BytesIO):
        def read1(self, size):
            return self.read(2)

    async def exercise():
        pipe = Pipe("你好 hello。".encode())
        parts = [part async for part in desktop.pipe_tokens(pipe)]
        assert len(parts) > 1
        assert "".join(parts) == "你好 hello。"

    asyncio.run(exercise())


def test_server_error_interrupts_blocked_input(monkeypatch):
    async def exercise():
        ws = Socket()
        monkeypatch.setattr(desktop, "connect", lambda url: ws)

        async def broken():
            yield "hi"
            ws.events.put_nowait('{"type":"error","message":"busy"}')
            await asyncio.Event().wait()

        with pytest.raises(RuntimeError, match="busy"):
            await desktop.Speaker().play(broken())
        assert ws.closed

    asyncio.run(asyncio.wait_for(exercise(), 2))


def test_rejection_stops_tokens_before_notice_drains(devices, monkeypatch):
    async def exercise():
        ws = Socket()
        monkeypatch.setattr(desktop, "connect", lambda url: ws)
        stopped = asyncio.Event()

        async def stream():
            try:
                yield "print(123)\n"
                ws.events.put_nowait('{"type":"start","sample_rate":16000}')
                ws.events.put_nowait('{"type":"segment","index":0,"gate":"rejected"}')
                ws.events.put_nowait(b"abcd")
                ws.events.put_nowait('{"type":"done"}')
                await asyncio.Event().wait()
            finally:
                stopped.set()

        task = desktop.Speaker().play(stream())
        await asyncio.wait_for(stopped.wait(), 1)
        assert devices[0].read(4) == b"abcd"
        await task
        assert devices[0].closed and not devices[0].aborted

    asyncio.run(asyncio.wait_for(exercise(), 2))


def test_reuse_drained_device_and_reopen_on_rate_change(devices, monkeypatch):
    async def exercise():
        connections = [Socket() for _ in range(3)]
        monkeypatch.setattr(desktop, "connect", lambda url: connections.pop(0))
        async with desktop.Speaker() as speaker:
            for rate, data in [(16000, b"first!"), (16000, b"next"), (48000, b"new!")]:
                ws = connections[0]
                ws.events.put_nowait(json.dumps({"type": "start", "sample_rate": rate}))
                ws.events.put_nowait(data)
                ws.events.put_nowait('{"type":"done"}')
                task = speaker.play(tokens())
                while not devices or not devices[-1].started:
                    await asyncio.sleep(0)
                assert devices[-1].read(len(data)) == data
                await task
                assert not devices[-1].closed
            assert len(devices) == 2 and devices[0].closed
        assert devices[1].closed

    asyncio.run(asyncio.wait_for(exercise(), 2))


def test_interrupted_device_is_not_recycled(devices, monkeypatch):
    async def exercise():
        ws = Socket()
        monkeypatch.setattr(desktop, "connect", lambda url: ws)
        async with desktop.Speaker() as speaker:
            ws.events.put_nowait('{"type":"start","sample_rate":16000}')
            ws.events.put_nowait(b"old!")
            task = speaker.play(tokens())
            while not devices or not devices[0].started:
                await asyncio.sleep(0)
            speaker.interrupt()
            await asyncio.gather(task, return_exceptions=True)
            assert devices[0].aborted and devices[0].closed
    asyncio.run(asyncio.wait_for(exercise(), 2))


def test_unexpected_device_stop_fails_before_queue_fills(devices):
    async def exercise():
        player = Player(16000)
        await player.write(b"abcd")
        devices[0].config["finished_callback"]()
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="意外停止"):
            await player.write(b"efgh")
        with pytest.raises(RuntimeError, match="意外停止"):
            await player.finish()
        player.close()
    asyncio.run(exercise())


def test_missing_drain_callback_times_out_and_aborts(devices, monkeypatch):
    async def exercise():
        player = Player(16000)
        await player.write(b"abcd")
        wait_for = asyncio.wait_for

        async def short_wait(coro, timeout):
            assert 2 < timeout <= 5
            return await wait_for(coro, timeout=0)

        monkeypatch.setattr(asyncio, "wait_for", short_wait)
        with pytest.raises(TimeoutError):
            await player.finish()
        player.close()
        assert devices[0].aborted and devices[0].closed
    asyncio.run(exercise())
