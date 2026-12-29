"""Opt-in hardware check. Run explicitly with pytest, outside the unit suite."""

import asyncio
from io import BytesIO, TextIOWrapper
import os
from queue import Queue
import socket
import sys
from time import monotonic

import psutil

import desktop
from voice_service.lifecycle import LocalService


def test_desktop_on_local_hardware(monkeypatch):
    voice = os.environ["VOICE_SMOKE_TEMPLATE"]
    device = os.environ.get("VOICE_SMOKE_DEVICE", "cpu")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    monkeypatch.setattr(sys, "argv", [
        "desktop.py", "--auto-start", "--port", str(port), "--device", device,
        "--voice", voice, "--warm-voice", voice, "--metrics",
    ])
    keyboard = Queue()
    monkeypatch.setattr("builtins.input", lambda prompt: keyboard.get(timeout=180))
    finished = asyncio.Queue()
    monkeypatch.setattr(desktop, "report", finished.put_nowait)

    # Keep the real device, callback timing, queue consumption and drain.
    # Silence even the final callback, which raises CallbackStop.
    render = desktop.Player._render
    callbacks = 0

    def silent(self, out, frames, timing, status):
        nonlocal callbacks
        try:
            render(self, out, frames, timing, status)
        finally:
            out[:] = bytes(len(out))
            callbacks += 1

    monkeypatch.setattr(desktop.Player, "_render", silent)
    start = LocalService.start
    pids = []

    async def track(self):
        await start(self)
        assert self.owned and self.pid
        pids.append(self.pid)
        return self

    monkeypatch.setattr(LocalService, "start", track)

    async def exercise():
        console = asyncio.create_task(desktop.console())

        async def result():
            item = asyncio.create_task(finished.get())
            try:
                await asyncio.wait([item, console], return_when=asyncio.FIRST_COMPLETED, timeout=180)
                if console.done():
                    await console
                    raise AssertionError("desktop exited early")
                assert item.done(), "turn timed out"
                return item.result()
            finally:
                item.cancel()

        try:
            keyboard.put("你好，今天开始我来负责这个项目的开发与测试。")
            deadline = monotonic() + 300
            while not callbacks and not console.done() and finished.empty():
                assert monotonic() < deadline, "no hardware callback"
                await asyncio.sleep(.01)
            keyboard.put("/stop")
            interrupted = await result()
            if not interrupted.cancelled():
                raise AssertionError(f"expected interrupted playback, got {interrupted.result()}")
            assert callbacks > 0

            keyboard.put("这句话将被替换。")
            keyboard.put("已经换成新的回答。")
            assert (await result()).cancelled()
            for text in (None, "我们再试一次。"):
                if text:
                    keyboard.put(text)
                report = (await result()).result()
                assert report["outcome"] == "done" and report["first_signal_ms"] is not None
                assert report["played_ms"] > 0 and report["buffer_ms"] == 0
                if report["server"]["device"] == "cpu":
                    assert report["playback"] == "turn" and report["underruns"] == 0
        finally:
            keyboard.put("/quit")
            await asyncio.wait_for(console, 40)

    asyncio.run(exercise())
    assert len(pids) == 1 and not psutil.pid_exists(pids[0])

    # Restart on the same port. The pipe entry point bypasses Speaker.__aenter__.
    before = callbacks
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--stdin"])
    with TextIOWrapper(BytesIO("管道输入测试。".encode()), encoding="utf8") as pipe:
        monkeypatch.setattr(sys, "stdin", pipe)
        asyncio.run(asyncio.wait_for(desktop.console(), 300))
    assert callbacks > before
    assert len(pids) == 2 and not psutil.pid_exists(pids[1])
