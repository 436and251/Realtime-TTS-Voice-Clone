"""Desktop assistant client. Each new reply replaces any previous playback."""

import argparse
import asyncio
import codecs
import importlib
import json
import sys

from websockets.asyncio.client import connect

from voice_service.playback import Player


async def send_text(ws, deltas):
    async for text in deltas:
        await ws.send(json.dumps({"type": "delta", "text": text}, ensure_ascii=False))
        await asyncio.sleep(0)  # Cached model responses may yield without suspending.
    await ws.send('{"type":"end"}')


async def play_audio(ws, sender, speaker, owner):
    player = None
    try:
        while True:
            frame = await ws.recv()
            if isinstance(frame, bytes):
                await player.write(frame)
                continue
            event = json.loads(frame)
            match event["type"]:
                case "start":
                    player = speaker.take_player(event["sample_rate"])
                case "segment" if event.get("gate") == "rejected":
                    sender.cancel()
                case "error":
                    raise RuntimeError(event["message"])
                case "cancelled":
                    return
                case "done":
                    await player.finish()
                    if speaker.keep_open and speaker.idle_player is None:
                        player.reset()
                        speaker.idle_player = player
                        player = None
                    return
    except asyncio.CancelledError:
        if (player is not None and speaker.keep_open and speaker.current is not owner
                and speaker.idle_player is None and player.discard()):
            speaker.idle_player = player
            player = None
        raise
    finally:
        if player is not None:
            player.close()


class Speaker:
    def __init__(self, port=9880):
        self.url = f"ws://127.0.0.1:{port}/v1/dialogue"
        self.current = None
        self.idle_player = None
        self.keep_open = False

    async def __aenter__(self):
        # PortAudio enumerates devices at import. Open the actual stream only
        # once the server has announced its sample rate.
        await asyncio.to_thread(importlib.import_module, "sounddevice")
        self.keep_open = True
        return self

    async def __aexit__(self, *exc):
        self.keep_open = False
        self.interrupt()
        if self.current:
            await asyncio.gather(self.current, return_exceptions=True)
        if self.idle_player:
            self.idle_player.close()
            self.idle_player = None

    def take_player(self, rate):
        player, self.idle_player = self.idle_player, None
        if player is not None:
            if player.rate == rate:
                return player
            player.close()
        return Player(rate)

    def interrupt(self):
        if self.current and not self.current.done():
            self.current.cancel()

    def play(self, deltas, **options):
        """Schedule an async iterable of text deltas on the current event loop."""
        self.interrupt()
        self.current = asyncio.create_task(self._run(deltas, options))
        return self.current

    async def _run(self, deltas, options):
        async with connect(self.url) as ws:
            await ws.send(json.dumps({**options, "type": "start"}))
            sender = asyncio.create_task(send_text(ws, deltas))
            receiver = asyncio.create_task(play_audio(ws, sender, self, asyncio.current_task()))
            try:
                await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
                if sender.done() and not sender.cancelled():
                    await sender
                await receiver
            finally:
                # Stop the device before waiting for the WebSocket close handshake.
                receiver.cancel()
                sender.cancel()
                await asyncio.gather(receiver, sender, return_exceptions=True)


async def line_tokens(line):
    yield line


async def pipe_tokens(pipe):
    decoder = codecs.getincrementaldecoder("utf-8")()
    while chunk := await asyncio.to_thread(pipe.read1, 4096):
        if text := decoder.decode(chunk):
            yield text
    if tail := decoder.decode(b"", final=True):
        yield tail


def report(task):
    if not task.cancelled() and task.exception():
        print(f"播放失败，{task.exception()}")


async def console():
    parser = argparse.ArgumentParser(description="桌面语音助手播放测试")
    parser.add_argument("--voice")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument("--stdin", action="store_true", help="从 UTF-8 管道接收一轮增量文本")
    parser.add_argument("--strategy", default="auto",
                        choices=["auto", "buffered", "complete", "realtime"])
    args = parser.parse_args()
    speaker = Speaker(args.port)
    options = dict(voice=args.voice, language=args.language, strategy=args.strategy)
    if args.stdin:
        await speaker.play(pipe_tokens(sys.stdin.buffer), **options)
        return
    print("输入新回复并回车可替换当前语音，/stop 打断，/quit 退出。")
    async with speaker:
        while True:
            try:
                line = (await asyncio.to_thread(input, "> ")).strip()
            except EOFError:
                break
            if line == "/quit":
                break
            if line == "/stop":
                speaker.interrupt()
            elif line:
                task = speaker.play(line_tokens(line), **options)
                task.add_done_callback(report)


if __name__ == "__main__":
    asyncio.run(console())
