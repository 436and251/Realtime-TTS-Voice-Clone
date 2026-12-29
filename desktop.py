"""Desktop assistant client. Each new reply replaces any previous playback."""

import argparse
import asyncio
import codecs
import importlib
import json
import math
import sys
from time import perf_counter

from websockets.asyncio.client import connect

from voice_service.exchange import Exchange, cancel_once
from voice_service.playback import Player
from voice_service.playback_metrics import PlaybackMetrics
from voice_service.session import FLUSH
from voice_service.lifecycle import add_service_options, service_context


async def send_text(ws, deltas, trace, *, close_on_cancel=True):
    source = aiter(deltas)
    try:
        await _send_deltas(ws, source, trace)
    except asyncio.CancelledError:
        # The legacy client owns a suspended iterator. VoiceClient closes its
        # own source even when cancelled before the websocket was established.
        if close_on_cancel and hasattr(source, "aclose"):
            await source.aclose()
        raise


async def _send_deltas(ws, deltas, trace):
    task = asyncio.current_task()
    async for text in deltas:
        if task.cancelling():
            raise asyncio.CancelledError
        if text is FLUSH:
            await ws.send('{"type":"flush"}')
            await asyncio.sleep(0)
            continue
        if trace and trace.text is None and text.strip():
            trace.text = perf_counter()
        await ws.send(json.dumps({"type": "delta", "text": text}, ensure_ascii=False))
        await asyncio.sleep(0)  # Cached model responses may yield without suspending.
    if task.cancelling():
        raise asyncio.CancelledError
    await ws.send('{"type":"end"}')


async def play_audio(ws, sender, speaker, owner, trace, listener=None, exchange=None):
    player = None
    first_audio = listener
    hold_turn = False
    try:
        while True:
            frame = await ws.recv()
            if isinstance(frame, bytes):
                if trace:
                    trace.receive(frame)
                if first_audio:
                    first_audio._buffering()
                if hold_turn:
                    player.buffer_turn(frame)
                    first_audio = None
                    continue
                await player.write(frame)
                if first_audio and player.started:
                    first_audio._playing()
                    first_audio = None
                continue
            event = json.loads(frame)
            if exchange and event["type"] in ("error", "cancelled", "done"):
                exchange.terminal = True
            if trace:
                if event["type"] == "segment":
                    trace.new_segment = True
                    trace.rejected |= event.get("gate") == "rejected"
                elif event["type"] in ("done", "cancelled"):
                    trace.server = event.get("metrics")
            match event["type"]:
                case "start":
                    hold_turn = event.get("playback") == "turn"
                    if trace:
                        if hold_turn:
                            trace.playback_policy = "turn"
                        trace.rate = event["sample_rate"]
                        trace.trace_id = event.get("trace_id")
                    player = speaker.take_player(event["sample_rate"])
                    player.metrics = trace
                case "segment":
                    rejected = event.get("gate") == "rejected"
                    if listener:
                        listener._segment(rejected)
                    if rejected:
                        if exchange:
                            exchange.rejected = True
                        cancel_once(sender)
                case "error":
                    raise RuntimeError(event["message"])
                case "cancelled":
                    if listener:
                        listener._stop_input("server_cancelled")
                        raise asyncio.CancelledError
                    return
                case "done":
                    if hold_turn:
                        player.start_turn()
                        if player.started and listener:
                            listener._playing()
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
        if trace:
            trace.stopped = perf_counter()


class Speaker:
    def __init__(self, port=9880):
        self.url = f"ws://127.0.0.1:{port}/v1/dialogue"
        self.current = None
        self._exchange = None
        self.trace = None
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
        self.current = self.trace = self._exchange = None

    def take_player(self, rate):
        player, self.idle_player = self.idle_player, None
        if player is not None:
            if player.rate == rate:
                return player
            player.close()
        return Player(rate)

    def interrupt(self):
        self._stop("interrupted")

    def _stop(self, reason):
        if self.current and not self.current.done() and not self.current.cancelling():
            if self.trace and self.trace.interrupted is None and self.trace.stopped is None:
                self.trace.interrupted = perf_counter()
            self._exchange.stop(reason)
            self.current.cancel()

    def play(self, deltas, *, metrics=False, on_metrics=None, ttft_ms=None, _listener=None, **options):
        """Schedule an async iterable of text deltas on the current event loop."""
        if ttft_ms is not None and (not math.isfinite(ttft_ms) or ttft_ms < 0):
            raise ValueError("ttft_ms must be finite and non-negative")
        self._stop("replaced")
        trace = None
        if metrics or on_metrics is not None:
            options["metrics"] = True
            trace = PlaybackMetrics(options, ttft_ms)
        self.trace = trace
        self._exchange = Exchange(_listener)
        self.current = asyncio.create_task(self._run(deltas, options, trace, self._exchange))
        if on_metrics is not None:
            def publish(task):
                if task.cancelled():
                    on_metrics(trace.report("interrupted"))
                elif task.exception():
                    on_metrics(trace.report("failed"))
                else:
                    on_metrics(task.result())

            self.current.add_done_callback(publish)
        return self.current

    async def _run(self, deltas, options, trace, exchange):
        if trace and "numpy" not in sys.modules:
            # Load optional analysis code before the first PCM, off the event loop.
            await asyncio.to_thread(importlib.import_module, "numpy")
        async with connect(self.url) as ws:
            await ws.send(json.dumps({**options, "type": "start"}))
            owner = asyncio.current_task()

            def receive(sender):
                return play_audio(ws, sender, self, owner, trace, exchange.listener, exchange)

            sending = send_text(ws, deltas, trace, close_on_cancel=exchange.listener is None)
            await exchange.run(ws, sending, receive)
        if trace:
            return trace.report("done")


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
    parser.add_argument("--metrics", action="store_true", help="向标准错误输出每轮性能 JSON")
    parser.add_argument("--voice")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument("--stdin", action="store_true", help="从 UTF-8 管道接收一轮增量文本")
    parser.add_argument("--strategy", default="auto",
                        choices=["auto", "buffered", "complete", "realtime"])
    add_service_options(parser)
    args = parser.parse_args()
    async with service_context(args):
        await run_console(args)


async def run_console(args):
    speaker = Speaker(args.port)
    options = dict(voice=args.voice, language=args.language, strategy=args.strategy)
    if args.metrics:
        options["on_metrics"] = lambda data: print(json.dumps(data, ensure_ascii=False), file=sys.stderr)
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
    try:
        asyncio.run(console())
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"语音播放失败，{exc}")
