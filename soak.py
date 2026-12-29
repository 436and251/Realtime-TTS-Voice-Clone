"""Run an isolated local dialogue endurance check, emitting JSON lines to stdout."""

import argparse
import asyncio
from contextlib import contextmanager
import gc
import logging
import json
from pathlib import Path
import socket
from time import monotonic
from unittest.mock import patch

import psutil
import uvicorn

from soak_audio import SyntheticBackend, VirtualAudio
from voice_client import VoiceClient
from voice_service.api import create_app
from voice_service.backend import VoxBackend


@contextmanager
def monitor_errors():
    class Errors(logging.Handler):
        count = 0

        def emit(self, record):
            self.count += 1

    handler = Errors(logging.ERROR)
    logs = [logging.getLogger(name) for name in ("voice_service", "uvicorn.error")]
    for log in logs:
        log.addHandler(handler)
    try:
        yield
    finally:
        for log in logs:
            log.removeHandler(handler)
    if handler.count:
        raise RuntimeError(f"Detected {handler.count} server errors during soak")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="synthetic", help="synthetic, cpu, cuda, cuda:N or mps")
    parser.add_argument("--voice")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--cycles", type=int)
    duration.add_argument("--seconds", type=int)
    parser.add_argument("--sample-every", type=int, default=25)
    parser.add_argument("--max-rss-growth-mib", type=int, default=256)
    parser.add_argument("--max-handle-growth", type=int, default=32)
    parser.add_argument("--require-identical", action="store_true")
    args = parser.parse_args(argv)
    if any(v is not None and v <= 0 for v in (args.cycles, args.seconds, args.sample_every)):
        parser.error("Duration and sample interval must be positive")
    if min(args.max_rss_growth_mib, args.max_handle_growth) < 0:
        parser.error("Growth limits cannot be negative")
    if args.cycles is None and args.seconds is None:
        args.cycles = 100
    return args


def check_audio(report):
    if (report["outcome"] != "done" or not report["played_ms"]
            or report["first_signal_ms"] is None or report["gate_rejected"]):
        raise RuntimeError("Missing or rejected speech")


async def active_reply(client):
    turn = await client.start(strategy="realtime")
    await turn.write("今天的任务还有很多，让我们一起来看看。")
    while turn.state != "playing":
        if turn.state in ("failed", "completed", "interrupted"):
            await turn.wait()
            raise RuntimeError("Turn ended before playback")
        await asyncio.sleep(.001)
    return turn


async def exercise_cycle(client, driver, engine):
    if not isinstance(engine.backend, SyntheticBackend):
        import torch
        torch.manual_seed(42)
    control = await client.start()
    for token in ("好的，", "请稍等。"):
        await control.write(token)
    report = await control.finish()
    check_audio(report)
    digest = driver.digest.hexdigest()
    underruns = report["underruns"]

    both = await client.start()
    await both.write("天亮了。")
    await both.flush()
    await both.write("早上好。")
    reply = await both.finish()
    check_audio(reply)
    if reply["server"]["segments"] != 2:
        raise RuntimeError("Expected two segments")
    underruns += reply["underruns"]

    gate = await client.start()
    await gate.write("print(123)\n")
    notice = await gate.finish()
    if not gate.rejected or not notice["gate_rejected"] or notice["first_signal_ms"] is None:
        raise RuntimeError("Missing rejection notice")
    underruns += notice["underruns"]

    interrupted = await active_reply(client)
    await client.interrupt()
    old = await active_reply(client)
    new = await client.replace()
    await old.interrupt()
    await new.write("请继续。")
    recovered = await new.finish()
    check_audio(recovered)
    if (interrupted.state != "interrupted" or interrupted.cancel_reason != "interrupted"
            or old.state != "interrupted" or old.cancel_reason != "replaced"):
        raise RuntimeError("Stale cancellation or wrong turn state")
    return {"digest": digest, "underruns": underruns + recovered["underruns"],
            "generation_ms": report["server"]["generation_ms"],
            "first_signal_ms": report["first_signal_ms"]}


def snapshot(engine):
    # Only collect at checkpoints, never during timed generation or playback.
    gc.collect()
    proc = psutil.Process()
    count = proc.num_handles if hasattr(proc, "num_handles") else proc.num_fds
    status = engine.status()
    return dict(rss_mib=round(proc.memory_info().rss / 2**20, 2), handles=count(),
                threads=proc.num_threads(), tasks=len(asyncio.all_tasks()), pending=engine.pending,
                voices=status["cache"]["currsize"], features=(status["feature_cache"] or {}).get("size"))


def check_resources(base, current, rss_limit, handle_limit):
    limits = {"rss_mib": rss_limit, "handles": handle_limit, "tasks": 0, "threads": 4}
    for key, limit in limits.items():
        if current[key] - base[key] > limit:
            raise RuntimeError(f"{key} exceeded growth limit {limit}")


async def settle(server, engine):
    # Cancellation returns before a native block has released the worker.
    async with asyncio.timeout(60):
        while server.server_state.tasks or engine.pending:
            await asyncio.sleep(.005)
        await asyncio.get_running_loop().run_in_executor(engine.worker, lambda: None)
        await asyncio.sleep(0)


def emit(**values):
    print(json.dumps(values), flush=True)


async def measure(args, server, engine, client, driver):
    async with asyncio.timeout(300):
        warm = await exercise_cycle(client, driver, engine)
    await settle(server, engine)
    base = snapshot(engine)
    emit(phase="warm", device=engine.backend.device, **base)
    started = monotonic()
    cycles = changed = underruns = 0
    generation = signal = 0.
    while True:
        async with asyncio.timeout(300):
            result = await exercise_cycle(client, driver, engine)
        await settle(server, engine)
        cycles += 1
        changed += result["digest"] != warm["digest"]
        underruns += result["underruns"]
        generation += result["generation_ms"]
        signal += result["first_signal_ms"]
        if driver.open_count != 1:
            raise RuntimeError("Unexpected number of output streams")
        elapsed = monotonic() - started
        done = cycles >= args.cycles if args.cycles else elapsed >= args.seconds
        if done or cycles % args.sample_every == 0:
            current = snapshot(engine)
            emit(phase="sample", cycles=cycles, turns=cycles * 6, seconds=round(elapsed, 2),
                 changed_controls=changed, underruns=underruns, **current)
            check_resources(base, current, args.max_rss_growth_mib, args.max_handle_growth)
            if changed and (args.require_identical or args.device == "synthetic"):
                raise RuntimeError("Rendered control PCM changed")
            if engine.backend.device == "cpu" and underruns:
                raise RuntimeError("CPU auto playback underrun")
        if done:
            return dict(cycles=cycles, turns=cycles * 6, seconds=round(elapsed, 2),
                        mean_generation_ms=round(generation / cycles, 2),
                        mean_first_signal_ms=round(signal / cycles, 2),
                        changed_controls=changed, underruns=underruns)


async def run(args):
    factory = SyntheticBackend if args.device == "synthetic" else lambda: VoxBackend.resident(args.device, 8)
    app = create_app(factory, Path(__file__).resolve().parent / "references", warm_voice=args.voice)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    driver = VirtualAudio()
    with monitor_errors(), socket.socket() as sock, patch.dict("sys.modules", sounddevice=driver):
        sock.bind(("127.0.0.1", 0))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Service startup failed")
                await asyncio.sleep(.05)
            port = sock.getsockname()[1]
            async with VoiceClient(port, voice=args.voice, mode="regular" if args.voice else "auto",
                                   language="zh", metrics=True) as client:
                result = await measure(args, server, app.state.engine, client, driver)
        finally:
            server.should_exit = True
            await task
    if driver.open_count:
        raise RuntimeError("Output not closed")
    emit(phase="passed", **result)


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
