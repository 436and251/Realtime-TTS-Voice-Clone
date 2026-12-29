"""One resident model, one inference thread, bounded FIFO admission."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
from threading import Event
from time import perf_counter

from .backend import InferenceBackend
from .buffer import MAX_PACKET_BYTES, PlaybackBuffer, pcm16
from .voices import VoiceCache, VoiceLibrary


class Busy(Exception):
    pass


class Engine:
    def __init__(self, backend: InferenceBackend, root, worker, cache_size, max_jobs):
        self.backend = backend
        self.library = VoiceLibrary(root)
        self.voices = VoiceCache(backend.prepare, cache_size)
        self.worker = worker
        self.lock = asyncio.Lock()
        self.pending = 0
        self.max_jobs = max_jobs

    @property
    def rate(self):
        return self.backend.rate

    def status(self):
        optimizer = getattr(self.backend, "cpu_optimizer", None)
        affinity = getattr(self.backend, "affinity", None)
        return {
            "device": self.backend.device,
            "backend": type(self.backend).__name__,
            "cuda_graphs": getattr(self.backend, "cuda_graphs", False),
            "cpu_optimizations": optimizer is not None,
            "cpu_fp32": bool(optimizer and optimizer.promote),
            "dit_preconverted_layers": optimizer.dit_layers if optimizer else 0,
            "performance_cpus": affinity.cpus if affinity else [],
            "feature_cache": optimizer.info() if optimizer else None,
            "sample_rate": self.rate,
            "pending": self.pending,
            "max_jobs": self.max_jobs,
            "cache": self.voices.cached.cache_info()._asdict(),
        }

    def _generate(self, request, streaming, cancelled, link):
        path = self.library.find(request.voice) if request.voice is not None else None
        text = request.spoken_text()
        if cancelled.is_set():
            return
        voice = self.voices.resolve(path, request.mode, text)
        if cancelled.is_set():
            return
        if link is not None and hasattr(self.backend, "generate_linked"):
            link.path = path
            link.language = request.language
            yield from self.backend.generate_linked(text, voice, request.steps, link)
        else:
            yield from self.backend.generate(text, voice, request.steps, streaming)

    @asynccontextmanager
    async def job(self, request, streaming, link=None, metrics=None):
        if self.pending >= self.max_jobs:
            raise Busy("合成队列已满，请稍后重试")
        queued = perf_counter() if metrics else None
        self.pending += 1
        try:
            async with self.lock:
                cancelled = Event()
                chunks = self._generate(request, streaming, cancelled, link)
                if metrics:
                    chunks = metrics.measure(chunks, queued)
                aborted = False
                try:
                    yield chunks
                except asyncio.CancelledError:
                    aborted = True
                    raise
                finally:
                    # Queue cleanup behind any in-flight native kernel. Never close a
                    # running generator from another thread or block the event loop.
                    cancelled.set()
                    if aborted and metrics:
                        self.worker.submit(metrics.close_cancelled, chunks, perf_counter())
                    else:
                        self.worker.submit(chunks.close)
        finally:
            self.pending -= 1

    async def packets(self, chunks, strategy, initial_ms):
        gate = PlaybackBuffer(strategy, self.rate, initial_ms)
        loop = asyncio.get_running_loop()
        while True:
            start = perf_counter()
            samples = await loop.run_in_executor(self.worker, next, chunks, None)
            if samples is None:
                break
            for packet in gate.push(pcm16(samples), perf_counter() - start):
                yield packet
        for packet in gate.finish():
            yield packet
            if len(packet) == MAX_PACKET_BYTES:
                # A writable socket may not suspend while flushing a long sentence.
                await asyncio.sleep(0)


@asynccontextmanager
async def running_engine(factory, root, cache_size, max_jobs, warm_voice=None):
    warm_path = VoiceLibrary(root).find(warm_voice) if warm_voice is not None else None
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
    resources = ExitStack()

    def initialize():
        # Startup can be cancelled while the worker is still loading the model.
        backend = factory()
        if hasattr(backend, "close"):
            resources.callback(backend.close)
        return backend

    try:
        backend = await asyncio.get_running_loop().run_in_executor(worker, initialize)
        engine = Engine(backend, root, worker, cache_size, max_jobs)
        if warm_path is not None:
            await asyncio.get_running_loop().run_in_executor(worker, engine.voices.warm, warm_path)
        yield engine
    finally:
        cleanup = worker.submit(resources.close)
        await asyncio.to_thread(worker.shutdown)
        cleanup.result()
