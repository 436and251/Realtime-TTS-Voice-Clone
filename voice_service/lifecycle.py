"""Opt-in local service leases. No model imports or per-utterance health polling."""

import argparse
import asyncio
from contextlib import nullcontext
from enum import StrEnum
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from weakref import WeakValueDictionary

from .host import PORT_BUSY, port_free


def add_service_options(parser):
    parser.add_argument("--auto-start", action=argparse.BooleanOptionalAction, default=False, help="自动启动或复用本地语音服务")
    parser.add_argument("--device", default="auto", help="托管设备 auto、cpu、cuda、cuda:N 或 mps")
    parser.add_argument("--warm-voice", help="新启动服务时预热的模板")
    parser.add_argument("--startup-timeout", type=float, default=180, help="等待服务就绪的秒数")


def service_context(args):
    if not args.auto_start:
        return nullcontext()
    return LocalService(args.port, device=args.device, warm_voice=args.warm_voice,
                        startup_timeout=args.startup_timeout)


class ServiceState(StrEnum):
    STOPPED = "stopped"
    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"
    FAILED = "failed"


async def probe(http, port):
    """Return None while loading. Never treat an arbitrary HTTP 200 as a model."""
    import httpx

    url = f"http://127.0.0.1:{port}/v1"
    try:
        response = await http.get(url + "/health")
        legacy = response.status_code == 404
        if legacy:
            response = await http.get(url + "/status")
    except (httpx.ConnectError, httpx.TimeoutException, httpx.ReadError):
        return None
    except httpx.HTTPError as exc:
        raise RuntimeError(f"端口 {port} 未提供可用的 Voice Maker 服务") from exc
    try:
        info = response.json()
    except ValueError:
        info = None
    if response.status_code == 200 and isinstance(info, dict) and isinstance(info.get("device"), str):
        if legacy:
            if info.get("backend") == "VoxBackend" and {"sample_rate", "cache", "max_jobs"} <= info.keys():
                return {"device": info["device"], "pid": None}
        elif (info.get("service") == "voice-maker" and info.get("ready") is True
              and type(info.get("pid")) is int and info["pid"] > 0):
            return info
    raise RuntimeError(f"端口 {port} 已被其他服务占用，请更换端口")


def matches_process(launcher, pid):
    if pid is None:
        return False
    if pid == launcher:
        return True
    # Windows venv python.exe can be a launcher waiting for the interpreter.
    import psutil

    try:
        return psutil.Process(pid).ppid() == launcher
    except psutil.Error:
        return False


def kill_process_tree(child):
    import psutil

    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except psutil.Error:
        descendants = []
    for process in reversed(descendants):
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        child.kill()
    except ProcessLookupError:
        pass


def startup_failure(code, warm_voice):
    # A windowless child may have no visible stderr. Diagnose only on failure.
    from importlib.util import find_spec
    from .voices import VoiceLibrary

    message = f"语音服务启动失败，退出码 {code}"
    missing = [name for name in ("fastapi", "uvicorn", "torch", "voxcpm") if find_spec(name) is None]
    if missing:
        return f"{message}，当前解释器 {sys.executable} 缺少 {', '.join(missing)}"
    if warm_voice:
        try:
            VoiceLibrary(Path(__file__).resolve().parents[1] / "references").find(warm_voice)
        except ValueError as exc:
            return f"{message}，预热模板 {warm_voice} 无效，{exc}"
    return f"{message}，请检查服务日志"


class _Instance:
    """One port on one event loop. Borrowed servers never have a process handle."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.users = 0
        self.process = None
        self.info = None

    async def launch(self, config):
        args = [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve().parents[1] / "server.py"),
                "--managed", "--port", str(config.port), "--device", config.requested]
        if config.warm_voice:
            args.extend(["--warm-voice", config.warm_voice])
        env = os.environ.copy()
        env.pop("VOICE_LLM_API_KEY", None)
        self.process = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    async def initialize(self, config):
        import httpx

        if port_free(config.port):
            await self.launch(config)
        async with httpx.AsyncClient(timeout=1, trust_env=False, follow_redirects=False) as http:
            while True:
                child = self.process
                if child and child.returncode is not None:
                    if child.returncode != PORT_BUSY:
                        raise RuntimeError(startup_failure(child.returncode, config.warm_voice))
                    # A concurrent launcher reserved the port before our child.
                    self.process = child = None
                info = await probe(http, config.port)
                if info and (not child or matches_process(child.pid, info["pid"])):
                    self.info = info
                    return
                await asyncio.sleep(.15)

    async def shutdown(self, timeout):
        # A cancelled close must finish reaping before the port lock is released.
        cleanup = asyncio.create_task(self._shutdown(timeout))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise

    async def _shutdown(self, timeout):
        child = self.process
        if child:
            child.stdin.close()
            if child.returncode is None:
                try:
                    await asyncio.wait_for(child.wait(), timeout)
                except TimeoutError:
                    kill_process_tree(child)
                    await child.wait()
        self.process = self.info = None


_instances = WeakValueDictionary()


class LocalService:
    """Start or borrow a loopback Voice Maker instance, and release it on exit."""

    def __init__(self, port=9880, *, device="auto", warm_voice=None, startup_timeout=180,
                 shutdown_timeout=15):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("端口必须在 1 到 65535 之间")
        if not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", device):
            raise ValueError("不支持的设备")
        if any(not math.isfinite(t) or t <= 0 for t in (startup_timeout, shutdown_timeout)):
            raise ValueError("超时时间必须为正数")
        self.port = port
        self.requested = "cuda:0" if device == "cuda" else device
        self.warm_voice = warm_voice
        self.startup_timeout = startup_timeout
        self.shutdown_timeout = shutdown_timeout
        self._lock = asyncio.Lock()
        self._instance = None
        self._state = ServiceState.STOPPED

    @property
    def state(self):
        if self._state == ServiceState.READY and self.owned and self._instance.process.returncode is not None:
            return ServiceState.FAILED
        return self._state

    @property
    def owned(self):
        return self._instance is not None and self._instance.process is not None

    @property
    def device(self):
        return self._instance.info["device"] if self._instance and self._instance.info else None

    @property
    def pid(self):
        return self._instance.info["pid"] if self._instance and self._instance.info else None

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *exc):
        await self.close()

    async def start(self):
        async with self._lock:
            if self.state == ServiceState.READY:
                return self
            if self._instance:
                raise RuntimeError("托管进程已退出，请重启或关闭服务")
            key = (asyncio.get_running_loop(), self.port)
            instance = _instances.setdefault(key, _Instance())
            self._state = ServiceState.STARTING
            try:
                async with asyncio.timeout(self.startup_timeout):
                    async with instance.lock:
                        await self._acquire(instance)
            except TimeoutError as exc:
                self._state = ServiceState.FAILED
                raise TimeoutError(f"等待本地语音服务就绪超时，端口 {self.port}") from exc
            except BaseException:
                self._state = ServiceState.FAILED
                raise
            return self

    async def _acquire(self, instance):
        try:
            if not instance.users:
                await instance.initialize(self)
            elif instance.process and instance.process.returncode is not None:
                raise RuntimeError("共享服务已退出")
            actual = instance.info["device"]
            if self.requested not in ("auto", actual):
                raise RuntimeError(f"现有服务使用 {actual}，请求设备为 {self.requested}")
        except BaseException:
            if not instance.users:
                await instance.shutdown(self.shutdown_timeout)
            raise
        instance.users += 1
        self._instance = instance
        self._state = ServiceState.READY

    async def _release(self, instance):
        self._state = ServiceState.STOPPING
        instance.users -= 1
        try:
            if not instance.users:
                await instance.shutdown(self.shutdown_timeout)
        finally:
            self._instance = None
            self._state = ServiceState.STOPPED

    async def close(self):
        async with self._lock:
            if self._instance:
                async with self._instance.lock:
                    await self._release(self._instance)
            self._state = ServiceState.STOPPED

    async def restart(self):
        async with self._lock:
            instance = self._instance
            if not self.owned:
                raise RuntimeError("只能重启自己启动的服务")
            async with instance.lock:
                if instance.users != 1:
                    raise RuntimeError("其他客户端仍在使用服务")
                await self._release(instance)
                self._state = ServiceState.STARTING
                try:
                    async with asyncio.timeout(self.startup_timeout):
                        await self._acquire(instance)
                except BaseException:
                    self._state = ServiceState.FAILED
                    raise
            return self
