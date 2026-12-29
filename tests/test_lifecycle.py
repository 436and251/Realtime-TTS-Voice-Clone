"""No real processes, listeners, models or GPUs are needed for lifecycle tests."""

import asyncio
import os

import httpx
import pytest

from test_desktop import devices
from test_voice_client import sockets, until
from voice_client import VoiceClient


def run(coro):
    asyncio.run(asyncio.wait_for(coro, 3))


def ready(pid=99, device="cpu"):
    return dict(service="voice-maker", ready=True, pid=pid, device=device)


class Child:
    def __init__(self, pid):
        self.pid = pid
        self.returncode = None
        self.stdin = self
        self.closed = self.killed = self.hang = False
        self.exit = asyncio.Event()

    def close(self):
        self.closed = True
        if not self.hang:
            self.returncode = 0
            self.exit.set()

    def kill(self):
        self.killed = True
        self.returncode = -9
        self.exit.set()

    async def wait(self):
        await self.exit.wait()
        return self.returncode


@pytest.fixture
def local(monkeypatch):
    from voice_service import lifecycle

    children = []
    monkeypatch.setattr(lifecycle, "kill_process_tree", lambda child: child.kill())

    async def spawn(*args, **kwargs):
        child = Child(100 + len(children))
        child.args = args
        child.options = kwargs
        children.append(child)
        return child

    async def probe(http, port):
        if children:
            return ready(children[-1].pid)

    monkeypatch.setattr(lifecycle, "port_free", lambda port: True)
    monkeypatch.setattr(lifecycle, "probe", probe)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return children


def test_health_is_ready_after_lifespan(service):
    client, backend = service
    result = client.get("/v1/health")
    assert result.status_code == 200
    assert result.json() == ready(os.getpid(), backend.device)
    assert client.get("/v1/health", headers={"origin": "https://example.org"}).status_code == 403


def test_concurrent_clients_share_one_child_and_last_owner_drains(local):
    from voice_client import LocalService

    async def exercise():
        first = LocalService(port=9890, warm_voice="amy", device="cpu")
        other = LocalService(port=9890)
        await asyncio.gather(first.start(), first.start(), other.start())
        child, = local
        assert first.state == other.state == "ready"
        assert first.owned and first.pid == other.pid == child.pid
        assert first.device == "cpu" and child.options["stdin"] == asyncio.subprocess.PIPE
        assert "--managed" in child.args and "amy" in child.args and "9890" in child.args
        with pytest.raises(RuntimeError):
            await first.restart()
        await first.close()
        assert not child.closed and other.state == "ready"
        await other.close()
        await other.close()
        assert child.closed and not child.killed and first.state == other.state == "stopped"

    run(exercise())


def test_external_service_is_borrowed_and_cannot_be_restarted(local, monkeypatch):
    from voice_service import lifecycle

    async def external(http, port):
        return ready(device="cuda:0")

    monkeypatch.setattr(lifecycle, "port_free", lambda port: False)
    monkeypatch.setattr(lifecycle, "probe", external)

    async def exercise():
        async with lifecycle.LocalService(device="cuda") as borrowed:
            assert not borrowed.owned and borrowed.pid == 99
            with pytest.raises(RuntimeError):
                await borrowed.restart()
            with pytest.raises(RuntimeError, match="cpu"):
                await lifecycle.LocalService(device="cpu").start()
        assert not local

    run(exercise())


def test_owned_restart_and_unexpected_exit(local):
    from voice_client import LocalService

    async def exercise():
        async with LocalService() as host:
            await host.restart()
            first, second = local
            assert first.closed and host.pid == second.pid
            second.returncode = 7
            second.exit.set()
            assert host.state == "failed"
        assert not second.killed

    run(exercise())


@pytest.mark.parametrize("payload", [{"ready": True}, {"service": "other"}, [], {"device": "cpu"}])
def test_foreign_listener_is_not_accepted(payload):
    from voice_service.lifecycle import probe

    async def exercise():
        transport = httpx.MockTransport(lambda r: httpx.Response(200, json=payload))
        async with httpx.AsyncClient(transport=transport) as http:
            with pytest.raises(RuntimeError):
                await probe(http, 9880)

    run(exercise())


def test_start_timeout_reaps_only_own_hung_process(local, monkeypatch):
    from voice_service import lifecycle

    async def unready(http, port):
        local[0].hang = True
        await asyncio.Event().wait()

    monkeypatch.setattr(lifecycle, "probe", unready)

    async def exercise():
        host = lifecycle.LocalService(startup_timeout=.15, shutdown_timeout=.01)
        with pytest.raises(TimeoutError):
            await host.start()
        assert host.state == "failed"
        assert local[0].closed and local[0].killed

    run(exercise())


def test_cancelled_start_frees_port_for_retry(local, monkeypatch):
    from voice_service import lifecycle

    async def pending(http, port):
        if len(local) == 1:
            await asyncio.Event().wait()
        return ready(local[-1].pid)

    monkeypatch.setattr(lifecycle, "probe", pending)

    async def exercise():
        host = lifecycle.LocalService()
        starting = asyncio.create_task(host.start())
        await until(lambda: local)
        starting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starting
        assert local[0].closed
        async with host:
            assert host.pid == local[1].pid

    run(exercise())


def test_exit_during_loading_is_reported_without_timeout(local, monkeypatch):
    from voice_service import lifecycle

    async def failed(http, port):
        local[0].returncode = 23
        return None

    monkeypatch.setattr(lifecycle, "probe", failed)

    async def exercise():
        host = lifecycle.LocalService()
        with pytest.raises(RuntimeError, match="23"):
            await host.start()
        assert host.state == "failed" and not local[0].killed

    run(exercise())


def test_sdk_starts_before_use_and_does_not_forward_process_flags(local, devices, sockets):
    async def exercise():
        async with VoiceClient(auto_start=True, device="cpu", voice="amy") as client:
            assert len(local) == 1
            await client.start()
            await until(lambda: sockets and sockets[0].sent)
            assert sockets[0].sent[0] == {"type": "start", "voice": "amy"}
            assert not local[0].closed
        assert local[0].closed and sockets[0].closed

    run(exercise())


def test_cancel_during_close_still_reaps_child(local):
    from voice_client import LocalService

    async def exercise():
        host = await LocalService(shutdown_timeout=.1).start()
        local[0].hang = True
        closing = asyncio.create_task(host.close())
        await until(lambda: local[0].closed)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert local[0].killed and host.state == "stopped"
        await host.close()

    run(exercise())


def test_waiting_for_shared_start_honors_own_deadline(local, monkeypatch):
    from voice_service import lifecycle

    async def delayed(http, port):
        await asyncio.sleep(.2)
        return ready(local[0].pid)

    monkeypatch.setattr(lifecycle, "probe", delayed)

    async def exercise():
        host = lifecycle.LocalService()
        starting = asyncio.create_task(host.start())
        await until(lambda: local)
        with pytest.raises(TimeoutError):
            await lifecycle.LocalService(startup_timeout=.02).start()
        await starting
        assert host.state == "ready" and not local[0].closed
        await host.close()

    run(exercise())


def test_speaker_failure_releases_service(local, monkeypatch):
    from desktop import Speaker

    async def fail(self):
        raise OSError("audio driver")

    monkeypatch.setattr(Speaker, "__aenter__", fail)

    async def exercise():
        with pytest.raises(OSError):
            async with VoiceClient(auto_start=True):
                pytest.fail("unreachable")
        assert local[0].closed

    run(exercise())
