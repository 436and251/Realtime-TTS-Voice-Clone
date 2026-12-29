"""Verify the loopback host and lifecycle CLI without starting a model."""

import argparse
import asyncio
from contextlib import nullcontext
import errno
import psutil
from unittest.mock import Mock

import httpx
import pytest
import uvicorn

from voice_service import host, lifecycle


def test_managed_host_reserves_port_before_serving(monkeypatch):
    sock = Mock()
    monkeypatch.setattr(host.socket, "socket", Mock(return_value=nullcontext(sock)))
    server = Mock()
    monkeypatch.setattr(uvicorn, "Server", Mock(return_value=server))
    monkeypatch.setattr(host, "Thread", Mock())
    monkeypatch.setattr(host.sys, "stdin", Mock())
    monkeypatch.setattr(host.os, "name", "nt")
    host.serve(Mock(), 9880, True)
    sock.bind.assert_called_once_with(("127.0.0.1", 9880))
    # No queued, timed-out connections before the Windows event loop accepts.
    sock.listen.assert_not_called()
    server.run.assert_called_once_with(sockets=[sock])
    host.Thread.return_value.start.assert_called_once()
    sock.bind.side_effect = OSError(errno.EADDRINUSE, "busy")
    with pytest.raises(SystemExit) as exc:
        host.serve(Mock(), 9880, True)
    assert exc.value.code == host.PORT_BUSY
    assert not host.port_free(9880)


def test_pipe_eof_requests_graceful_exit(monkeypatch):
    server = Mock(should_exit=False)
    monkeypatch.setattr(host.os, "read", Mock(return_value=b""))
    host.watch_parent(server, 1)
    assert server.should_exit is True


def test_cli_opt_in():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=9880)
    lifecycle.add_service_options(parser)
    assert not parser.parse_args([]).auto_start
    options = parser.parse_args(["--auto-start", "--device", "cuda", "--warm-voice", "amy"])
    service = lifecycle.service_context(options)
    assert service.requested == "cuda:0" and service.warm_voice == "amy"


@pytest.mark.parametrize("legacy", [True, False])
def test_probe_supported_versions(legacy):
    def respond(request):
        if request.url.path == "/v1/health":
            if legacy:
                return httpx.Response(404)
            return httpx.Response(200, json=dict(service="voice-maker", ready=True, device="cpu", pid=123))
        assert request.url.path == "/v1/status"
        return httpx.Response(200, json=dict(backend="VoxBackend", device="cpu", sample_rate=16000,
                                             cache={}, max_jobs=8))

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            info = await lifecycle.probe(http, 9880)
            assert info["device"] == "cpu"
            assert info["pid"] == (None if legacy else 123)

    asyncio.run(exercise())


def test_windows_venv_launcher_owns_interpreter(monkeypatch):
    interpreter = Mock()
    interpreter.ppid.return_value = 50
    monkeypatch.setattr(psutil, "Process", Mock(return_value=interpreter))
    assert lifecycle.matches_process(50, 51)
    assert not lifecycle.matches_process(40, 51)
    assert not lifecycle.matches_process(50, None)


def test_shutdown_timeout_cleans_up_venv_interpreter(monkeypatch):
    child = Mock(pid=123)
    interpreter = Mock()
    launcher = Mock()
    launcher.children.return_value = [interpreter]
    monkeypatch.setattr(psutil, "Process", Mock(return_value=launcher))
    lifecycle.kill_process_tree(child)
    interpreter.kill.assert_called_once()
    child.kill.assert_called_once()


@pytest.mark.parametrize("options", [{"port": 0}, {"port": 65536}, {"device": "bad"},
                                     {"startup_timeout": float("nan")}, {"shutdown_timeout": 0}])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        lifecycle.LocalService(**options)


@pytest.mark.parametrize("platform,custom", [("win32", None), ("win32", "my-cache"), ("linux", None)])
@pytest.mark.parametrize("managed", [False, True])
def test_server_sets_windows_numba_cache_before_model_loading(monkeypatch, tmp_path, platform, custom, managed):
    import os
    import sys
    import tempfile
    import server

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "argv", ["server.py"] + (["--managed"] if managed else []))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    if custom:
        monkeypatch.setenv("NUMBA_CACHE_DIR", custom)
    expected = custom
    if platform == "win32" and not custom:
        expected = str(tmp_path / "voice-maker-numba")

    monkeypatch.setitem(sys.modules, "torch", None)

    def create(factory, root, **options):
        with pytest.raises(ModuleNotFoundError, match="torch"):
            factory()
        assert os.environ.get("NUMBA_CACHE_DIR") == expected
        return "app"

    monkeypatch.setattr(server, "create_app", create)
    monkeypatch.setattr(server, "serve", Mock())
    server.main()
    server.serve.assert_called_once_with("app", 9880, managed)
