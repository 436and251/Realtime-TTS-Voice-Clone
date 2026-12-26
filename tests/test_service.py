from io import BytesIO
from threading import Event
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient


class ToneBackend:
    """Deterministic CPU stand-in for the expensive neural network."""
    rate = 16000
    device = "cpu"

    def __init__(self):
        self.utterances = []
        self.preparations = 0
        self.closed = Event()
        self.resume = Event()

    def prepare(self, path, transcript):
        self.preparations += 1
        return transcript or "regular"

    def generate(self, text, voice, steps, streaming):
        self.utterances.append((text, voice))
        try:
            if text == "error":
                raise RuntimeError("private model details")
            yield np.array([0., 0.5], dtype="float32")
            if text == "wait":
                self.resume.wait(timeout=3)
            yield np.array([-1., 0.], dtype="float32")
        finally:
            self.closed.set()


@pytest.fixture
def service(tmp_path):
    from voice_service.api import create_app
    folder = tmp_path / "amy"
    folder.mkdir()
    (folder / "prompt.wav").touch()
    backend = ToneBackend()
    app = create_app(lambda: backend, tmp_path, max_jobs=1)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        yield client, backend


def test_http_wav_and_resident_voice_cache(service):
    client, backend = service
    assert client.get("/v1/voices").json() == ["amy"]
    for text in ("hello", "next"):
        response = client.post("/v1/audio/speech", json={"voice": "amy", "input": text})
        assert response.headers["content-type"] == "audio/wav"
        with wave.open(BytesIO(response.content)) as audio:
            assert audio.getframerate() == 16000
            assert audio.getnchannels() == 1
            assert audio.readframes(4) == bytes.fromhex("0000 0040 0080 0000")
    assert backend.preparations == 1
    status = client.get("/v1/status").json()
    assert status["device"] == "cpu"
    assert status["cache"]["hits"] == 1
    assert status["pending"] == 0


@pytest.mark.parametrize("payload", [
    {"input": "   "}, {"input": "x", "steps": 0}, {"input": "x", "voice": "../amy"},
    {"input": "x", "voice": "amy", "mode": "ultimate"},
    {"input": "x", "mode": "regular"}, {"input": "x", "mode": "bad"},
])
def test_http_rejects_invalid_requests(service, payload):
    client, _ = service
    assert client.post("/v1/audio/speech", json=payload).status_code == 422


def test_model_failure_keeps_service_alive(service):
    client, _ = service
    response = client.post("/v1/audio/speech", json={"input": "error"})
    assert response.status_code == 500
    assert "private" not in response.text
    assert client.post("/v1/audio/speech", json={"input": "ok"}).status_code == 200


def test_stream_protocol(service):
    client, _ = service
    with client.websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_json({"input": "hi", "strategy": "realtime"})
        header = socket.receive_json()
        assert header == {"type": "start", "sample_rate": 16000, "format": "pcm_s16le", "channels": 1}
        assert socket.receive_bytes() == bytes.fromhex("0000 0040")
        assert socket.receive_bytes() == bytes.fromhex("0080 0000")
        assert socket.receive_json()["type"] == "done"


def test_invalid_stream_returns_error(service):
    with service[0].websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_json({"input": "hello", "strategy": "bogus"})
        assert socket.receive_json()["type"] == "error"


def test_cancel_while_generating_and_reject_overload(service):
    client, backend = service
    with client.websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_json({"input": "wait", "strategy": "realtime"})
        socket.receive_json()
        socket.receive_bytes()
        assert client.get("/v1/status").json()["pending"] == 1
        assert client.post("/v1/audio/speech", json={"input": "new"}).status_code == 429
        socket.send_json({"type": "cancel"})
        assert socket.receive_json()["type"] == "cancelled"
    backend.resume.set()
    assert backend.closed.wait(2)
    assert client.post("/v1/audio/speech", json={"input": "next"}).is_success


def test_disconnect_releases_decoder(service):
    client, backend = service
    with client.websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_json({"input": "wait", "strategy": "realtime"})
        socket.receive_json()
        socket.receive_bytes()
    backend.resume.set()
    assert backend.closed.wait(2)


def test_reject_browser_origin(service):
    client, _ = service
    response = client.post("/v1/audio/speech", json={"input": "hi"},
                           headers={"Origin": "https://example.org"})
    assert response.status_code == 403


def test_live_device_inventory_and_late_voice(service, tmp_path):
    client, _ = service
    assert "cpu" in client.get("/v1/status").json()["available_devices"]
    folder = tmp_path / "new voice"
    folder.mkdir()
    (folder / "prompt.wav").touch()
    assert client.get("/v1/voices").json() == ["amy", "new voice"]
    assert client.post("/v1/audio/speech", json={"input": "hi", "voice": "new voice"}).is_success


def test_ws_invalid_first_frame(service):
    with service[0].websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_bytes(b"invalid")
        assert socket.receive_json()["type"] == "error"


def test_auto_holds_short_stream_until_end(service):
    with service[0].websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_json({"input": "hi"})
        assert socket.receive_json()["type"] == "start"
        assert socket.receive_bytes() == bytes.fromhex("0000 0040 0080 0000")
        assert socket.receive_json()["type"] == "done"


def test_task_failure_does_not_leak_file_paths(service):
    client, _ = service
    with client.websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_json({"input": "error"})
        assert socket.receive_json()["type"] == "start"
        error = socket.receive_json()
        assert error["type"] == "error"
        assert "private" not in error["message"]


def test_nonlocal_websocket_origin_rejected(service):
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with service[0].websocket_connect("ws://127.0.0.1/v1/speech",
                                          headers={"origin": "https://example.org"}):
            pytest.fail("unexpected accepted connection")


def test_http_gate_replaces_whole_request_and_retains_voice(service):
    client, backend = service
    response = client.post("/v1/audio/speech", json={
        "input": "Here's my code: print('secret')", "voice": "amy", "language": "en-US"})
    assert response.is_success
    assert response.headers["x-voice-gate"] == "rejected"
    assert response.content.startswith(b"RIFF")
    assert backend.utterances == [("Please use natural language.", "regular")]


def test_websocket_gate_replaces_base64_before_first_chunk(service):
    client, backend = service
    with client.websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_json({"input": "QUJD" * 400, "language": "ja"})
        assert socket.receive_json()["gate"] == "rejected"
        assert socket.receive_bytes()
        assert socket.receive_json()["type"] == "done"
    assert backend.utterances == [("自然言語を使ってください。", None)]


def test_gate_limits_and_plain_text(service):
    client, backend = service
    for payload in ({"input": "你好。" * 200}, {"input": "hi", "language": "invalid"}):
        assert client.post("/v1/audio/speech", json=payload).status_code == 422
    response = client.post("/v1/audio/speech", json={"input": "Hello!", "language": "ja"})
    assert response.is_success
    assert backend.utterances == [("Hello!", None)]
