from io import BytesIO
import wave

import pytest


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
    from time import monotonic

    client, backend = service
    with client.websocket_connect("ws://127.0.0.1/v1/speech") as socket:
        socket.send_json({"input": "wait", "strategy": "realtime"})
        socket.receive_json()
        socket.receive_bytes()
        # Exiting TestClient also cancels its ASGI task. Verify the disconnect
        # itself releases the slot before allowing the native call to return.
        socket.close()
        try:
            deadline = monotonic() + 2
            while client.get("/v1/status").json()["pending"]:
                assert monotonic() < deadline, "Disconnected job still owns the slot"
        finally:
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


def test_cancel_during_prepare_does_not_start_generation(service, monkeypatch):
    from threading import Event
    client, backend = service
    engine = client.app.state.engine
    entered, release = Event(), Event()
    resolve = engine.voices.resolve

    def wait_for_prompt(*args):
        entered.set()
        assert release.wait(3)
        return resolve(*args)

    monkeypatch.setattr(engine.voices, "resolve", wait_for_prompt)
    try:
        with client.websocket_connect("ws://127.0.0.1/v1/speech") as ws:
            ws.send_json({"input": "old", "voice": "amy"})
            assert ws.receive_json()["type"] == "start"
            assert entered.wait(2)
            ws.send_json({"type": "cancel"})
            assert ws.receive_json()["type"] == "cancelled"
    finally:
        release.set()
    assert client.post("/v1/audio/speech", json={"input": "next"}).is_success
    assert backend.utterances == [("next", None)]


def test_warm_voice_populates_both_modes_before_first_request(tmp_path):
    from fastapi.testclient import TestClient
    from voice_service.api import create_app
    from conftest import ToneBackend

    folder = tmp_path / "warm"
    folder.mkdir()
    (folder / "prompt.wav").touch()
    (folder / "prompt.txt").write_text("おはよう。", encoding="utf8")
    backend = ToneBackend()
    backend.cuda_graphs = True
    app = create_app(lambda: backend, tmp_path, warm_voice="warm")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert backend.preparations == 2 and not backend.utterances
        for mode in ("regular", "ultimate"):
            response = client.post("/v1/audio/speech", json={
                "input": "hello", "voice": "warm", "mode": mode})
            assert response.is_success
        status = client.get("/v1/status").json()
        assert status["cuda_graphs"] and status["cache"]["hits"] == 2
        assert backend.utterances == [("hello", "regular"), ("hello", "おはよう。")]


@pytest.mark.parametrize("capacity,transcript", [(1, "hello"), (2, None), (2, "")])
def test_warm_voice_keeps_regular_when_only_one_entry_possible(tmp_path, capacity, transcript):
    from fastapi.testclient import TestClient
    from voice_service.api import create_app
    from conftest import ToneBackend

    folder = tmp_path / "warm"
    folder.mkdir()
    (folder / "prompt.wav").touch()
    if transcript is not None:
        (folder / "prompt.txt").write_text(transcript, encoding="utf8")
    backend = ToneBackend()
    app = create_app(lambda: backend, tmp_path, cache_size=capacity, warm_voice="warm")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert backend.preparations == 1
        assert client.post("/v1/audio/speech", json={
            "input": "hello", "voice": "warm", "mode": "regular"}).is_success
        assert backend.preparations == 1


def test_missing_warm_voice_reports_startup_error(tmp_path):
    from fastapi.testclient import TestClient
    from voice_service.api import create_app

    def load():
        pytest.fail("invalid template should fail before loading model")

    with pytest.raises(ValueError, match="找不到参考音频"):
        with TestClient(create_app(load, tmp_path, warm_voice="missing")):
            pytest.fail("invalid startup voice accepted")


@pytest.mark.parametrize("endpoint", ["speech", "dialogue"])
def test_complete_long_audio_preserves_every_sample(service, monkeypatch, endpoint):
    import numpy as np

    client, backend = service
    samples = np.tile(np.array([0., .5, -1.], dtype=np.float32), 176000)
    monkeypatch.setattr(backend, "rate", 48000)
    monkeypatch.setattr(backend, "generate", lambda *args: iter([samples]))
    with client.websocket_connect("ws://127.0.0.1/v1/" + endpoint) as ws:
        if endpoint == "speech":
            ws.send_json({"input": "hello", "strategy": "complete"})
        else:
            ws.send_json({"type": "start", "strategy": "complete"})
            ws.send_json({"type": "delta", "text": "hello"})
            ws.send_json({"type": "end"})
        assert ws.receive_json()["type"] == "start"
        if endpoint == "dialogue":
            assert ws.receive_json()["type"] == "segment"
        output = bytearray()
        while len(output) < samples.size * 2:
            block = ws.receive_bytes()
            assert 0 < len(block) <= 65536
            output.extend(block)
        assert ws.receive_json() == {"type": "done"}
        assert output == bytes.fromhex("0000 0040 0080") * 176000
