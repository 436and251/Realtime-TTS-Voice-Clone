import pytest

from voice_service.segmentation import Segmenter

URL = "ws://127.0.0.1/v1/dialogue"


@pytest.mark.parametrize("text,expected", [
    ("你好！！接下来呢？再见", ["你好！", "接下来呢？", "再见"]),
    ("Dr. Lee paid 3.14 dollars. All good!", ["Dr. Lee paid 3.14 dollars.", "All good!"]),
    ("(平静，温柔)这是第一句话。\nGood morning", ["(平静，温柔)这是第一句话。", "Good morning"]),
    ("console.log(1)", ["console.log(1)"]),
    ("a != b", ["a != b"]),
    ("The total amount is 3,500 dollars.", ["The total amount is 3,500 dollars."]),
    ("这是一段比较长的开场白用来测试智能分句的效果，现在继续。",
     ["这是一段比较长的开场白用来测试智能分句的效果，", "现在继续。"]),
])
def test_boundaries_are_independent_of_token_size(text, expected):
    for chunks in ([text], text):
        parser = Segmenter()
        result = [part for chunk in chunks for part in parser.feed(chunk)]
        assert result + parser.flush() == expected
        assert parser.flush() == []


def test_long_input_has_bounded_segments():
    parser = Segmenter()
    text = "连续输入" * 500
    parts = parser.feed(text) + parser.flush()
    assert "".join(parts) == text
    assert max(map(len, parts)) <= 240


def start(ws, **options):
    ws.send_json({"type": "start", "strategy": "realtime", **options})
    assert ws.receive_json() == {
        "type": "start", "format": "pcm_s16le", "channels": 1, "sample_rate": 16000
    }


def segment(ws, index):
    assert ws.receive_json() == {"type": "segment", "index": index}
    assert ws.receive_bytes() + ws.receive_bytes() == bytes.fromhex("0000 0040 0080 0000")


def test_speak_before_end_flush_and_drain(service):
    client, backend = service
    with client.websocket_connect(URL) as ws:
        start(ws, voice="amy")
        for delta in ("你", "好。Hello", " ", "world"):
            ws.send_json({"type": "delta", "text": delta})
        segment(ws, 0)
        ws.send_json({"type": "flush"})
        segment(ws, 1)
        ws.send_json({"type": "delta", "text": "再见"})
        ws.send_json({"type": "end"})
        segment(ws, 2)
        assert ws.receive_json() == {"type": "done"}
    assert [item[0] for item in backend.utterances] == ["你好。", "Hello world", "再见"]
    assert backend.preparations == 1


def test_cancel_after_end_drops_remaining_segments(service):
    client, backend = service
    with client.websocket_connect(URL) as ws:
        start(ws)
        ws.send_json({"type": "delta", "text": "wait\n不要读。"})
        ws.send_json({"type": "end"})
        assert ws.receive_json()["type"] == "segment"
        assert ws.receive_bytes()
        ws.send_json({"type": "cancel"})
        assert ws.receive_json() == {"type": "cancelled"}
        backend.resume.set()
    assert backend.closed.wait(1)
    assert [t for t, _ in backend.utterances] == ["wait"]
    assert client.get("/v1/status").json()["pending"] == 0


def test_reject_split_code_once(service):
    client, backend = service
    with client.websocket_connect(URL) as ws:
        start(ws, language="zh")
        for token in ["print", "(123)\n后面也不要读。"]:
            ws.send_json({"type": "delta", "text": token})
        ws.send_json({"type": "end"})
        assert ws.receive_json()["gate"] == "rejected"
        assert ws.receive_bytes() and ws.receive_bytes()
        assert ws.receive_json() == {"type": "done"}
    assert [t for t, _ in backend.utterances] == ["请使用自然语言。"]


@pytest.mark.parametrize("message", [
    {"type": "delta"}, {"type": "delta", "text": "文" * 16385},
    {"type": "unknown"}, {"type": "end", "text": "oops"},
])
def test_invalid_input(service, message):
    client, _ = service
    with client.websocket_connect(URL) as ws:
        start(ws)
        ws.send_json(message)
        assert ws.receive_json()["type"] == "error"


def test_idle_stream_does_not_reserve_engine(service):
    client, _ = service
    with client.websocket_connect(URL) as ws:
        start(ws)
        ws.send_json({"type": "delta", "text": "未完成"})
        assert client.post("/v1/audio/speech", json={"input": "hello"}).status_code == 200
        ws.send_json({"type": "cancel"})
        assert ws.receive_json() == {"type": "cancelled"}


@pytest.mark.parametrize("message", [
    {"type": "start", "language": "invalid"},
    {"type": "start", "input": "hello"},
    {"type": "start", "strategy": "unknown"},
])
def test_start_validation(service, message):
    client, _ = service
    with client.websocket_connect(URL) as ws:
        ws.send_json(message)
        assert ws.receive_json()["type"] == "error"


def test_queue_overflow_does_not_start_inference(service):
    client, backend = service
    with client.websocket_connect(URL) as ws:
        start(ws)
        ws.send_json({"type": "delta", "text": "好。" * 129})
        assert ws.receive_json()["type"] == "error"
    assert not backend.utterances
