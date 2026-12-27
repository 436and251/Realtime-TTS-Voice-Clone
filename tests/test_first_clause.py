import json

import pytest

from voice_service import segmentation


@pytest.fixture
def elapsed(monkeypatch):
    start = 1.0
    monkeypatch.setattr(segmentation, "monotonic", lambda: start)

    def advance(seconds):
        monkeypatch.setattr(segmentation, "monotonic", lambda: start + seconds)

    return advance


@pytest.mark.parametrize("prefix", ["今天的天气真好，", "雨がやんだら、"])
def test_delayed_first_clause_only(elapsed, prefix):
    parser = segmentation.Segmenter(early_clause=True)
    assert parser.feed(prefix[:-1]) == []
    elapsed(0.25)
    assert parser.feed(prefix[-1]) == [prefix]
    elapsed(1)
    assert parser.feed(prefix) == []
    assert parser.feed("结束。") == [prefix + "结束。"]


@pytest.mark.parametrize("prefix", [
    "你好，", "（平静而温柔）你好，", "（安静而又温柔，", "今天总价是1,000，",
    "今天学习代码：print(x)，", "苹果香蕉橘子、", "Dr. Smith，",
])
def test_avoid_fragmenting_ambiguous_input(elapsed, prefix):
    parser = segmentation.Segmenter(early_clause=True)
    parser.feed(prefix[:-1])
    elapsed(1)
    assert parser.feed(prefix[-1]) == []
    assert parser.flush() == [prefix]


def test_burst_and_complete_sentence_keep_context(elapsed):
    parser = segmentation.Segmenter(early_clause=True)
    parser.feed("今天的天气")
    elapsed(0.05)
    assert parser.feed("真好，") == []
    assert parser.feed("出去吧。") == ["今天的天气真好，出去吧。"]
    parser = segmentation.Segmenter(early_clause=True)
    parser.feed("今天的天气")
    elapsed(1)
    assert parser.feed("真好，出去吧。") == ["今天的天气真好，出去吧。"]


def test_explicit_flush_consumes_first_clause(elapsed):
    parser = segmentation.Segmenter(early_clause=True)
    parser.feed("开头")
    assert parser.flush() == ["开头"]
    parser.feed("今天的天气真好")
    elapsed(1)
    assert parser.feed("，") == []


@pytest.mark.parametrize("strategy", ["auto", "complete", "buffered"])
def test_non_realtime_dialogue_keeps_first_sentence(service, strategy, monkeypatch):
    client, backend = service
    ticks = iter([1, 1.5])
    monkeypatch.setattr(segmentation, "monotonic", lambda: next(ticks))
    with client.websocket_connect("ws://localhost/v1/dialogue") as ws:
        ws.send_json({"type": "start", "strategy": strategy})
        for text in ("今天的天气", "真好，", "我们出发。"):
            ws.send_json({"type": "delta", "text": text})
        ws.send_json({"type": "end"})
        while True:
            frame = ws.receive()
            if "text" in frame:
                if json.loads(frame["text"])["type"] == "done":
                    break
    assert backend.utterances == [("今天的天气真好，我们出发。", None)]
