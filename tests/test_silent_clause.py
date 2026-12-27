"""A successful WebSocket exchange must not hide a silent adaptive clause."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import ToneBackend
from voice_service import segmentation
from voice_service.api import create_app


@pytest.mark.parametrize("silent_index,permanent", [(0, False), (1, False), (0, True)])
def test_retry_only_silent_clause_once(tmp_path, monkeypatch, silent_index, permanent):
    phrases = ["等这场雨停下来，", "我们就出发。"]

    class SilentOnce(ToneBackend):
        def generate(self, text, voice, steps, streaming):
            self.utterances.append(text)
            if text == phrases[silent_index] and (permanent or self.utterances.count(text) == 1):
                quiet = np.zeros(1600, dtype=np.float32)
                quiet[10] = 288 / 32768
                yield quiet
            else:
                yield np.full(1600, 0.25, dtype=np.float32)

    backend = SilentOnce()
    app = create_app(lambda: backend, tmp_path)
    ticks = iter([1, 1.5])
    monkeypatch.setattr(segmentation, "monotonic", lambda: next(ticks))
    with TestClient(app, base_url="http://localhost") as client:
        with client.websocket_connect("ws://localhost/v1/dialogue") as ws:
            ws.send_json({"type": "start", "strategy": "realtime"})
            assert ws.receive_json()["type"] == "start"
            for text in (phrases[0][:-1], "，", phrases[1]):
                ws.send_json({"type": "delta", "text": text})
            ws.send_json({"type": "end"})
            segments = []
            voiced = []
            while True:
                frame = ws.receive()
                if "bytes" in frame:
                    if max(np.frombuffer(frame["bytes"], "<i2")) == 8192:
                        voiced.append(segments[-1])
                    continue
                event = json.loads(frame["text"])
                if event["type"] != "segment":
                    break
                segments.append(event["index"])
    if permanent:
        assert event["type"] == "error"
        assert backend.utterances == [phrases[0]] * 2
    else:
        assert event["type"] == "done"
        assert segments == voiced == [0, 1]
        assert backend.utterances.count(phrases[silent_index]) == 2
        assert len(backend.utterances) == 3
