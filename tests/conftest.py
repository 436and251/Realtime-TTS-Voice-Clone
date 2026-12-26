from threading import Event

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
