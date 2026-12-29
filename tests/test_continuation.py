"""Exercise VoxCPM-style sliding features on CPU, without loading model weights."""
import torch
from fastapi.testclient import TestClient

from voice_service import segmentation
from voice_service.api import create_app
from voice_service.backend import VoxBackend


class ContinuationModel:
    sample_rate = 16000

    def build_prompt_cache(self, **options):
        return dict(mode="ref_continuation", prompt_text="元。", audio_feat=torch.zeros(1, 1, 1))

    def merge_prompt_cache(self, original, text, features):
        return dict(original, prompt_text=original["prompt_text"] + text,
                    audio_feat=torch.cat([original["audio_feat"], features]))

    def generate_with_prompt_cache_streaming(self, target_text, prompt_cache, inference_timesteps):
        expected = "元。雨がやんだら、" if target_text == "出発。" else "元。"
        assert prompt_cache["prompt_text"] == expected
        assert inference_timesteps == 6
        if target_text == "出発。":
            assert prompt_cache["audio_feat"].flatten().tolist() == [0, 1, 2]
        else:
            assert prompt_cache["audio_feat"].shape == (1, 1, 1)
        history = [torch.full((1, 1, 1, 1), -1.)]
        for value in (1, 2):
            history.append(torch.full((1, 1, 1, 1), float(value)))
            yield torch.tensor([[0.25]]), None, history


def test_only_second_adaptive_clause_receives_new_features(tmp_path, monkeypatch):
    voice = tmp_path / "test"
    voice.mkdir()
    (voice / "prompt.wav").touch()
    (voice / "prompt.txt").write_text("元。", encoding="utf8")
    app = create_app(lambda: VoxBackend(ContinuationModel(), "cpu"), tmp_path)
    with TestClient(app, base_url="http://localhost") as client:
        for _ in range(2):
            times = iter([1, 1.5])
            monkeypatch.setattr(segmentation, "monotonic", lambda: next(times))
            with client.websocket_connect("ws://localhost/v1/dialogue") as ws:
                ws.send_json(dict(type="start", strategy="realtime", voice="test", mode="ultimate"))
                for text in ("雨がやんだら", "、", "出発。再見。"):
                    ws.send_json(dict(type="delta", text=text))
                ws.send_json(dict(type="end"))
                assert ws.receive_json()["type"] == "start"
                for index in range(3):
                    assert ws.receive_json() == dict(type="segment", index=index)
                    assert ws.receive_bytes() + ws.receive_bytes() == bytes.fromhex("00200020")
                assert ws.receive_json()["type"] == "done"


def test_stream_without_latent_history_uses_independent_clauses():
    from voice_service.backend import Continuation

    class AudioOnly(ContinuationModel):
        def generate_with_prompt_cache_streaming(self, **kwargs):
            yield torch.tensor([[0.25]]), None, None

    backend = VoxBackend(AudioOnly(), "cpu")
    link = Continuation()
    voice = backend.prepare("test", "元。")
    chunks = list(backend.generate_linked("雨がやんだら、", voice, 6, link))
    assert chunks[0].item() == 0.25
    assert link.features is None


def test_cancelled_first_clause_never_publishes_partial_context():
    from voice_service.backend import Continuation

    backend = VoxBackend(ContinuationModel(), "cpu")
    link = Continuation()
    voice = backend.prepare("test", "元。")
    stream = backend.generate_linked("雨がやんだら、", voice, 6, link)
    assert next(stream).item() == 0.25
    stream.close()
    assert link.features is None


def test_changed_reference_never_reuses_old_context():
    from voice_service.backend import Continuation

    backend = VoxBackend(ContinuationModel(), "cpu")
    link = Continuation()
    original = backend.prepare("test", "元。")
    list(backend.generate_linked("雨がやんだら、", original, 6, link))
    replacement = backend.prepare("test", "元。")
    chunks = list(backend.generate_linked("新しい声。", replacement, 6, link))
    assert chunks[0].item() == 0.25


def test_trailing_silent_patches_do_not_condition_the_next_clause():
    from voice_service.backend import Continuation

    class Padded(ContinuationModel):
        def generate_with_prompt_cache_streaming(self, **kwargs):
            for i, level in enumerate([0.25, 0, 0.0005, 0, 0], 1):
                yield torch.full((1, 160), float(level)), None, [torch.full((1, 1, 1, 1), i)]

    backend = VoxBackend(Padded(), "cpu")
    link = Continuation()
    voice = backend.prepare("test", "元。")
    audio = list(backend.generate_linked("雨がやんだら、", voice, 6, link))
    assert len(audio) == 5
    assert link.features.flatten().tolist() == [1, 2, 3]


def test_reference_only_mode_does_not_propagate_generated_style():
    from voice_service.backend import Continuation

    class Reference(ContinuationModel):
        def generate_with_prompt_cache_streaming(self, prompt_cache, **options):
            assert prompt_cache["mode"] == "reference"
            assert "prompt_text" not in prompt_cache
            yield torch.tensor([[0.25]]), None, [torch.ones(1, 1, 1, 1)]

    backend = VoxBackend(Reference(), "cpu")
    link = Continuation()
    voice = dict(mode="reference", ref_audio_feat=torch.zeros(1, 1, 1))
    for text in ["走过前面的路口，", "就到车站了。"]:
        samples = list(backend.generate_linked(text, voice, 6, link))
        assert samples[0].item() == 0.25
        assert link.features is None


def test_dialogue_keeps_reviewed_settings_beyond_join(monkeypatch):
    import asyncio
    from voice_service import dialogue

    seen = []

    async def record(ws, engine, request, header, adjust=None, link=None, metrics=None):
        seen.append(link)
        if link is not None:
            link.rng = ("source", "state")
            link.tempo = .92
        if adjust:
            adjust(b"\x10\x03" * 1600)

    monkeypatch.setattr(dialogue, "deliver", record)
    queue = asyncio.Queue()
    for text in ("雨がやんだら、", "出発。", "再見。", "またね。"):
        queue.put_nowait((text, True))
    queue.put_nowait(None)
    asyncio.run(dialogue.synthesize(None, VoxBackend(ContinuationModel(), "cpu"), queue,
                                    dict(strategy="realtime", language="ja")))
    assert len(seen) == 4
    assert all(link is seen[0] for link in seen)


def test_reviewed_third_clause_uses_original_prompt_and_keeps_tempo(tmp_path):
    from voice_service.backend import Continuation
    from test_seeds import archive

    backend = VoxBackend(ContinuationModel(), "cpu")
    path = archive(tmp_path, language="ja", mode="ultimate",
                   approved={"雨がやんだら、": 919}, tempo={"919": .92})
    voice = dict(backend.prepare(path, "元。"), ref_audio_feat=torch.zeros(1))
    link = Continuation(path=path, language="ja")
    for index, text in enumerate(("雨がやんだら、", "出発。", "またね。")):
        audio = list(backend.generate_linked(text, voice, 6, link))
        assert len(audio) == 2
        assert link.tempo == .92
        assert (link.features is not None) == (index == 0)
