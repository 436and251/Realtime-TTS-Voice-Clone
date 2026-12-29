"""Local Step 6 seed policies with real torch CPU generators and no model."""
import json

import torch

from voice_service.backend import Continuation, VoxBackend
from voice_service.seeds import lookup


def archive(tmp_path, **changes):
    path = tmp_path / "prompt.wav"
    path.touch()
    profile = dict(language="zh", mode="regular", steps=6, rejected=[931, 935],
                   approved={"hello,": 919}, candidates={"other,": 921})
    profile.update(changes)
    path.with_name("seeds.json").write_text(json.dumps([profile]), encoding="utf8")
    return path


def test_only_reviewed_matching_seeds_and_rejection_takes_priority(tmp_path):
    path = archive(tmp_path)
    assert lookup(path, "hello,", "regular", 6, "zh") == 919
    assert lookup(path, "hello,", "regular", 6, "auto") == 919
    assert lookup(path, "hello,", "regular", 6, "ja") is None
    assert lookup(path, "hello,", "ultimate", 6, "zh") is None
    assert lookup(path, "hello,", "regular", 15, "zh") is None
    assert lookup(path, "other,", "regular", 6, "zh") is None
    for seed in [931, 935, -1, True, 2**64, "919"]:
        archive(tmp_path, approved={"hello,": seed})
        assert lookup(path, "hello,", "regular", 6, "zh") is None


def test_bad_or_missing_archive_does_not_break_speech(tmp_path):
    path = tmp_path / "prompt.wav"
    for data in (None, "{", "null", "[42]", "[{}]"):
        if data:
            path.with_name("seeds.json").write_text(data)
        assert lookup(path, "hello,", "regular", 6, "zh") is None


class Model:
    sample_rate = 16000

    def generate_with_prompt_cache_streaming(self, **options):
        yield torch.rand(1), None, None


def test_seed_continues_across_interleaved_clauses_and_restores_on_close(tmp_path):
    backend = VoxBackend(Model(), "cpu")
    path = archive(tmp_path)
    voice = {"mode": "reference", "ref_audio_feat": torch.zeros(1)}

    def first():
        return Continuation(path=path, language="zh")

    def play(text, link, prompt=voice):
        return list(backend.generate_linked(text, prompt, 6, link))[0].item()

    expected = torch.rand(2, generator=torch.Generator().manual_seed(919)).tolist()
    a, b = first(), first()
    before = torch.get_rng_state()
    assert play("hello,", a) == play("hello,", b) == expected[0]
    assert torch.equal(before, torch.get_rng_state())
    torch.rand(8)
    assert play("next", b) == play("next", a) == expected[1]
    before = torch.get_rng_state()
    chunks = backend.generate_linked("hello,", voice, 6, first())
    next(chunks)
    chunks.close()
    assert torch.equal(before, torch.get_rng_state())
    link = first()
    play("hello,", link)
    play("next", link, dict(voice, ref_audio_feat=torch.ones(1)))
    assert not torch.equal(before, torch.get_rng_state())


def test_duplicate_profiles_cannot_bypass_rejection(tmp_path):
    path = archive(tmp_path)
    config = path.with_name("seeds.json")
    entries = json.loads(config.read_text())
    entries.append(dict(entries[0], rejected=[], approved={"hello,": 931}))
    config.write_text(json.dumps(entries))
    assert lookup(path, "hello,", "regular", 6, "zh") is None


def test_failed_generation_restores_state_and_does_not_pin_next_clause(tmp_path):
    import pytest

    class Broken(Model):
        def generate_with_prompt_cache_streaming(self, **options):
            torch.rand(1)
            raise RuntimeError("failed")

    backend = VoxBackend(Broken(), "cpu")
    link = Continuation(path=archive(tmp_path), language="zh")
    voice = {"mode": "reference", "ref_audio_feat": torch.zeros(1)}
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="failed"):
        list(backend.generate_linked("hello,", voice, 6, link))
    assert torch.equal(before, torch.get_rng_state())
    assert link.rng is None
    backend.model = Model()
    list(backend.generate_linked("hello,", voice, 6, link))
    assert not torch.equal(before, torch.get_rng_state())


def test_same_size_seed_edit_with_equal_timestamp_takes_effect(tmp_path):
    import os

    path = archive(tmp_path)
    config = path.with_name("seeds.json")
    stamp = 1700000000
    os.utime(config, (stamp, stamp))
    assert lookup(path, "hello,", "regular", 6, "zh") == 919
    archive(tmp_path, approved={"hello,": 931})
    os.utime(config, (stamp, stamp))
    assert lookup(path, "hello,", "regular", 6, "zh") is None


def test_tempo_is_scoped_to_reviewed_seed_pair(tmp_path):
    path = archive(tmp_path, tempo={"919": .92})
    voice = {"mode": "reference", "ref_audio_feat": torch.zeros(1)}
    backend = VoxBackend(Model(), "cpu")
    link = Continuation(path=path, language="zh")
    list(backend.generate_linked("hello,", voice, 6, link))
    assert link.tempo == .92
    list(backend.generate_linked("second", voice, 6, link))
    assert link.tempo == .92
    for speed in (0, 2, True, "slow", None):
        archive(tmp_path, tempo={"919": speed})
        link = Continuation(path=path, language="zh")
        list(backend.generate_linked("hello,", voice, 6, link))
        assert link.tempo == 1.


def test_four_clauses_keep_seed_and_speed_without_leaking_state(tmp_path):
    backend = VoxBackend(Model(), "cpu")
    link = Continuation(path=archive(tmp_path, tempo={"919": .92}), language="zh")
    voice = {"mode": "reference", "ref_audio_feat": torch.zeros(1)}
    expected = torch.rand(4, generator=torch.Generator().manual_seed(919)).tolist()
    for text, sample in zip(("hello,", "second", "third", "fourth"), expected):
        before = torch.get_rng_state()
        assert list(backend.generate_linked(text, voice, 6, link))[0].item() == sample
        assert link.tempo == .92
        assert torch.equal(before, torch.get_rng_state())
