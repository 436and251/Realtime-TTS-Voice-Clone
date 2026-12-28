import numpy as np
import pytest
import soundfile as sf

import extract
from reference_audio import pipeline
from reference_audio.models import WordStamp

RATE = 16000


def speech():
    time = np.arange(4 * RATE) / RATE
    noise = np.random.default_rng(42).normal(0, 0.002, time.size)
    voice = 0.3 * np.sin(2 * np.pi * 230 * time) * (time % 1 < 0.7)
    return voice + noise + 0.01


def test_combined_filter_reduces_offset_and_noise_while_preserving_voiced_frames():
    from reference_audio.denoise import denoise_prompt

    original = speech()
    before = original.copy()
    clean = denoise_prompt(original, RATE)
    assert np.array_equal(original, before)
    assert clean.shape == original.shape
    assert abs(clean.mean()) < 0.0001
    gap = slice(int(.8 * RATE), int(.95 * RATE))
    assert clean[gap].std() < original[gap].std() * 0.5
    voiced = slice(2000, 8000)
    assert np.corrcoef(clean[voiced], original[voiced])[0, 1] > 0.999
    assert clean[voiced].std() == pytest.approx(original[voiced].std(), rel=.01)


def test_no_pause_does_not_treat_speech_as_noise():
    from reference_audio.denoise import denoise_prompt

    time = np.arange(RATE * 3 + 17) / RATE
    x = np.sin(2 * np.pi * 250 * time) * 0.5
    y = denoise_prompt(x, RATE)
    assert len(y) == len(x)
    np.testing.assert_allclose(y[2000:-2000], x[2000:-2000], atol=0.001)


@pytest.mark.parametrize("windows", [[(2, 1)], [(-1, 1)], [(0, 6)], [(0, float("nan"))]])
def test_invalid_noise_intervals(windows):
    from reference_audio.denoise import denoise_prompt

    with pytest.raises(ValueError):
        denoise_prompt(speech(), RATE, windows)


def test_reject_unusable_input_and_prevent_clipping():
    from reference_audio.denoise import denoise_prompt

    for bad in [np.zeros(RATE), np.full(RATE, np.nan), np.ones((RATE, 2)), np.ones(10)]:
        with pytest.raises(ValueError):
            denoise_prompt(bad, RATE)
    with pytest.raises(ValueError):
        denoise_prompt(speech(), 8000)
    assert np.max(np.abs(denoise_prompt(speech() * 4, RATE))) < 1


def test_template_copy_preserves_source_and_transcript(tmp_path):
    from reference_audio.denoise import denoise_prompt

    src = tmp_path / "old"
    src.mkdir()
    sf.write(src / "prompt.wav", speech(), RATE)
    (src / "prompt.txt").write_bytes(b"hello\r\n")
    (src / "vocals.flac").write_bytes(b"original")
    (src / "seeds.json").write_text("[]")
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    dest = tmp_path / "new"
    windows = [(.78, .93), (1.78, 1.93)]
    pipeline.denoise_template(src, dest, windows)
    assert {p.name for p in dest.iterdir()} == {"prompt.wav", "prompt.txt", "vocals.flac"}
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before
    for name in ("vocals.flac", "prompt.txt"):
        assert (dest / name).read_bytes() == before[name]
    y, rate = sf.read(dest / "prompt.wav")
    assert rate == RATE
    expected = denoise_prompt(sf.read(src / "prompt.wav")[0], RATE, windows)
    np.testing.assert_allclose(y, expected, atol=1 / 32768)
    with pytest.raises(FileExistsError):
        pipeline.denoise_template(src, src)
    with pytest.raises(ValueError):
        pipeline.denoise_template(src, tmp_path / "bad", [(5, 7)])
    assert set(tmp_path.iterdir()) == {src, dest}


def test_denoise_enabled_by_default_and_can_be_bypassed(tmp_path, monkeypatch):
    source = tmp_path / "source.wav"
    sf.write(source, speech(), RATE)
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **kw: [WordStamp(0, 4, "hello")])
    for skip in [False, True]:
        pipeline.extract_reference(str(source), tmp_path / str(skip),
                                   skip_separation=True, skip_denoise=skip)
    for file in ["prompt.txt", "vocals.flac"]:
        assert (tmp_path / "True" / file).read_bytes() == (tmp_path / "False" / file).read_bytes()
    raw, _ = sf.read(tmp_path / "True" / "prompt.wav")
    clean, _ = sf.read(tmp_path / "False" / "prompt.wav")
    assert abs(raw.mean()) > 0.005 and abs(clean.mean()) < 0.0002


def test_cli_options():
    args = ["input", "--speaker", "demo"]
    assert not extract.parse_args(args).skip_denoise
    assert extract.parse_args(args + ["--skip-denoise"]).skip_denoise
    copy = extract.parse_args(args + ["--from-template", "--noise-window", "0.1", "0.2"])
    assert copy.noise_window == [[.1, .2]]
    with pytest.raises(SystemExit):
        extract.parse_args(args + ["--from-template", "--skip-denoise"])
    with pytest.raises(SystemExit):
        extract.parse_args(args + ["--noise-window", "0", "1"])
