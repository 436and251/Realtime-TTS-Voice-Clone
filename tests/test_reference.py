import shutil

import numpy as np
import pytest
import soundfile as sf

from reference_audio import pipeline
from reference_audio.models import WordStamp


def test_prefers_pauses_without_punctuation():
    words = [WordStamp(0, 2, "previous"), WordStamp(2.5, 7, "new sentence"),
             WordStamp(7.6, 9, "another")]
    clip = pipeline.select_clip(words, 9, 0.5)
    assert clip.text == "new sentence"
    assert clip.start == pytest.approx(2.35)


def test_rejects_short_or_uncertain_audio():
    for words in ([], [WordStamp(0, 1, "short")], [WordStamp(0, 6, "uncertain", 0.2)]):
        with pytest.raises(ValueError):
            pipeline.select_clip(words, 6, 0.5)


def test_protects_existing_speaker(tmp_path):
    (tmp_path / "prompt.txt").write_text("original")
    with pytest.raises(FileExistsError):
        pipeline.extract_reference("missing.wav", tmp_path)
    assert (tmp_path / "prompt.txt").read_text() == "original"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_export_and_cleanup(tmp_path, monkeypatch):
    source = tmp_path / "input.wav"
    sf.write(source, np.sin(np.arange(16000 * 6) * 0.1), 16000)
    dest = tmp_path / "speaker"
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **kw: [])
    with pytest.raises(ValueError):
        pipeline.extract_reference(str(source), dest, skip_separation=True)
    assert list(tmp_path.iterdir()) == [source]
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **kw: [WordStamp(0, 5, "你好。")])
    pipeline.extract_reference(str(source), dest, skip_separation=True, start=1, end=6)
    assert set(tmp_path.iterdir()) == {source, dest}
    assert {p.name for p in dest.iterdir()} == {"prompt.wav", "prompt.txt", "vocals.flac"}
    assert (dest / "prompt.txt").read_text(encoding="utf8").strip() == "你好。"
    info = sf.info(dest / "prompt.wav")
    assert (info.samplerate, info.channels, info.duration) == (16000, 1, 5)
