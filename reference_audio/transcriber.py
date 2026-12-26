"""Transcribe FFmpeg-normalized mono samples with CTranslate2."""

import re

from .models import WordStamp


def compute_options(device):
    if device == "cpu":
        return {"device": "cpu", "compute_type": "int8"}
    match = re.fullmatch(r"cuda(?::([0-9]+))?", device)
    if not match:
        raise ValueError("Whisper 仅支持 cpu、cuda 或 cuda:N")
    return {"device": "cuda", "device_index": int(match[1] or 0), "compute_type": "float16"}


def transcribe(samples, model_name="small", language="auto", device="cpu") -> list[WordStamp]:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, **compute_options(device))
    language = language.lower().split("-", 1)[0]
    segments, _ = model.transcribe(
        samples, language=None if language == "auto" else language, task="transcribe",
        beam_size=5, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True, condition_on_previous_text=False,
    )
    return [
        WordStamp(float(w.start), float(w.end), w.word, float(w.probability or 0))
        for segment in segments for w in segment.words or []
    ]
