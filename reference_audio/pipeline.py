"""Prepare one voice reference, keeping work files out of the speaker directory."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import soundfile as sf

from .config import SegmentConfig
from .models import ClipSpec
from .segmenter import build_clips, pause_clips
from .separator import separate_vocals
from .sources import acquire_source
from .transcriber import compute_options, transcribe


def select_clip(words, duration, min_confidence):
    cfg = SegmentConfig()
    candidates = []
    # Prefer a complete phrase between pauses over a cut forced by target_max.
    for builder in (pause_clips, build_clips):
        for clip in builder(words, cfg):
            clip.end = min(duration, clip.end)
            if (cfg.hard_min <= clip.duration <= cfg.hard_max
                    and len(clip.text.strip()) >= 2 and clip.confidence >= min_confidence):
                candidates.append((clip, builder is pause_clips))
    if not candidates:
        raise ValueError("没有符合 3–12 秒和置信度要求的人声，请换一段清晰的独白或调整时间范围")

    def rank(candidate):
        clip, natural = candidate
        return (cfg.target_min <= clip.duration <= cfg.target_max,
                natural,
                clip.text.endswith(("。", "？", "！", ".", "?", "!")),
                clip.confidence, -abs(clip.duration - 5))

    return max(candidates, key=rank)[0]


def convert(source, output, rate, channels, start=0, end=None):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(source)]
    if end is not None:
        cmd += ["-t", str(end - start)]
    cmd += ["-vn", "-map", "0:a:0", "-ar", str(rate), "-ac", str(channels),
            "-sample_fmt", "s16", str(output)]
    subprocess.run(cmd, check=True)


def extract_reference(source: str, destination: Path, *, language="auto", start=0,
                      end=None, skip_separation=False, asr_model="small",
                      min_confidence=0.5, separator_device="cpu", asr_device="cpu") -> ClipSpec:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"{destination} 已存在，请使用新的 --speaker 名称")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("找不到 ffmpeg，请按 README 配置共享的 FFmpeg")
    compute_options(asr_device)
    if not skip_separation:
        import torch
        from voice_service.devices import available_devices, select_device
        devices = [d for d in available_devices(torch) if d != "mps"]
        separator_device = select_device(separator_device, devices)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the same volume so the final rename publishes all three files together.
    with TemporaryDirectory(dir=destination.parent, prefix=".extract-") as tmp:
        work = Path(tmp)
        result = work / "result"
        result.mkdir()
        acquired = acquire_source(source, work)
        vocals = result / "vocals.flac"
        if skip_separation:
            convert(acquired.path, vocals, 44100, 2, start, end)
        else:
            if separator_device == "cpu":
                torch.set_num_threads(min(8, torch.get_num_threads()))
            audio = work / "input.wav"
            convert(acquired.path, audio, 44100, 2, start, end)
            print(f"正在用 Demucs 分离人声（{separator_device}）", flush=True)
            separated = separate_vocals(audio, work / "stems", device=separator_device)
            separated.rename(vocals)

        mono = work / "mono.wav"
        convert(vocals, mono, 16000, 1)
        print(f"正在用 faster-whisper 转写并选择短句（{asr_device}）", flush=True)
        audio, rate = sf.read(mono, dtype="float32")
        words = transcribe(audio, model_name=asr_model, language=language, device=asr_device)
        clip = select_clip(words, len(audio) / rate, min_confidence)
        samples = audio[round(clip.start * rate):round(clip.end * rate)]
        if not samples.any():
            raise ValueError("选中的片段为静音，请重新选择时间范围")
        sf.write(result / "prompt.wav", samples, rate, subtype="PCM_16")
        (result / "prompt.txt").write_text(clip.text + "\n", encoding="utf-8")
        result.rename(destination)
    return clip
