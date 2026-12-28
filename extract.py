"""从 URL 或本地音视频提取 VoxCPM2 参考人声。"""

import argparse
import math
from pathlib import Path
import subprocess

from reference_audio.pipeline import denoise_template, extract_reference
from voice_service.voices import valid_voice_name


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="本地文件路径、视频链接或已有模板目录")
    parser.add_argument("--speaker", required=True, help="references 下的新目录名")
    parser.add_argument("--language", default="auto", help="原音频语言，如 ja、zh、en，默认自动识别")
    parser.add_argument("--start", type=float, default=0, help="开始秒数")
    parser.add_argument("--end", type=float, help="结束秒数，默认到末尾")
    parser.add_argument("--skip-separation", action="store_true", help="已有纯人声，跳过 Demucs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-denoise", action="store_true", help="保留选段原音，跳过组合降噪")
    mode.add_argument("--from-template", action="store_true", help="为已有模板生成独立降噪副本")
    parser.add_argument("--noise-window", type=float, nargs=2, action="append",
                        metavar=("START", "END"), help="模板内低音量区间（秒），可重复指定")
    parser.add_argument("--asr-model", default="small", help="faster-whisper 模型名或本地路径")
    parser.add_argument("--min-confidence", type=float, default=0.5, help="最低平均词置信度，默认 0.5")
    parser.add_argument("--separator-device", default="cpu", help="Demucs 设备 cpu、cuda 或 cuda:N")
    parser.add_argument("--asr-device", default="cpu", help="Whisper 设备 cpu、cuda 或 cuda:N")
    args = parser.parse_args(argv)
    if args.noise_window and not args.from_template:
        parser.error("--noise-window 只能与 --from-template 一起使用")
    if args.from_template and (args.start or args.end is not None or args.skip_separation):
        parser.error("已有模板直接读取 prompt.wav，不支持重新截取或分离")
    if not valid_voice_name(args.speaker):
        parser.error("--speaker 只能是单个有效目录名")
    if not math.isfinite(args.start) or args.start < 0 or (
        args.end is not None and (not math.isfinite(args.end) or args.end <= args.start)
    ):
        parser.error("时间范围需要满足 0 ≤ start < end")
    if not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence 应在 0 到 1 之间")

    return args


def main():
    args = parse_args()
    destination = Path(__file__).resolve().parent / "references" / args.speaker
    try:
        if args.from_template:
            denoise_template(Path(args.source), destination, args.noise_window)
            print(f"降噪模板已保存到 {destination}")
            return
        clip = extract_reference(
            args.source, destination, language=args.language, start=args.start, end=args.end,
            skip_separation=args.skip_separation, asr_model=args.asr_model,
            min_confidence=args.min_confidence,
            separator_device=args.separator_device, asr_device=args.asr_device,
            skip_denoise=args.skip_denoise,
        )
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"提取失败：{exc}\n")
    print(f"已保存到 {destination}")
    print(f"原素材 {args.start + clip.start:.2f}–{args.start + clip.end:.2f} 秒，"
          f"置信度 {clip.confidence:.2f}，请校对转写：{clip.text}")


if __name__ == "__main__":
    main()
