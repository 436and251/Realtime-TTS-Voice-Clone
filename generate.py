"""使用 VoxCPM2 一次性生成 WAV，支持自动、普通和极致克隆。"""

import argparse
from pathlib import Path
from time import perf_counter

from voice_service.backend import VoxBackend
from voice_service.gate import SpeechGate
from voice_service.voices import resolve_transcript


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default="(年轻女性，声音温柔甜美)大家好，这里是suis的电台时间.")
    parser.add_argument("-o", "--output", type=Path, default=Path("demo.wav"))
    parser.add_argument("--steps", type=int, default=6, help="推理步数，增加步数会更慢")
    parser.add_argument("--mode", choices=("auto", "regular", "ultimate"), default="auto")
    parser.add_argument("--prompt", type=Path, help="参考 WAV，极致克隆需要同名 UTF-8 文本 .txt")
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda、cuda:N 或 mps")
    parser.add_argument("--language", default="auto", help="非自然语言输入的提示语种，例如 zh、ja、en")
    parser.add_argument("--no-cpu-optimizations", dest="cpu_optimizations", action="store_false",
                        help="关闭 CPU 特征缓存和部分 FP32 计算")
    args = parser.parse_args(argv)
    if not args.text.strip() or args.steps < 1:
        parser.error("请输入非空文本和正整数步数")
    if args.prompt:
        if not args.prompt.is_file():
            parser.error("找不到参考音频")
        if args.output.resolve() in (args.prompt.resolve(), args.prompt.with_suffix(".txt").resolve()):
            parser.error("输出路径不能覆盖参考文件")
    try:
        gate = SpeechGate.check(args.text, args.language)
        if gate.rejected:
            args.text = gate.spoken(args.text)
            print("输入未通过自然语言检查，将合成提示语")
        args.transcript = resolve_transcript(args.mode, args.prompt, args.text.strip())
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    import soundfile as sf

    args = parse_args()
    try:
        backend = VoxBackend.load(args.device, cpu_optimizations=args.cpu_optimizations)
        print(f"推理设备 {backend.device}")
        start = perf_counter()
        voice = None
        if args.prompt:
            mode = "ultimate" if args.transcript else "regular"
            print(f"{args.mode} → {mode}")
            voice = backend.prepare(args.prompt, args.transcript)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        samples, = backend.generate(args.text.strip(), voice, args.steps, streaming=False)
        sf.write(args.output, samples, backend.rate, format="WAV")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"已保存 {args.output.resolve()}，时长 {len(samples)/backend.rate:.2f} 秒，"
          f"采样率 {backend.rate} Hz，合成耗时 {perf_counter()-start:.1f} 秒")


if __name__ == "__main__":
    main()
