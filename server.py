"""启动 Voice Maker 本地常驻服务。"""

import argparse
from functools import partial
import os
from pathlib import Path
import sys
import tempfile

from voice_service.api import create_app
from voice_service.backend import VoxBackend
from voice_service.config_cli import parse_config
from voice_service.devices import add_cpu_options
from voice_service.host import serve


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda、cuda:N 或 mps")
    parser.add_argument("--threads", type=positive, default=8, help="CPU 线程上限")
    parser.add_argument("--cache-size", type=positive, default=10, help="缓存的声音特征数量上限")
    parser.add_argument("--warm-voice", help="启动时预编码指定声音模板")
    parser.add_argument("--max-jobs", type=positive, default=8, help="正在运行与等待的请求总数上限")
    parser.add_argument("--port", type=positive, default=9880)
    parser.add_argument("--no-cuda-graphs", dest="cuda_graphs", action="store_false",
                        help="禁用 CUDA 图预热和重放")
    add_cpu_options(parser)
    parser.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)
    args = parse_config(parser, argv, server=True)
    if args.port > 65535:
        parser.error("端口不能超过 65535")
    return args


def main():
    args = parse_args()
    # librosa imports Numba on the first prompt. On Windows its write probe
    # can retry for minutes inside a read-only virtual environment.
    if sys.platform == "win32" and not os.environ.get("NUMBA_CACHE_DIR"):
        os.environ["NUMBA_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "voice-maker-numba")
    factory = partial(VoxBackend.resident, args.device, args.threads,
                      cuda_graphs=args.cuda_graphs, cpu_optimizations=args.cpu_optimizations,
                      dit_preconvert=args.dit_preconvert, performance_cores=args.performance_cores)
    app = create_app(factory, Path(__file__).resolve().parent / "references",
                     cache_size=args.cache_size, max_jobs=args.max_jobs, warm_voice=args.warm_voice)
    serve(app, args.port, args.managed)


if __name__ == "__main__":
    main()
