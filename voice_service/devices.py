"""Detect usable PyTorch devices without initializing a model."""


def add_cpu_options(parser):
    parser.add_argument("--no-cpu-optimizations", dest="cpu_optimizations", action="store_false",
                        help="关闭全部 CPU 优化，包括性能核调度")
    parser.add_argument("--no-dit-preconvert", dest="dit_preconvert", action="store_false",
                        help="关闭 CPU DiT 权重预转换，保留动态 FP32 计算")
    parser.add_argument("--performance-cores", action="store_true",
                        help="仅在支持的 Windows 混合架构 CPU 上限制推理线程到性能核")


def available_devices(torch=None):
    if torch is None:
        import torch
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.extend(f"cuda:{i}" for i in range(torch.cuda.device_count()))
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def select_device(requested, devices):
    if requested == "auto":
        return next(d for d in ("cuda:0", "mps", "cpu") if d in devices)
    device = "cuda:0" if requested == "cuda" else requested
    if device not in devices:
        raise ValueError(f"设备 {requested} 不可用，可选设备 {', '.join(devices)}")
    return device
