"""Detect usable PyTorch devices without initializing a model."""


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
