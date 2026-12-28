import pytest
import torch
from torch import nn
from torch.nn import functional as F

import generate
import server
from voice_service.backend import VoxBackend


class TinyModel(nn.Module):
    sample_rate = 48000

    def __init__(self):
        super().__init__()
        self.feat_encoder = nn.Linear(4, 4, dtype=torch.bfloat16)
        self.proj = nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
        self.eval()


@pytest.mark.parametrize("device,enabled", [
    ("cuda:0", True), ("cuda:1", True), ("mps", True), ("cpu", False)
])
def test_non_cpu_and_opt_out_are_untouched(device, enabled):
    model = TinyModel()
    backend = VoxBackend(model, device, cpu_optimizations=enabled)
    assert backend.cpu_optimizer is None
    assert not hasattr(model, "_feat_encoder_raw")
    assert model.proj.forward.__func__ is nn.Linear.forward


def test_partial_fp32_is_local_and_prefill_keeps_original_precision(monkeypatch):
    model = TinyModel()
    other = TinyModel()
    original = F.linear
    calls = []

    def record(x, weight, bias=None):
        calls.append((x.dtype, weight.dtype, None if bias is None else bias.dtype))
        return original(x, weight, bias)

    monkeypatch.setattr(F, "linear", record)
    backend = VoxBackend(model, "cpu")
    assert backend.cpu_optimizer and F.linear is record
    x = torch.randn(1, 3, 4, dtype=torch.bfloat16)
    bf, fp = torch.bfloat16, torch.float32
    with torch.inference_mode():
        model._feat_encoder_raw(x)
        y = model.feat_encoder(x)
        z = model.proj(x)
        model.proj(x[:, :1])
        other.proj(x)
    assert calls == [(bf, bf, bf), (fp, fp, fp), (fp, fp, None),
                     (bf, bf, None), (bf, bf, None)]
    assert y.dtype == z.dtype == bf
    assert torch.equal(z, original(x.float(), model.proj.weight.float()).bfloat16())
    assert model.proj.weight.dtype == bf


def test_exact_prefill_snapshot_is_bounded_and_model_local():
    model = TinyModel()
    backend = VoxBackend(model, "cpu")
    opt = backend.cpu_optimizer
    opt.capacity = 2
    encode = model._feat_encoder_raw
    x = torch.zeros(1, 3, 4, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = encode(x)
        x.add_(1)
        changed = encode(x)
        assert not torch.equal(expected, changed)
        assert encode(x - 1) is expected
        assert encode(x.reshape(3, 4)).shape == (3, 4)
        assert encode(x) is not changed
    assert opt.info() == {"hits": 1, "misses": 4, "size": 2, "capacity": 2}
    second = VoxBackend(TinyModel(), "cpu")
    assert second.cpu_optimizer.info()["size"] == 0


def test_prefill_bypasses_large_inputs_and_recovers_from_encoder_failure():
    model = TinyModel()
    backend = VoxBackend(model, "cpu")
    backend.cpu_optimizer.max_entry_bytes = 1
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    with torch.inference_mode():
        assert torch.equal(model._feat_encoder_raw(x), F.linear(
            x, model.feat_encoder.weight, model.feat_encoder.bias))
        assert backend.cpu_optimizer.info()["size"] == 0
        with pytest.raises(RuntimeError):
            model._feat_encoder_raw(x[:, :2])
        assert model.proj(x).dtype == x.dtype


def test_incompatible_models_are_not_modified():
    model = TinyModel().float()
    assert VoxBackend(model, "cpu").cpu_optimizer is None
    assert not hasattr(model, "_feat_encoder_raw")
    model = TinyModel()
    model._feat_encoder_raw = model.feat_encoder
    assert VoxBackend(model, "cpu").cpu_optimizer is None
    assert model._feat_encoder_raw is model.feat_encoder


def test_flags_on_both_entry_points():
    for cli in (generate, server):
        assert cli.parse_args([]).cpu_optimizations
        assert not cli.parse_args(["--no-cpu-optimizations"]).cpu_optimizations


def test_status_exposes_cpu_cache(tmp_path):
    from fastapi.testclient import TestClient
    from voice_service.api import create_app

    backend = VoxBackend(TinyModel(), "cpu")
    app = create_app(lambda: backend, tmp_path)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        status = client.get("/v1/status").json()
        assert status["cpu_optimizations"] and not status["cuda_graphs"]
        assert status["feature_cache"] == backend.cpu_optimizer.info()
        assert status["cpu_fp32"]


def test_failing_promoted_operator_retries_original_only_on_this_model(monkeypatch):
    model = TinyModel()
    backend = VoxBackend(model, "cpu")
    original = F.linear
    attempts = []

    def unsupported(x, weight, bias=None):
        attempts.append(x.dtype)
        if x.dtype == torch.float32:
            raise RuntimeError("unsupported kernel")
        return original(x, weight, bias)

    monkeypatch.setattr(F, "linear", unsupported)
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = original(x, model.proj.weight)
        for _ in range(2):
            assert torch.equal(model.proj(x), expected)
    assert attempts == [torch.float32, torch.bfloat16, torch.bfloat16]
    assert not backend.cpu_optimizer.promote
    assert VoxBackend(TinyModel(), "cpu").cpu_optimizer.promote


def test_cold_and_warm_prefill_share_compact_layout():
    class StridedEncoder(nn.Module):
        def forward(self, x):
            return x[:, 0, :]

    model = TinyModel()
    model.feat_encoder = StridedEncoder().eval()
    VoxBackend(model, "cpu")
    x = torch.randn(6, 5, 4, dtype=torch.bfloat16)
    with torch.inference_mode():
        cold = model._feat_encoder_raw(x)
        warm = model._feat_encoder_raw(x.clone())
    assert cold.is_contiguous() and cold is warm
    assert torch.equal(cold, x[:, 0, :])
    assert cold.untyped_storage().nbytes() == cold.nbytes


def test_cuda_resident_still_captures_graphs(monkeypatch):
    from contextlib import nullcontext
    from voice_service import cuda_graphs

    model = TinyModel()
    model.audio_vae = nn.Identity()
    calls = []

    def load(requested, threads, enabled):
        return VoxBackend(model, "cuda:1", cpu_optimizations=enabled)

    monkeypatch.setattr(VoxBackend, "load", load)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(cuda_graphs, "fold_weights", calls.append)
    monkeypatch.setattr(cuda_graphs, "accelerate", lambda backend: backend.model is model)
    backend = VoxBackend.resident("auto", 8)
    assert calls == [model.audio_vae]
    assert backend.cuda_graphs and backend.cpu_optimizer is None
    assert model.proj.forward.__func__ is nn.Linear.forward
