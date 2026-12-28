from copy import deepcopy
from types import SimpleNamespace

import psutil
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import generate
import server
from voice_service.backend import VoxBackend


class Model(nn.Module):
    sample_rate = 48000

    def __init__(self):
        super().__init__()
        self.feat_encoder = nn.Linear(4, 4)
        self.feat_decoder = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 4, bias=False))
        self.bfloat16().eval()


@pytest.fixture(autouse=True)
def ample_memory(monkeypatch):
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * 2**30))


def test_only_dit_weights_promoted_with_exact_output():
    model = Model()
    other = deepcopy(model)
    expected = VoxBackend(other, "cpu", dit_preconvert=False)
    actual = VoxBackend(model, "cpu")
    assert actual.cpu_optimizer.dit_layers == 2
    assert expected.cpu_optimizer.dit_layers == 0
    assert model.feat_encoder.weight.dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in model.feat_decoder.parameters())
    assert all(p.dtype == torch.bfloat16 for p in other.parameters())
    ptr = model.feat_decoder[0].weight.data_ptr()
    with torch.inference_mode():
        for shape in [(2, 12, 4), (1, 4), (2, 4)]:
            x = torch.randn(shape, dtype=torch.bfloat16)
            assert torch.equal(model.feat_decoder(x), other.feat_decoder(x))
    assert model.feat_decoder[0].weight.data_ptr() == ptr


@pytest.mark.parametrize("device", ["cuda:0", "cuda:1", "mps", "cpu"])
def test_gpu_and_cpu_master_opt_out_skip_dit(device):
    model = Model()
    backend = VoxBackend(model, device, cpu_optimizations=device != "cpu",
                         dit_preconvert=True, performance_cores=True)
    assert backend.cpu_optimizer is None and backend.affinity is None
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert "forward" not in vars(model.feat_decoder[0])


def test_low_memory_leaves_dynamic_fp32_enabled(monkeypatch):
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=1))
    model = Model()
    backend = VoxBackend(model, "cpu")
    assert backend.cpu_optimizer.promote and backend.cpu_optimizer.dit_layers == 0
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def test_failed_conversion_never_leaves_partial_state(monkeypatch):
    model = Model()
    original = torch.Tensor.float

    def fail(self, *args, **kwargs):
        if self.shape == (4, 8):
            raise RuntimeError("allocation failed")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "float", fail)
    backend = VoxBackend(model, "cpu")
    assert backend.cpu_optimizer.dit_layers == 0
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def test_native_fallback_works_with_preconverted_weights(monkeypatch):
    model = Model()
    native = deepcopy(model)
    backend = VoxBackend(model, "cpu")
    linear = F.linear

    def fail(x, w, bias=None):
        if w.dtype == torch.float32:
            raise RuntimeError("kernel unavailable")
        return linear(x, w, bias)

    monkeypatch.setattr(F, "linear", fail)
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    with torch.inference_mode():
        assert torch.equal(model.feat_decoder(x), native.feat_decoder(x))
    assert not backend.cpu_optimizer.promote


@pytest.mark.parametrize("cli", [server, generate])
def test_cpu_toggles(cli):
    default = cli.parse_args([])
    assert default.dit_preconvert and not default.performance_cores
    opts = cli.parse_args(["--no-dit-preconvert", "--performance-cores"])
    assert not opts.dit_preconvert and opts.performance_cores


def test_service_status_and_release(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from voice_service import cpu_affinity
    from voice_service.api import create_app

    closed = []
    lease = SimpleNamespace(cpus=[0, 2], close=lambda: closed.append(True))
    monkeypatch.setattr(cpu_affinity, "activate", lambda count: lease)
    app = create_app(lambda: VoxBackend(Model(), "cpu", performance_cores=True), tmp_path)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        status = client.get("/v1/status").json()
        assert status["performance_cpus"] == [0, 2]
        assert status["dit_preconverted_layers"] == 2
        assert not status["cuda_graphs"]
    assert closed == [True]
