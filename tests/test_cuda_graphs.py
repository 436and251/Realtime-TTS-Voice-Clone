from types import SimpleNamespace

import pytest
import torch

from voice_service.backend import VoxBackend
from voice_service.cuda_graphs import Replay, accelerate


def test_replay_refreshes_inputs_preserves_outputs_and_falls_back():
    x = torch.tensor([2.])
    output = x.square()
    calls = []

    def replay():
        calls.append(True)
        output.copy_(x.square())

    run = Replay(torch.square, (x,), output, SimpleNamespace(replay=replay))
    first = run(torch.tensor([3.]))
    assert run(torch.tensor([4.])).item() == 16
    assert first.item() == 9
    assert run(torch.tensor([1., 2.])).tolist() == [1, 4]
    assert run(torch.tensor([5.], dtype=torch.float64)).dtype == torch.float64
    assert run(input=torch.tensor([6.])).item() == 36
    assert len(calls) == 2


class Model:
    sample_rate = 48000

    def __init__(self):
        self.base_lm = SimpleNamespace(forward_step=torch.add)
        self.residual_lm = SimpleNamespace(forward_step=torch.add)
        self.feat_encoder = SimpleNamespace(forward=torch.square)
        self.feat_decoder = SimpleNamespace(estimator=SimpleNamespace(forward=torch.square))
        self.closed = False

    def generate_with_prompt_cache_streaming(self, **options):
        assert options['inference_timesteps'] == 6
        x = torch.ones(1)
        try:
            for i in range(6):
                result = self.feat_decoder.estimator.forward(x)
                self.feat_encoder.forward(result)
                self.base_lm.forward_step(x, x)
                self.residual_lm.forward_step(x, x)
                yield result, None, None
        finally:
            self.closed = True


@pytest.mark.parametrize('fail', [False, True])
def test_startup_capture_is_atomic_and_closes_warmup(fail):
    model = Model()
    recorded = []

    def capture(fn, inputs, expected):
        recorded.append(expected.item())
        if fail and len(recorded) == 2:
            raise RuntimeError('capture unsupported')
        return lambda *args: fn(*args)

    assert accelerate(VoxBackend(model, 'cuda:0'), capture) is not fail
    assert model.closed
    assert (model.base_lm.forward_step is torch.add) is fail
    assert (model.feat_encoder.forward is torch.square) is fail
    if not fail:
        assert sorted(recorded) == [1, 1, 2, 2]


@pytest.mark.parametrize('device,enabled', [('cpu', True), ('mps', True), ('cuda:0', False)])
def test_no_capture_on_other_devices_or_opt_out(monkeypatch, device, enabled):
    backend = VoxBackend(Model(), device)
    monkeypatch.setattr(VoxBackend, 'load', lambda *args: backend)
    assert VoxBackend.resident(device, 8, enabled) is backend
    assert not backend.model.closed


def test_server_graph_opt_out():
    import server
    assert server.parse_args([]).cuda_graphs
    assert not server.parse_args(['--no-cuda-graphs']).cuda_graphs


def test_inference_weight_norm_is_folded_once_without_changing_audio():
    from voice_service.cuda_graphs import fold_weights

    with pytest.warns(FutureWarning, match="weight_norm"):
        conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(2, 3, 3))
    decoder = torch.nn.Sequential(conv, torch.nn.Identity()).eval()
    signal = torch.randn(1, 2, 10)
    with torch.inference_mode():
        expected = decoder(signal)
        fold_weights(decoder)
        fold_weights(decoder)
        assert not hasattr(conv, "weight_g")
        assert torch.equal(decoder(signal), expected)


def test_capture_mismatch_never_installs_graph(monkeypatch):
    from contextlib import nullcontext
    from voice_service.cuda_graphs import capture_step

    stream = SimpleNamespace(wait_stream=lambda other: None)
    graph = SimpleNamespace(capture_begin=lambda: None, capture_end=lambda: None, replay=lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    with pytest.raises(RuntimeError, match="warmup output"):
        capture_step(torch.square, (torch.ones(1),), torch.zeros(1))


def test_missing_model_hooks_use_eager_inference():
    backend = VoxBackend(SimpleNamespace(sample_rate=48000), "cuda:0")
    assert not accelerate(backend)
