import torch

from test_cuda_graphs import Model
from voice_service.backend import VoxBackend
from voice_service.cuda_graphs import accelerate


class SolverModel(Model):
    def __init__(self):
        super().__init__()
        self.feat_decoder.solve_euler = self.solve
        self.eager_steps = 0

    def solve(self, x, t_span, mu, cond, cfg_value=1., use_cfg_zero_star=True):
        self.eager_steps += 1
        return self.feat_decoder.estimator.forward(x) + mu * cfg_value + cond

    def generate_with_prompt_cache_streaming(self, **options):
        for x, _, _ in super().generate_with_prompt_cache_streaming(**options):
            yield self.feat_decoder.solve_euler(
                x=x, t_span=torch.arange(7), mu=x, cond=x, cfg_value=2., use_cfg_zero_star=True
            ), None, None


def test_solver_reuses_graph_but_refreshes_noise_and_preserves_other_steps():
    model = SolverModel()

    def capture(fn, inputs, expected):
        if len(inputs) == 4:
            return lambda x, t_span, mu, cond: x.square() + mu * 2 + cond
        return fn

    assert accelerate(VoxBackend(model, "cuda:0"), capture)
    model.eager_steps = 0
    args = dict(x=torch.tensor([3.]), t_span=torch.arange(7), mu=torch.ones(1), cond=torch.ones(1),
                cfg_value=2., use_cfg_zero_star=True)
    solve = model.feat_decoder.solve_euler
    assert solve(**args).item() == 12
    assert solve(**dict(args, x=torch.tensor([4.]))).item() == 19
    assert model.eager_steps == 0
    assert solve(**dict(args, cfg_value=4.)).item() == 14
    assert solve(**dict(args, use_cfg_zero_star=False)).item() == 12
    assert solve(**dict(args, t_span=torch.arange(16))).item() == 12
    assert model.eager_steps == 3


def test_failed_solver_capture_keeps_working_estimator_graph():
    model = SolverModel()

    def capture(fn, inputs, expected):
        if len(inputs) == 4:
            raise RuntimeError("unsupported")
        return fn

    assert accelerate(VoxBackend(model, "cuda:0"), capture)
    assert model.feat_decoder.solve_euler == model.solve
