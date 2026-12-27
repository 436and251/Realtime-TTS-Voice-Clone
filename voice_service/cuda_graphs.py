"""Capture only the fixed-size steps of a serial, resident VoxCPM2 model."""

from contextlib import closing, ExitStack
import logging

log = logging.getLogger(__name__)


def fold_weights(vae):
    """VoxCPM2 uses legacy weight_norm hooks on its frozen VAE convolutions."""
    from torch.nn.utils import remove_weight_norm

    for layer in vae.modules():
        if hasattr(layer, "weight_g") and hasattr(layer, "weight_v"):
            remove_weight_norm(layer)


class Replay:
    """One static input/output set per module, owned by the inference worker."""

    def __init__(self, eager, inputs, output, graph):
        self.eager = eager
        self.inputs = inputs
        self.output = output
        self.graph = graph

    def __call__(self, *args, **kwargs):
        # Prefill has variable length. Never allocate graphs per prompt shape.
        if kwargs or len(args) != len(self.inputs) or any(
            a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
            for a, b in zip(args, self.inputs)
        ):
            return self.eager(*args, **kwargs)
        for target, source in zip(self.inputs, args):
            target.copy_(source)
        self.graph.replay()
        return self.output.clone()


def capture_step(fn, inputs, expected):
    import torch

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(*inputs)
        graph.capture_begin()
        try:
            output = fn(*inputs)
        finally:
            graph.capture_end()
        graph.replay()
        if not torch.equal(output, expected):
            raise RuntimeError("CUDA graph changed the warmup output")
    return Replay(fn, inputs, output, graph)


def _record(fn, samples, key):
    def observe(*args):
        result = fn(*args)
        # Keep the last decode step, after variable-length prefill.
        samples[key] = tuple(x.clone() for x in args), result.clone()
        return result

    return observe


def _solver_wrapper(solver, run):
    def solve(x, t_span, mu, cond, cfg_value=1., use_cfg_zero_star=True):
        if len(t_span) == 7 and cfg_value == 2. and use_cfg_zero_star:
            return run(x, t_span, mu, cond)
        return solver(x, t_span, mu, cond, cfg_value, use_cfg_zero_star)

    return solve


def accelerate(backend, capture=capture_step):
    """Install the core graphs together, with optional six-step solver replay."""
    model = backend.model
    samples = {}
    try:
        targets = (
            (model.base_lm, "forward_step"),
            (model.residual_lm, "forward_step"),
            (model.feat_encoder, "forward"),
            (model.feat_decoder.estimator, "forward"),
        )
        with ExitStack() as restore:
            decoder = model.feat_decoder
            solver = getattr(decoder, "solve_euler", None)
            if solver is not None:
                # Keep noise generation outside capture. Only the six fixed
                # solver steps share a graph, with fresh tensors each call.
                def six_steps(x, t_span, mu, cond):
                    return solver(x, t_span, mu, cond, 2., True)

                restore.callback(setattr, decoder, "solve_euler", solver)
                decoder.solve_euler = _solver_wrapper(solver, _record(six_steps, samples, "solve"))
            for index, (module, name) in enumerate(targets):
                fn = getattr(module, name)
                restore.callback(setattr, module, name, fn)
                setattr(module, name, _record(fn, samples, index))
            with closing(backend.generate("你好。", None, 6, True)) as chunks:
                next(chunks)
                next(chunks)
        replacements = [
            capture(getattr(module, name), *samples[index])
            for index, (module, name) in enumerate(targets)
        ]
    except (AttributeError, KeyError, RuntimeError, StopIteration, TypeError):
        log.warning("CUDA graph warmup failed, using eager inference", exc_info=True)
        return False

    if "solve" in samples:
        try:
            replay = capture(six_steps, *samples["solve"])
            decoder.solve_euler = _solver_wrapper(solver, replay)
        except (RuntimeError, TypeError):
            log.warning("Using individual estimator graphs", exc_info=True)
    for (module, name), replay in zip(targets, replacements):
        setattr(module, name, replay)
    return True
