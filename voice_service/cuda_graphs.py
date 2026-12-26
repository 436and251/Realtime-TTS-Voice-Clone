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


def accelerate(backend, capture=capture_step):
    """Prepare all four operations before installing any graph on the model."""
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

    for (module, name), replay in zip(targets, replacements):
        setattr(module, name, replay)
    return True
