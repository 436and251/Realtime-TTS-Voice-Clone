"""Instance-local CPU inference for the frozen VoxCPM2 model."""

from collections import OrderedDict
from functools import partial
import logging

import torch
from torch import nn
from torch.nn import functional as F


class CPUOptimizer:
    """The engine serializes all inference for this model on one worker."""

    capacity = 16
    max_entry_bytes = 1024 * 1024

    def __init__(self, encoder):
        self.encoder = encoder
        self.prefilling = False
        self.cache = OrderedDict()
        self.hits = self.misses = 0
        self.promote = True

    def info(self):
        return dict(hits=self.hits, misses=self.misses,
                    size=len(self.cache), capacity=self.capacity)

    def linear(self, layer, original, input):
        # Preserve single-row decoding and the original reference embedding.
        if (self.prefilling or not self.promote or input.dtype != torch.bfloat16
                or input.device.type != "cpu" or input.numel() <= input.size(-1)):
            return original(input)
        try:
            bias = layer.bias.float() if layer.bias is not None else None
            return F.linear(input.float(), layer.weight.float(), bias).bfloat16()
        except RuntimeError:
            # Do not retain a second copy of all model weights on low-memory PCs.
            self.promote = False
            logging.getLogger(__name__).warning(
                "CPU FP32 linear unavailable, reverting to native linear", exc_info=True
            )
            return original(input)

    def encode(self, features):
        self.prefilling = True
        try:
            return self.encoder(features)
        finally:
            self.prefilling = False

    def prefill(self, features):
        # Text length, reference, and continuation patches can all change the input.
        # Use exact bytes rather than a voice name or a digest alone.
        if (features.device.type != "cpu" or features.dtype != torch.bfloat16
                or features.nbytes > self.max_entry_bytes):
            return self.encode(features)
        data = features.detach().contiguous().view(torch.uint8).numpy().tobytes()
        key = (features.shape, features.stride(), data)
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]

        self.misses += 1
        result = self.encode(features)
        # The encoder returns a strided view of a larger batch. Use the same
        # compact layout on cold and warm calls, including oversized results.
        compact = result.detach().clone(memory_format=torch.contiguous_format)
        if len(data) + compact.nbytes <= self.max_entry_bytes:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.cache[key] = compact
        return compact


def install(model):
    """Leave unknown models and the compiled encoder hook alone."""
    if (not isinstance(model, nn.Module) or model.training
            or not isinstance(getattr(model, "feat_encoder", None), nn.Module)
            or hasattr(model, "_feat_encoder_raw")):
        return None
    layers = [layer for layer in model.modules()
              if type(layer) is nn.Linear and layer.weight.dtype == torch.bfloat16
              and layer.weight.device.type == "cpu" and "forward" not in vars(layer)]
    if not layers:
        return None

    optimizer = CPUOptimizer(model.feat_encoder)
    for layer in layers:
        layer.forward = partial(optimizer.linear, layer, layer.forward)
    # VoxCPM2 uses this hook only for full prompt encoding, not generated patches.
    model._feat_encoder_raw = optimizer.prefill
    return optimizer
