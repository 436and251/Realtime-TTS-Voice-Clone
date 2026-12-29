"""Backend contract. Only this adapter needs to know the VoxCPM tensor API."""

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
from typing import Protocol
from weakref import ref

import numpy as np

from .devices import available_devices, select_device
from .seeds import seeded

MAX_CONTEXT_PATCHES = 48


class InferenceBackend(Protocol):
    device: str
    rate: int

    def prepare(self, path: Path, transcript: str | None) -> object: ...

    def generate(self, text: str, voice: object, steps: int,
                 streaming: bool) -> Iterator[np.ndarray]: ...


@dataclass
class Continuation:
    """Per-reply sampling state and single-use acoustic context."""
    text: str = ""
    source: ref | None = None
    features: object = None
    path: Path | None = None
    language: str = "auto"
    tempo: float = 1.0
    rng: tuple | None = None
    started: bool = False


class VoxBackend:
    def __init__(self, model, device, *, cpu_optimizations=True,
                 dit_preconvert=True, performance_cores=False):
        self.model = model
        self.device = device
        self.rate = model.sample_rate
        self.cuda_graphs = False
        self.cpu_optimizer = None
        self.affinity = None
        if device == "cpu" and cpu_optimizations:
            from .cpu_inference import install

            self.cpu_optimizer = install(model, dit_preconvert=dit_preconvert)
            if performance_cores:
                import torch
                from .cpu_affinity import activate

                self.affinity = activate(torch.get_num_threads())

    def close(self):
        if self.affinity is not None:
            self.affinity.close()
            self.affinity = None

    @classmethod
    def load(cls, requested="auto", threads=8, cpu_optimizations=True, *,
             dit_preconvert=True, performance_cores=False):
        # librosa imports Numba on the first prompt. On Windows its write probe
        # can retry for minutes inside a read-only virtual environment.
        if sys.platform == "win32" and not os.environ.get("NUMBA_CACHE_DIR"):
            os.environ["NUMBA_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "voice-maker-numba")
        import torch
        from voxcpm import VoxCPM

        device = select_device(requested, available_devices(torch))
        if device == "cpu":
            torch.set_num_threads(min(threads, torch.get_num_threads()))
        folder = Path(__file__).resolve().parents[1] / "pretrained_models" / "VoxCPM2"
        required = ("model.safetensors", "audiovae.pth", "config.json",
                    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
        if not all((folder / name).is_file() for name in required):
            from modelscope import snapshot_download
            snapshot_download("OpenBMB/VoxCPM2", local_dir=str(folder))
        model = VoxCPM.from_pretrained(
            str(folder), device=device, optimize=False, load_denoiser=False
        )
        return cls(model.tts_model, device, cpu_optimizations=cpu_optimizations,
                   dit_preconvert=dit_preconvert, performance_cores=performance_cores)

    @classmethod
    def resident(cls, requested, threads, cuda_graphs=True, cpu_optimizations=True, **cpu_options):
        backend = cls.load(requested, threads, cpu_optimizations, **cpu_options)
        if cuda_graphs and backend.device.startswith("cuda:"):
            import torch
            from .cuda_graphs import accelerate, fold_weights

            with torch.cuda.device(backend.device), torch.inference_mode():
                fold_weights(backend.model.audio_vae)
                torch.cuda.empty_cache()
                backend.cuda_graphs = accelerate(backend)
                torch.cuda.empty_cache()
        return backend

    def prepare(self, path, transcript):
        options = {"reference_wav_path": str(path)}
        if transcript:
            options.update(prompt_wav_path=str(path), prompt_text=transcript)
        return self.model.build_prompt_cache(**options)

    def generate_linked(self, text, voice, steps, link):
        first = not link.started
        with seeded(link, voice, text, steps, self.device):
            if first or link.source is not None:
                yield from self._clauses(text, voice, steps, link)
            else:
                yield from self.generate(text, voice, steps, True)

    def _clauses(self, text, voice, steps, link):
        # Do not turn reference-only cloning into continuation. It can carry
        # accidental accents or singing from one clause to the next.
        if (not voice or voice.get("mode") != "ref_continuation"
                or not hasattr(self.model, "merge_prompt_cache")):
            yield from self.generate(text, voice, steps, True)
            return
        source = voice["audio_feat"]
        if link.source is not None:
            if link.source() is source:
                voice = self.model.merge_prompt_cache(
                    voice, link.text, link.features.to(source)
                )
            # The first clause conditions only its immediate continuation.
            link.source = link.features = None
            yield from self.generate(text, voice, steps, True)
            return

        import torch

        patches = []
        last_active = 0
        with closing(self.generate(text, voice, steps, True, patches=patches)) as audio:
            for samples in audio:
                # Skip pure trailing padding in the context only, never in playback.
                if patches and samples.size and np.mean(samples * samples) >= (8 / 32768) ** 2:
                    last_active = len(patches)
                yield samples
        if patches and last_active:
            # A client may pause indefinitely before sending the second clause.
            link.features = torch.cat(patches[:last_active], dim=1).squeeze(0).cpu()
            link.source = ref(source)
            link.text = text

    def generate(self, text, voice, steps, streaming, *, patches=None):
        options = dict(target_text=text, prompt_cache=voice, inference_timesteps=steps)
        if streaming:
            chunks = self.model.generate_with_prompt_cache_streaming(**options)
            # Closing early also releases the stateful VAE decoder on cancellation.
            with closing(chunks):
                for audio, _, history in chunks:
                    # The sliding window also contains the reference and older patches.
                    if patches is not None:
                        if (not isinstance(history, (list, tuple)) or not history
                                or len(patches) >= MAX_CONTEXT_PATCHES):
                            patches.clear()
                            patches = None
                        else:
                            patches.append(history[-1])
                    yield audio.float().reshape(-1).numpy()
        else:
            audio, _, _ = self.model.generate_with_prompt_cache(
                **options, retry_badcase=True, max_len=4096
            )
            yield audio.float().reshape(-1).numpy()
