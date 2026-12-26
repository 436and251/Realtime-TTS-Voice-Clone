"""Backend contract. Only this adapter needs to know the VoxCPM tensor API."""

from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Protocol

import numpy as np

from .devices import available_devices, select_device


class InferenceBackend(Protocol):
    device: str
    rate: int

    def prepare(self, path: Path, transcript: str | None) -> object: ...

    def generate(self, text: str, voice: object, steps: int,
                 streaming: bool) -> Iterator[np.ndarray]: ...


class VoxBackend:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.rate = model.sample_rate
        self.cuda_graphs = False

    @classmethod
    def load(cls, requested="auto", threads=8):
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
        return cls(model.tts_model, device)

    @classmethod
    def resident(cls, requested, threads, cuda_graphs=True):
        backend = cls.load(requested, threads)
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

    def generate(self, text, voice, steps, streaming):
        options = dict(target_text=text, prompt_cache=voice, inference_timesteps=steps)
        if streaming:
            chunks = self.model.generate_with_prompt_cache_streaming(**options)
            # Closing early also releases the stateful VAE decoder on cancellation.
            with closing(chunks):
                for audio, _, _ in chunks:
                    yield audio.float().reshape(-1).numpy()
        else:
            audio, _, _ = self.model.generate_with_prompt_cache(
                **options, retry_badcase=True, max_len=4096
            )
            yield audio.float().reshape(-1).numpy()
