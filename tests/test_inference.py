import pytest


@pytest.mark.parametrize("devices,expected", [
    (["cpu"], "cpu"), (["mps", "cpu"], "mps"), (["cuda:0", "mps", "cpu"], "cuda:0"),
])
def test_auto_device_priority(devices, expected):
    from voice_service.devices import select_device
    assert select_device("auto", devices) == expected


def test_manual_devices_never_silently_fall_back():
    from voice_service.devices import select_device
    devices = ["cpu", "cuda:0", "cuda:1"]
    assert select_device("cuda", devices) == "cuda:0"
    assert select_device("cuda:1", devices) == "cuda:1"
    assert select_device("cpu", devices) == "cpu"
    for missing in ("cuda:2", "npu", "mps"):
        with pytest.raises(ValueError):
            select_device(missing, devices)


def test_hardware_probe():
    from types import SimpleNamespace
    from voice_service.devices import available_devices
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    assert available_devices(torch) == ["cpu", "cuda:0", "cuda:1", "mps"]


def test_mode_and_cache_invalidation(tmp_path):
    from voice_service.voices import VoiceCache
    path = tmp_path / "prompt.wav"
    path.write_bytes(b"voice")
    transcript = path.with_suffix(".txt")
    transcript.write_text("みなさん、こんにちは。", encoding="utf8")
    cache = VoiceCache(lambda path, text: object(), capacity=2)
    regular = cache.resolve(path, "auto", "你好，欢迎回来。")
    assert cache.resolve(path, "regular", "こんにちは") is regular
    ultimate = cache.resolve(path, "auto", "(温柔)みなさん、こんにちは。")
    assert ultimate is not regular
    assert cache.resolve(path, "ultimate", "你好") is ultimate
    transcript.write_text("こんにちは", encoding="utf8")
    assert cache.resolve(path, "ultimate", "你好") is not ultimate
    path.write_bytes(b"changed")
    assert cache.resolve(path, "regular", "你好") is not regular


def test_lru_and_missing_transcript(tmp_path):
    from voice_service.voices import VoiceCache
    a, b, c = [tmp_path / f"{name}.wav" for name in "abc"]
    for file in (a, b, c):
        file.touch()
    cache = VoiceCache(lambda path, text: object(), capacity=2)
    first = cache.resolve(a, "auto", "hello")
    second = cache.resolve(b, "regular", "hello")
    assert cache.resolve(a, "regular", "hello") is first
    cache.resolve(c, "auto", "hello")
    assert cache.resolve(b, "regular", "hello") is not second
    with pytest.raises(ValueError):
        cache.resolve(a, "ultimate", "hello")
    assert cache.resolve(None, "auto", "hello") is None
    with pytest.raises(ValueError):
        cache.resolve(None, "regular", "hello")


def test_voice_lookup_confined_to_library(tmp_path):
    from voice_service.voices import VoiceLibrary
    library = VoiceLibrary(tmp_path)
    folder = tmp_path / "suis"
    folder.mkdir()
    (folder / "prompt.wav").touch()
    assert library.names() == ["suis"]
    assert library.find("suis") == folder / "prompt.wav"
    for name in ("../suis", ".", "unknown", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            library.find(name)


def test_voxcpm_adapter_uses_both_modes_and_converts_audio():
    import torch
    from voice_service.backend import VoxBackend

    class Model:
        sample_rate = 48000

        def build_prompt_cache(self, **kwargs):
            return kwargs

        def generate_with_prompt_cache_streaming(self, **kwargs):
            yield torch.tensor([[0., 0.5]]), None, None
            yield torch.tensor([[1.]]), None, None

        def generate_with_prompt_cache(self, **kwargs):
            return torch.tensor([[0., 0.5, 1.]]), None, None

    backend = VoxBackend(Model(), "cpu")
    assert backend.prepare("a.wav", None) == {"reference_wav_path": "a.wav"}
    assert backend.prepare("a.wav", "test") == {
        "reference_wav_path": "a.wav", "prompt_wav_path": "a.wav", "prompt_text": "test"}
    assert backend.rate == 48000
    for streaming in (True, False):
        samples = list(backend.generate("hello", None, 6, streaming))
        assert [v for chunk in samples for v in chunk] == [0, 0.5, 1]
        assert len(samples) == (2 if streaming else 1)
