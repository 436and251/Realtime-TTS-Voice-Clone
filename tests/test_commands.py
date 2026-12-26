from pathlib import Path

import pytest


def test_cli_device_defaults_and_output_protection(tmp_path):
    import generate
    args = generate.parse_args(["你好"])
    assert args.device == "auto"
    assert args.mode == "auto"
    assert args.output == Path("demo.wav")
    wav = tmp_path / "voice.wav"
    wav.touch()
    for output in (wav, wav.with_suffix(".txt")):
        with pytest.raises(SystemExit):
            generate.parse_args(["hello", "--prompt", str(wav), "-o", str(output)])


def test_cli_explicit_device_and_voice(tmp_path):
    import generate
    wav = tmp_path / "voice.wav"
    wav.touch()
    args = generate.parse_args(["test", "--prompt", str(wav), "--device", "cuda:1"])
    assert args.prompt == wav
    assert args.device == "cuda:1"


def test_cli_validates_ultimate_before_loading_model(tmp_path):
    import generate
    prompt = tmp_path / "prompt.wav"
    prompt.touch()
    with pytest.raises(SystemExit):
        generate.parse_args(["hello", "--prompt", str(prompt), "--mode", "ultimate"])
    prompt.with_suffix(".txt").write_text("みなさん、こんにちは。", encoding="utf8")
    args = generate.parse_args(["お元気ですか？", "--prompt", str(prompt)])
    assert args.transcript == "みなさん、こんにちは。"


def test_service_accepts_extraction_speaker_names(tmp_path):
    import extract
    from voice_service.voices import VoiceLibrary
    for name in ("测试 01", "amy (studio)", "Suis_v2"):
        args = extract.parse_args(["example.wav", "--speaker", name])
        folder = tmp_path / args.speaker
        folder.mkdir()
        (folder / "prompt.wav").touch()
        assert VoiceLibrary(tmp_path).find(name) == folder / "prompt.wav"


def test_server_defaults_and_options():
    import server
    args = server.parse_args([])
    assert (args.device, args.port) == ("auto", 9880)
    assert server.parse_args(["--device", "mps"]).device == "mps"
    for option in ("--threads", "--cache-size", "--max-jobs", "--port"):
        with pytest.raises(SystemExit):
            server.parse_args([option, "0"])


def test_extraction_device_options_are_independent():
    import extract
    args = extract.parse_args(["demo.wav", "--speaker", "test", "--separator-device",
                               "cuda:1", "--asr-device", "cpu"])
    assert args.separator_device == "cuda:1"
    assert args.asr_device == "cpu"
    defaults = extract.parse_args(["test.wav", "--speaker", "test"])
    assert defaults.asr_device == defaults.separator_device == "cpu"


def test_whisper_device_options():
    from reference_audio.transcriber import compute_options
    assert compute_options("cpu") == {"device": "cpu", "compute_type": "int8"}
    assert compute_options("cuda:2") == {"device": "cuda", "device_index": 2, "compute_type": "float16"}
    assert compute_options("cuda")["device_index"] == 0
    for device in ("mps", "cuda:-1", "bad"):
        with pytest.raises(ValueError):
            compute_options(device)


def test_server_voice_preload_is_explicit():
    import server
    assert server.parse_args([]).warm_voice is None
    assert server.parse_args(["--warm-voice", "amy"]).warm_voice == "amy"
