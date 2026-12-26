import pytest


@pytest.mark.parametrize("strategy,rtf,expected", [
    ("realtime", 5, [1, 1, 1, 1, 1, 1]),
    ("complete", 0.1, [6]),
    ("buffered", 1.5, [4, 1, 1]),
    ("auto", 0.2, [3, 1, 1, 1]),
    ("auto", 0.9, [4, 1, 1]),
    ("auto", 2, [6]),
])
def test_buffer_preserves_order_and_adapts_start_time(strategy, rtf, expected):
    from voice_service.buffer import PlaybackBuffer
    buffer = PlaybackBuffer(strategy, 1000, 400)
    chunks = [bytes([i]) * 200 for i in range(6)]
    output = []
    for chunk in chunks:
        output.extend(buffer.push(chunk, 0.1 * rtf))
    output.extend(buffer.finish())
    assert [len(x) // 200 for x in output] == expected
    assert b"".join(output) == b"".join(chunks)
    assert not buffer.finish()


def test_pcm_saturates_and_is_little_endian():
    import numpy as np
    from voice_service.buffer import pcm16
    assert pcm16(np.array([-2., 0., 0.5, 2.])) == bytes.fromhex("0080 0000 0040 ff7f")


@pytest.mark.parametrize("size", [1048574, 1048576, 1048578, 2880000])
def test_complete_audio_is_sent_in_bounded_messages(size):
    from voice_service.buffer import PlaybackBuffer
    gate = PlaybackBuffer("complete", 48000, 500)
    data = (bytes(range(256)) * (size // 256 + 1))[:size]
    for offset in range(0, size, 15360):
        assert not gate.push(data[offset:offset + 15360], .2)
    parts = list(gate.finish())
    assert all(0 < len(p) <= 65536 and len(p) % 2 == 0 for p in parts)
    assert b"".join(parts) == data
    assert not gate.finish()


@pytest.mark.parametrize("seconds,count", [(.079, 3), (.080, 4), (.100, 5)])
def test_auto_excludes_cold_start_from_steady_speed(seconds, count):
    from voice_service.buffer import PlaybackBuffer
    gate = PlaybackBuffer("auto", 1000, 400)
    packets = []
    for t in (2.5, seconds, seconds, seconds, seconds):
        packets.extend(gate.push(bytes(200), t))
    packets.extend(gate.finish())
    assert len(packets[0]) == count * 200
