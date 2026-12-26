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
