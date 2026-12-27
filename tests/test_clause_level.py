"""Level matching at the first adaptive boundary must preserve dynamics."""
import numpy as np

from voice_service.buffer import ClauseJoin


def tone(level, ms):
    return np.full(16 * ms, level, dtype="<i2").tobytes()


def test_loud_second_clause_is_attenuated_smoothly():
    join = ClauseJoin(16000)
    assert join.tail(tone(1000, 400)) == tone(1000, 400)
    first = np.frombuffer(join.head(tone(2000, 160)), "<i2")
    assert first[0] == 2000
    assert 1300 <= first[-1] <= 1450
    assert np.max(np.abs(np.diff(first))) < 5
    later = np.frombuffer(join.head(tone(-500, 160)), "<i2")
    assert abs(int(later[-1]) * 4 + int(first[-1])) <= 2


def test_small_differences_and_quiet_replies_remain_unprocessed():
    for level in [500, 1200, 1500]:
        join = ClauseJoin(16000)
        join.tail(tone(1000, 400))
        assert join.head(tone(level, 160)) == tone(level, 160)


def test_pause_does_not_bias_estimate_and_short_burst_does_not_set_gain():
    join = ClauseJoin(16000)
    join.tail(tone(900, 400) + tone(0, 200))
    assert join.head(tone(1800, 40)) == tone(1800, 40)
    second = np.frombuffer(join.head(tone(1800, 80)), "<i2")
    assert 1170 <= second[-1] <= 1310
