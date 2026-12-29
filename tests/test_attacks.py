import numpy as np
import pytest

from match_vision.clips.attacks import RANGE, Attack, find_attacks, limits, score

HZ = 5
RAW = {"smooth_s": 0, "before_s": 0, "after_s": 0}


def signal(*parts):
    """(position, seconds) pairs -> one value per sample."""
    return [x for x, s in parts for _ in range(int(s * HZ))]


def test_finds_time_and_side():
    x = signal((0.5, 10), (0.8, 6), (0.5, 10), (0.2, 8), (0.5, 5))
    assert find_attacks(x, HZ, **RAW) == [Attack(10, 16, "right"), Attack(26, 34, "left")]


def test_midfield_play_is_not_an_attack():
    assert find_attacks(signal((0.45, 10), (0.58, 10)), HZ) == []


def test_wobble_does_not_split_an_attack():
    x = signal((0.5, 5), (0.7, 4), (0.58, 2), (0.7, 4), (0.5, 5))
    assert find_attacks(x, HZ, **RAW) == [Attack(5, 15, "right")]


def test_short_spike_is_ignored():
    assert find_attacks(signal((0.5, 5), (0.9, 1), (0.5, 5)), HZ, **RAW) == []


def test_context_is_added_and_stays_inside_the_video():
    x = signal((0.8, 5), (0.5, 20), (0.8, 5))
    clips = find_attacks(x, HZ, smooth_s=0)
    assert clips == [Attack(0, 7, "right"), Attack(21, 30, "right")]


def test_missing_samples():
    nan = float("nan")
    assert find_attacks([], HZ) == [] and find_attacks([nan] * 20, HZ) == []
    x = signal((0.5, 5), (0.8, 3), (nan, 1), (0.8, 3), (0.5, 5))
    assert find_attacks(x, HZ, **RAW) == [Attack(5, 12, "right")]


def test_limits_follow_the_match_when_all_places_are_shifted():
    x = np.interp(np.arange(3000), np.arange(0, 3000, 50), np.random.default_rng(0).uniform(.25, .75, 60))
    clips = find_attacks(x, HZ, **limits(x, HZ))
    shifted = .5 + (x - .5) * 1.02  # every place 2% further from the middle
    assert clips and find_attacks(shifted, HZ, **limits(shifted, HZ)) == clips


def test_limits_do_not_make_attacks_out_of_midfield_play():
    calm = signal((0.45, 30), (0.55, 30))
    assert limits(calm, HZ)["enter"] == RANGE[0] and find_attacks(calm, HZ, **limits(calm, HZ)) == []
    assert limits([], HZ)["enter"] == limits([float("nan")], HZ)["enter"] == RANGE[1]


def test_smoothing_keeps_time():
    (clip,) = find_attacks(signal((0.4, 20), (0.9, 10), (0.4, 20)), HZ, before_s=0, after_s=0)
    assert clip.start == pytest.approx(20, abs=0.5) and clip.end == pytest.approx(30, abs=0.5)


def test_score():
    truth = [Attack(10, 20, "right"), Attack(40, 50, "left"), Attack(70, 80, "right")]
    pred = [Attack(12, 22, "right"), Attack(40, 50, "right"), Attack(78, 90, "right")]
    assert score(truth, pred) == {"found": 1, "missed": 2, "false": 2}
