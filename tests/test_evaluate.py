import pytest

from match_vision.counting.evaluate import Crossing, load, match


def c(t, cls="car", d="in"):
    return Crossing(t, cls, d)


def test_double_count_uses_one_pair_only():
    assert match([c(5)], [c(5.1), c(5.6)]) == [(0, 0)]


def test_direction_and_time_must_agree():
    assert match([c(5)], [c(5, d="out"), c(7)]) == []


def test_makes_as_many_pairs_as_possible():
    # Taking the nearest first (5.0 with 5.1) would leave 5.9 without a partner.
    assert match([c(5.0), c(5.9)], [c(4.2), c(5.1)]) == [(0, 0), (1, 1)]


def test_prefers_same_class():
    assert match([c(5, "truck")], [c(5), c(5.8, "truck")]) == [(0, 1)]


def test_wrong_class_still_pairs():
    assert match([c(5, "microbus")], [c(5, "truck")]) == [(0, 0)]


def test_empty():
    assert match([], [c(1)]) == match([c(1)], []) == []


def test_load_rejects_bad_direction(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("time_s,class,direction\n1.5,Car,IN\n", encoding="utf-8")
    assert load(f) == [c(1.5)]
    f.write_text("time_s,class,direction\n1.5,car,up\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load(f)
