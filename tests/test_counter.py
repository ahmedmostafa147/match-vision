from match_vision.counting.counter import LineCounter


def run(points, track_id=1):
    c = LineCounter((0, 10), (100, 10))
    events = [c.update(track_id, "car", p) for p in points]
    return c, [e for e in events if e]


def test_moving_down_is_in():
    assert run([(50, 0), (50, 20)])[1] == ["in"]


def test_moving_up_is_out():
    assert run([(50, 20), (50, 0)])[1] == ["out"]


def test_no_crossing():
    assert run([(50, 0), (50, 5)])[1] == []


def test_passing_beside_the_segment():
    assert run([(150, 0), (150, 20)])[1] == []


def test_jitter_counts_once():
    c, events = run([(50, 9), (50, 11), (50, 9), (50, 11)])
    assert events == ["in"] and sum(c.counts["in"].values()) == 1


def test_stopping_exactly_on_line():
    assert run([(50, 0), (50, 10), (50, 20)])[1] == ["in"]
