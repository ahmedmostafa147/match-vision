import numpy as np
import pytest

from evaluate_video import shift, split_extra


def test_people_far_from_every_true_player_are_extra():
    found = [np.array([[50.0, 30], [20, 0]]), np.array([[10.0, 10]])]
    true = [np.array([[51.0, 30]]), np.empty((0, 2))]
    players, extra = split_extra(found, np.array([0, 1]), true)
    assert [p.tolist() for p in players] == [[[50, 30]], []]
    assert [e.tolist() for e in extra] == [[[20, 0]], [[10, 10]]]


def test_an_image_outside_the_true_positions_has_no_players():
    players, extra = split_extra([np.array([[10.0, 10]])], np.array([5]), [np.array([[10.0, 10]])])
    assert len(players[0]) == 0 and len(extra[0]) == 1


def test_shift_is_measured_near_each_goal_only():
    true_x = np.array([0.3, 0.5, 0.7])
    assert shift(true_x + [0.01, 0.3, -0.05], true_x) == pytest.approx({"left": 1.05, "right": -5.25})


def test_shift_without_play_near_a_goal():
    assert shift(np.array([0.5]), np.array([0.5])) == {"left": None, "right": None}
