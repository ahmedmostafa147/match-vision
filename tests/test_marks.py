import numpy as np
import pytest

from match_vision.offside.marks import Marks, judge, leaning


def camera(x, y, z=0.0):
    """A TV camera 14 m up and 25 m outside the near touchline, looking at the left box.

    x: metres from the left goal line, y: from the far touchline, z: height.
    """
    eye, to = np.array([26., 93., 14.]), np.array([14., 34., 0.])
    ahead = (to - eye) / np.linalg.norm(to - eye)
    right = np.cross([0, 0, 1], ahead)  # this order because y grows towards the camera
    right /= np.linalg.norm(right)
    down = np.cross(right, ahead)
    p = np.array([x, y, z], float) - eye
    return 960 + 2600 * p @ right / (p @ ahead), 540 + 2600 * p @ down / (p @ ahead)


def person(x, y, z):
    return {"part": camera(x, y, z), "ground": camera(x, y)[1]}


def marks(defender=9.0, attacker=8.0, lines=(16.5, 5.5, 0), known=True, z=0.0):
    return {"goal": "left", "defender": person(defender, 30, z), "attacker": person(attacker, 40, z),
            "lines": [{"points": [camera(m, 20), camera(m, 48)], "metres": m if known else None}
                      for m in lines]}


def ask(sigma=None, **kw):
    return judge(Marks(**marks(**kw)), sigma)


def test_the_camera_of_these_tests_is_not_mirrored():
    assert camera(0, 34)[0] < camera(16.5, 34)[0]  # the left goal is on the left
    assert camera(9, 48)[1] > camera(9, 20)[1] and camera(9, 34, 2)[1] < camera(9, 34)[1]


def test_finds_the_gap_in_metres():
    for attacker in (6.5, 8.0, 10.0, 12.0):
        r = ask(attacker=attacker)
        assert r["gap"] == pytest.approx(9 - attacker, abs=0.01)
        assert r["verdict"] == ("offside" if attacker < 9 else "onside")


def test_two_lines_of_unknown_place_are_enough_for_a_side():
    r = ask(lines=(16.5, 5.5), known=False)
    assert (r["verdict"], r["gap"]) == ("offside", None)
    assert ask(lines=(16.5, 5.5), known=False, attacker=10)["verdict"] == "onside"


def test_does_not_decide_what_the_marks_cannot_tell():
    r = ask(attacker=8.95)
    assert r["verdict"] == "close" and r["margin"] > 0.05


def test_a_close_call_still_names_the_likelier_side():
    near, past = ask(attacker=8.95), ask(attacker=9.05)
    assert (near["verdict"], near["side"], past["verdict"], past["side"]) == ("close", "offside", "close", "onside")
    assert .5 < near["agree"] < .99 and ask(attacker=8.9)["agree"] > near["agree"]
    assert leaning(.5)["side"] == "onside"  # level is not offside


def test_the_line_is_parallel_to_the_goal_line_on_the_pitch():
    (x1, y1), (x2, y2) = ask()["lines"]["defender"]["line"]
    for y in (15, 45, 55):  # other places 9 m from the goal line lie on it
        px, py = camera(9, y)
        assert px == pytest.approx(x1 + (py - y1) * (x2 - x1) / (y2 - y1), abs=0.5)


def test_a_shoulder_is_measured_at_the_grass_below_it():
    r = ask(attacker=8, z=1.4)
    assert r["verdict"] == "offside" and r["gap"] == pytest.approx(1, abs=0.15)


def test_mirrored_picture_gives_the_same_answer():
    m = marks()
    flip = lambda p: (1920 - p[0], p[1])  # noqa: E731
    m["goal"] = "right"
    m["lines"] = [l | {"points": [flip(p) for p in l["points"]]} for l in m["lines"]]
    for who in ("defender", "attacker"):
        m[who]["part"] = flip(m[who]["part"])
    r = judge(Marks(**m))
    assert (r["verdict"], r["gap"]) == ("offside", pytest.approx(1, abs=0.01))


def test_refuses_marks_that_make_no_sense():
    m = marks()
    m["attacker"]["ground"] -= 50  # the grass above the body
    with pytest.raises(ValueError, match="الأرض"):
        judge(Marks(**m))
    m = marks()
    m["lines"][0]["points"] = [(100, 500), (900, 510)]  # seen from behind the goal
    with pytest.raises(ValueError, match="جنب"):
        judge(Marks(**m))
    m = marks()
    m["lines"] = m["lines"][:1]
    with pytest.raises(ValueError):
        Marks(**m)


def test_refuses_lines_of_the_wrong_kind_and_the_wrong_side_for_the_goal():
    m = marks()
    m["lines"][0]["metres"], m["lines"][1]["metres"] = 5.5, 16.5
    with pytest.raises(ValueError, match="ترتيب"):
        judge(Marks(**m))
    with pytest.raises(ValueError, match="ترتيب"):
        judge(Marks(**marks() | {"goal": "right"}))
    with pytest.raises(ValueError, match="بنفس النوع"):
        judge(Marks(**marks(lines=(5.5, 5.5, 0))))


def test_three_lines_that_do_not_meet_in_one_point_are_noticed():
    assert not ask()["misfit"]
    m = marks()
    m["lines"][1]["points"] = [camera(5.5, 20), camera(9, 48)]  # not parallel to the goal line
    assert judge(Marks(**m))["misfit"]


def test_worse_lines_give_a_wider_margin():
    assert ask(sigma=[12] * 3)["margin"] > 1.2 * ask(sigma=[0.5] * 3)["margin"]


def test_is_almost_never_wrong_with_shaky_marks():
    rng, wrong = np.random.default_rng(4), 0
    for gap in (0.1, 0.3) * 40:
        m = marks(defender=9, attacker=9 - gap)
        for who in ("defender", "attacker"):
            x, y = np.array(m[who]["part"]) + rng.normal(0, 2, 2)
            m[who] = {"part": (x, y), "ground": y}
        for line in m["lines"]:
            line["points"] = (np.array(line["points"]) + rng.normal(0, 0.5, (2, 2))).tolist()
        wrong += judge(Marks(**m), [0.5] * 3)["verdict"] == "onside"
    assert wrong <= 1
