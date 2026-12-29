import cv2
import numpy as np
import pytest

from match_vision.offside import referee
from match_vision.offside.marks import Marks, Player
from match_vision.offside.paint import find_line, snap
from test_marks import camera, marks


def draw(lines=(0, 5.5, 16.5), wide=0.12):
    """A drawn pitch seen by the TV camera of test_offside, with grass that has a texture."""
    rng = np.random.default_rng(0)
    speckle = cv2.GaussianBlur(rng.integers(0, 80, (1080, 1920), dtype=np.uint8), (0, 0), 1.5)
    image = np.dstack([speckle, speckle + 70, speckle]).astype(np.uint8)
    for m in lines:
        corners = [camera(m - wide / 2, 16), camera(m + wide / 2, 16), camera(m + wide / 2, 52), camera(m - wide / 2, 52)]
        cv2.fillPoly(image, [(np.array(corners) * 16).round().astype(np.int32)], (225, 230, 225), cv2.LINE_AA, 4)
    return image


def box(x, y):
    foot, head = camera(x, y), camera(x, y, 1.8)
    return [foot[0] - 15, head[1], foot[0] + 15, foot[1]]


KEEPER, OTHER = box(1, 33), box(5, 45)
DEFENDER, ATTACKER = box(9, 30), box(8, 40)


@pytest.fixture(scope="module")
def grass():
    return draw()


def decide(image, people=(KEEPER, DEFENDER, ATTACKER), before=None, after=None, theirs=None, change=None, **kw):
    m = marks(**{k: v for k, v in kw.items() if k in ("attacker", "defender")})
    if change:
        change(m)
    case = referee.Case(marks=Marks(**m), picture="x", theirs={0: True} if theirs is None else theirs,
                        **{k: v for k, v in kw.items() if k in ("ball", "second", "hidden")})
    r = referee.decide(case, referee.Picture(image, np.array(people, float).reshape(-1, 4)), before, after)
    return r, {c["name"]: c["state"] for c in r["checks"]}


def off_the_line(points, metres):
    a, b = np.array(camera(metres, 20)), np.array(camera(metres, 48))
    n = np.array([-(b - a)[1], (b - a)[0]]) / np.hypot(*(b - a))
    return abs((np.array(points) - a) @ n).max()


@pytest.mark.parametrize("wide", [0.05, 0.12, 0.3])
def test_a_shaky_line_is_moved_onto_the_paint(wide):
    image, rng = draw(wide=wide), np.random.default_rng(1)
    for metres in (0, 5.5, 16.5):
        hand = np.array([camera(metres, 21), camera(metres, 47)]) + rng.normal(0, 2, (2, 2))
        points, bend = snap(image, hand)
        assert off_the_line(points, metres) < 0.5 and bend < 0.5


def test_no_paint_no_line(grass):
    assert snap(grass, np.array([camera(10, 20), camera(10, 48)])) is None


def test_players_on_the_line_do_not_hide_it(grass):
    image = grass.copy()
    for y in (25, 33, 41):
        x1, y1, x2, y2 = map(int, box(5.5, y))
        cv2.rectangle(image, (x1, y1), (x2, y2), (200, 60, 40), -1)
    points, _ = snap(image, np.array([camera(5.5, 21), camera(5.5, 47)]) + 1.5)
    assert off_the_line(points, 5.5) < 0.5


def test_everything_right_gives_the_answer(grass):
    r, states = decide(grass)
    assert r["verdict"] == "offside" and r["gap"] == pytest.approx(1, abs=0.05)
    assert (states["lines"], states["defender"], states["moment"]) == ("ok", "ok", "none")
    assert decide(grass, (KEEPER, DEFENDER, box(11, 40)), attacker=11)[0]["verdict"] == "onside"


def test_a_line_on_bare_grass_stops_the_answer(grass):
    def change(m):
        m["lines"][1] = {"points": [camera(10, 20), camera(10, 48)], "metres": 5.5}
    r, states = decide(grass, change=change)
    assert (r["verdict"], states["lines"]) == ("wrong", "bad")


def test_asks_who_is_nearer_to_the_goal_than_the_defender(grass):
    r, states = decide(grass, theirs={})
    assert (r["verdict"], states["defender"]) == ("ask", "ask")
    assert [p["id"] for p in r["people"]] == [0]  # neither the marked players nor those behind


def test_the_marked_defender_must_be_the_second_last(grass):
    four = (KEEPER, OTHER, DEFENDER, ATTACKER)
    assert decide(grass, four, theirs={0: True, 1: True})[0]["verdict"] == "wrong"
    assert decide(grass, four, theirs={0: True, 1: False})[0]["verdict"] == "offside"  # a team-mate of the attacker
    assert decide(grass, (DEFENDER, ATTACKER), theirs={})[0]["verdict"] == "ask"  # nobody seen behind him
    assert decide(grass, (DEFENDER, ATTACKER), theirs={}, hidden=True)[0]["verdict"] == "offside"


def test_two_defenders_in_one_line_are_as_good_as_one(grass):
    beside = (KEEPER, box(8.95, 45), DEFENDER, box(6, 40))
    r, states = decide(grass, beside, attacker=6, theirs={0: True, 1: True})
    assert (r["verdict"], states["defender"]) == ("offside", "ok")
    # between the two of them nobody can tell, so it is not allowed when the answer hangs on it
    beside = (KEEPER, box(8.95, 45), DEFENDER, box(8.6, 40))
    assert decide(grass, beside, attacker=8.6, theirs={0: True, 1: True})[0]["verdict"] in ("close", "wrong")


def test_people_behind_the_goal_line_are_not_asked_about(grass):
    assert [p["id"] for p in decide(grass, (KEEPER, DEFENDER, ATTACKER, box(-4, 30)))[0]["people"]] == [0]


def spot(x, y):
    return Player(part=camera(x, y), ground=camera(x, y)[1])


def test_nobody_is_offside_behind_the_ball(grass):
    assert decide(grass, ball=spot(6, 35))[0]["verdict"] == "onside"
    assert decide(grass, ball=spot(14, 35))[0]["verdict"] == "offside"
    r = decide(grass, ball=spot(8.02, 35))[0]
    assert (r["verdict"], r["side"]) == ("close", "offside") and r["agree"] < .99
    r = decide(grass, ball=spot(7.98, 35))[0]
    assert (r["verdict"], r["side"]) == ("close", "onside")


def test_a_second_person_must_agree(grass):
    assert decide(grass, second=Marks(**marks()))[1]["second"] == "ok"
    r, states = decide(grass, second=Marks(**marks(attacker=9.5)))
    assert (r["verdict"], states["second"]) == ("close", "bad")


def players(image, attacker=8.0, pan=(0, 0)):
    """The picture with two drawn players, and the camera turned a little."""
    image = image.copy()
    for (x, y), colour in (((9, 30), (190, 70, 30)), ((attacker, 40), (40, 40, 200))):
        x1, y1, x2, y2 = map(int, np.round(box(x, y)))
        rng = np.random.default_rng(int(y))
        size = (y2 - y1) // 4 + 1, (x2 - x1) // 4 + 1, 1
        shirt = np.clip(np.array(colour) + rng.integers(-40, 40, size), 0, 255).astype(np.uint8)
        image[y1:y2, x1:x2] = cv2.resize(shirt, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return cv2.warpAffine(image, np.float32([[1, 0, pan[0]], [0, 1, pan[1]]]), (1920, 1080), borderMode=cv2.BORDER_REFLECT)


@pytest.mark.parametrize("earlier, verdict, state", [(8.7, "offside", "ok"), (8.95, "close", "bad")])
def test_the_answer_must_hold_a_moment_earlier_and_later(grass, earlier, verdict, state):
    r, states = decide(players(grass, 8.6), (KEEPER, DEFENDER, box(8.6, 40)), attacker=8.6,
                       before=players(grass, earlier, (12, -3)), after=players(grass, 8.5, (-14, 4)))
    assert (r["verdict"], states["moment"]) == (verdict, state), r["checks"]


def test_a_cut_to_another_camera_is_not_followed(grass):
    other = np.random.default_rng(9).integers(0, 255, grass.shape, dtype=np.uint8)
    r, states = decide(players(grass), before=other, after=other)
    assert states["moment"] == "none" and r["verdict"] == "offside"


def test_one_tap_finds_the_whole_line(grass):
    for metres in (5.5, 16.5):
        a, b = camera(metres, 21), camera(metres, 47)
        tap = (np.array(a) + b) / 2 + 3
        found = find_line(grass, tap, 10)
        along = np.subtract(b, a) / np.hypot(*np.subtract(b, a))
        off = np.abs((found - a) @ [-along[1], along[0]])
        assert off.max() < 1.5, metres  # both ends are on the paint
        assert np.hypot(*(found[1] - found[0])) > 0.5 * np.hypot(*np.subtract(b, a))
    assert find_line(grass, camera(11, 34), 10) is None  # nothing painted there


def test_a_picture_without_painted_lines(grass):
    def stripes(m):  # two edges between light and dark grass, by hand
        m["lines"] = [{"points": [camera(x, 21), camera(x, 47)], "metres": None} for x in (11, 22)]
    r, states = decide(grass, change=stripes)
    assert (r["verdict"], r["gap"], states["lines"]) == ("offside", None, "none")


OK = {"lines": "ok", "defender": "ok", "ball": "none", "moment": "none", "second": "none"}


@pytest.mark.parametrize("states, verdict", [
    ({}, "offside"),
    ({"moment": "bad"}, "close"),
    ({"second": "bad"}, "close"),
    ({"defender": "ask", "second": "bad"}, "ask"),
    ({"lines": "bad", "defender": "ask"}, "wrong"),  # a wrong mark comes before a question
    ({"defender": "bad", "moment": "bad"}, "wrong")])
def test_one_objection_is_enough(states, verdict):
    assert referee.final("offside", [referee.check(name, state, "") for name, state in (OK | states).items()]) == verdict
