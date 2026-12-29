"""The pitch, the teams and the last defender from a drawn picture whose camera is known."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from match_vision import api
from match_vision.offside import page, scene
from match_vision.offside.camera import locate, to_picture
from match_vision.pitch import markings

W, H = 1080, 608
CAMERA = np.array([[1.9, 20, 36, 50, -38, 15, 0]])
RED, BLUE, YELLOW = (40, 40, 200), (200, 90, 30), (40, 220, 230)
STAND = [((14, 30), BLUE), ((17, 40), RED), ((2, 34), YELLOW), ((24, 28), BLUE), ((27, 44), RED), ((30, 35), BLUE), ((33, 30), RED)]


def shot(camera=CAMERA, lines=True):
    """A pitch with players: a red attacker at 17 m, the last blue defender at 14 m, a yellow keeper."""
    rng, h = np.random.default_rng(0), to_picture(camera, W, H)[0]
    image = np.clip(np.array([50, 120, 60]) + rng.normal(0, 5, (H, W, 1)), 0, 255).astype(np.uint8)
    for line in markings(.5) if lines else []:
        q = np.c_[line, np.ones(len(line))] @ h.T
        p = q[q[:, 2] > 1]
        cv2.polylines(image, [np.int32(p[:, :2] / p[:, 2:])], False, (225, 235, 230), 2, cv2.LINE_AA)
    boxes = []
    for place, colour in STAND:
        (x, y), = cv2.perspectiveTransform(np.float64([[place]]), h)[0]
        top, wide = round(y - 60), 11
        cv2.rectangle(image, (round(x) - wide + 4, top), (round(x) + wide - 4, round(y)), (30, 30, 30), -1)
        cv2.rectangle(image, (round(x) - wide + 2, top + 9), (round(x) + wide - 2, top + 32), colour, -1)
        boxes.append([x - wide, top, x + wide, y])
    return image, np.array(boxes, float)


@pytest.fixture(scope="module")
def seen():
    return scene.read(*shot())


def test_finds_the_camera(seen):
    assert seen.sure
    places = np.array([p for p, _ in STAND], float)
    assert np.abs(seen.place - places).max() < .6


def test_finds_the_teams_and_the_keeper(seen):
    blue, red = seen.team[0], seen.team[1]
    assert {blue, red} == {0, 1}
    assert seen.team.tolist() == [blue, red, -1, blue, red, blue, red]


def test_one_tap(seen):
    r = scene.answer(seen, 1)
    assert (r["verdict"], r["goal"], r["defender"], r["keeper"]) == ("onside", "left", 0, "seen")
    assert abs(r["gap"] + 3) < .5
    r = scene.answer(seen, 1, defender=3)  # the user says it is another one
    assert r["verdict"] == "offside" and abs(r["gap"] - 7) < .5
    assert r["side"] == "offside" and r["agree"] >= .99


def test_keeper_outside_the_picture(seen):
    alone = scene.Scene(seen.camera, *(np.delete(a, 2, 0) for a in (seen.people, seen.place, seen.team)), (400, H))
    r = scene.answer(alone, 1)
    assert (r["defender"], r["keeper"]) == (0, "away")


def test_no_pitch_no_answer():
    image, boxes = shot(lines=False)
    assert locate(image, boxes) is None
    blank = scene.read(image, boxes)
    assert not blank.sure and scene.report(blank)["people"] == []
    with pytest.raises(ValueError):
        scene.answer(blank, 1)


def test_over_http(monkeypatch):
    image, boxes = shot()
    monkeypatch.setattr(page, "people_in_picture", lambda _: boxes)
    client = TestClient(api.app, "http://127.0.0.1")
    key = client.post("/api/offside/picture", content=cv2.imencode(".png", image)[1].tobytes()).json()["id"]
    found = client.post("/api/offside/scene", json={"picture": key}).json()
    assert found["sure"] and found["lines"] and len(found["people"]) == len(STAND)
    assert client.post("/api/offside/answer", json={"picture": key, "attacker": 1}).json()["verdict"] == "onside"
    assert client.post("/api/offside/answer", json={"picture": key, "attacker": 99}).status_code == 422
    assert client.post("/api/offside/scene", json={"picture": "gone"}).status_code == 404
