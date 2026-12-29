import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from match_vision import api
from match_vision.offside import page
from test_marks import marks
from test_referee import ATTACKER, DEFENDER, KEEPER, draw


@pytest.fixture(scope="module")
def grass():
    return draw()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(page, "people_in_picture", lambda image: np.array([KEEPER, DEFENDER, ATTACKER]))
    return TestClient(api.app, "http://127.0.0.1")


def test_over_http(client, grass):
    assert client.get("/offside").status_code == 200
    assert client.post("/api/offside/picture", content=b"not a picture").status_code == 422
    assert client.post("/api/offside/picture", content=b"").status_code == 422
    added = client.post("/api/offside/picture", content=cv2.imencode(".png", grass)[1].tobytes()).json()
    assert added["people"] == 3
    r = client.post("/api/offside", json={"marks": marks(), "picture": added["id"], "theirs": {"0": True}})
    assert r.json()["verdict"] == "offside", r.text
    assert client.post("/api/offside", json={"marks": marks(), "picture": "gone"}).status_code == 404
    (x1, y1), (x2, y2) = marks()["lines"][0]["points"]
    tap = {"picture": added["id"], "point": [(x1 + x2) / 2, (y1 + y2) / 2]}
    assert len(client.post("/api/offside/line", json=tap).json()) == 2
    assert client.post("/api/offside/line", json=tap | {"picture": "gone"}).status_code == 404
    swapped = marks() | {"goal": "right"}
    assert client.post("/api/offside", json={"marks": swapped, "picture": added["id"]}).status_code == 422
    for _ in range(page.KEEP):
        client.post("/api/offside/picture?people=false", content=cv2.imencode(".png", grass[:300, :300])[1].tobytes())
    assert len(page.pictures) == page.KEEP and added["id"] not in page.pictures
