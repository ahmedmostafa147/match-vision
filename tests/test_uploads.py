import contextlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from match_vision import api
from match_vision.clips import matches, players, review, uploads
from match_vision.clips.panorama import Panorama
from match_vision.pitch import LANDMARKS, markings
from test_panorama import panorama


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "ROOT", tmp_path / "matches")
    monkeypatch.setattr(review, "MATCHES", tmp_path / "clips")
    uploads.jobs.clear()
    matches.players.cache_clear()
    return TestClient(api.app, "http://127.0.0.1")


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """12 seconds at 24 frames per second, in the shape of a panorama but smaller."""
    path = tmp_path_factory.mktemp("film") / "in.mp4"
    with av.open(str(path), "w") as f:
        s = f.add_stream("libx264", rate=24, options={"preset": "ultrafast"})
        s.cctx.width, s.cctx.height, s.cctx.pix_fmt = 1024, 360, "yuv420p"
        for _ in range(12 * 24):
            f.mux(s.encode(av.VideoFrame.from_ndarray(np.full((540, 1024), 90, np.uint8), "yuv420p")))
        f.mux(s.encode(None))
    return path.read_bytes()


def marked(*leave_out):
    """Correct clicks, for a video a quarter of the size of the panorama in test_panorama."""
    spots = panorama(np.array([xy for _, xy in LANDMARKS.values()], float)) / 4
    return {k: p.tolist() for k, p in zip(LANDMARKS, spots) if k not in leave_out}


def send(client, film, name="الأهلي والزمالك.mp4"):
    return client.put("/api/uploads", params={"name": name}, content=film)


def settled(client, match_id):
    for _ in range(500):
        m = client.get(f"/api/uploads/{match_id}").json()
        if m["state"] != "running":
            return m
        time.sleep(0.02)
    raise AssertionError("still running")


def attack(video, rows=None, model="", imgsz=0, progress=None):
    """In place of the model: ten players walk to the left goal between seconds 4 and 8."""
    pitch, out = Panorama(np.array(list(marked().values())),
                       np.array([xy for _, xy in LANDMARKS.values()], float), (1024, 360)), []
    for n in range(60):
        progress(n + 1, 60)
        x = 10 if 20 <= n < 40 else 60
        spots = pitch.pixels([(x + i, 10 + 4 * i) for i in range(10)])
        out.append(np.c_[np.full(10, n), spots, np.full(10, 0.9)])
    return np.concatenate([[[60, 0, 0, -1]], *out])


def test_from_upload_to_clips(client, film, monkeypatch, tmp_path):
    monkeypatch.setattr(matches, "detect_once", attack)
    m = send(client, film).json()
    assert (m["title"], m["width"], m["height"], m["state"]) == ("الأهلي والزمالك", 1024, 360, "points")
    assert m["length"] == pytest.approx(12, abs=0.1)
    url = f"/api/uploads/{m['id']}"
    assert client.get(f"{url}/frame.jpg", params={"t": 999}).content[:2] == b"\xff\xd8"
    fit = client.put(f"{url}/points", json={"points": marked()}).json()
    assert fit["ready"] and max(fit["errors"].values()) < 2 and len(fit["lines"]) == len(markings())
    assert client.post(f"{url}/start").status_code == 202
    assert settled(client, m["id"])["state"] == "done"
    assert client.get("/api/uploads").json() == []
    assert client.get("/api/matches").json() == [{"name": m["id"], "title": "الأهلي والزمالك"}]
    clips = client.get(f"/api/matches/{m['id']}").json()["clips"]
    assert [c["side"] for c in clips] == ["left"]
    assert client.get(f"/api/matches/{m['id']}/clips/1/video").status_code == 200
    assert client.delete(url).status_code == 409  # finished: the video is needed to cut again


def test_points_survive_a_restart(client, film):
    m = send(client, film).json()
    client.put(f"/api/uploads/{m['id']}/points", json={"points": {"centre": [500, 100]}})
    uploads.jobs.clear()
    assert client.get("/api/uploads").json()[0]["points"] == {"centre": [500, 100]}


def test_names_the_wrong_point(client, film):
    m = send(client, film).json()
    points = marked() | {"left_box_far": marked()["corner_far_right"]}
    url = f"/api/uploads/{m['id']}"
    fit = client.put(f"{url}/points", json={"points": points}).json()
    assert not fit["ready"] and fit["suspect"] == "left_box_far"
    assert client.post(f"{url}/start").status_code == 409


def test_asks_for_enough_points_on_every_side(client, film):
    url = f"/api/uploads/{send(client, film).json()['id']}/points"
    few = dict(list(marked().items())[:7])
    assert not client.put(url, json={"points": few}).json()["ready"]
    left = marked(*[k for k in LANDMARKS if "right" in k])
    assert client.put(url, json={"points": left}).json()["problem"]
    assert client.put(url, json={"points": {"nose": [1, 1]}}).status_code == 422
    assert client.put(url, json={"points": {"centre": [5000, 1]}}).status_code == 422


def test_refuses_what_is_not_a_video(client, film, tmp_path):
    assert send(client, film, "match.exe").status_code == 415
    assert send(client, b"hello").status_code == 422
    assert send(client, film[:len(film) // 2]).status_code == 422
    assert list((tmp_path / "matches").iterdir()) == []  # nothing left behind


def test_refuses_a_video_that_would_fill_the_disk(client, film, monkeypatch):
    monkeypatch.setattr(uploads, "SPARE", 10 ** 18)
    assert send(client, film).status_code == 507


@pytest.mark.parametrize("length", ["abc", "-5", ""])
def test_refuses_a_wrong_content_length(client, film, length):
    r = client.put("/api/uploads", params={"name": "a.mp4"}, content=film,
                   headers={"content-length": length})
    assert r.status_code == 400


def test_a_video_without_a_length_cannot_fill_the_disk(client, film, monkeypatch, tmp_path):
    free = uploads.SPARE + len(film) - 1
    monkeypatch.setattr(uploads.shutil, "disk_usage", lambda path: SimpleNamespace(free=free))
    pieces = (film[i:i + 1000] for i in range(0, len(film), 1000))  # sent without content-length
    assert send(client, pieces).status_code == 507
    assert list((tmp_path / "matches").iterdir()) == []


def test_failed_and_stopped_analyses_can_start_again(client, film, monkeypatch):
    m = send(client, film).json()
    url = f"/api/uploads/{m['id']}"
    client.put(f"{url}/points", json={"points": marked()})

    def broken(*args, **kw):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(matches, "detect_once", broken)
    client.post(f"{url}/start")
    m = settled(client, m["id"])
    assert (m["state"], m["error"]) == ("points", "out of memory")

    def endless(*args, progress, **kw):
        for n in range(10 ** 6):
            progress(n, 10 ** 6)
            time.sleep(0.01)
    monkeypatch.setattr(matches, "detect_once", endless)
    client.post(f"{url}/start")
    assert client.delete(url).status_code == 409
    assert client.post(f"{url}/start").status_code == 409
    client.post(f"{url}/cancel")
    m = settled(client, m["id"])
    assert (m["state"], m["error"], len(m["points"])) == ("points", None, len(LANDMARKS))
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404


def test_starting_twice_at_once_runs_one_analysis(client, film, monkeypatch):
    monkeypatch.setattr(matches, "detect_once", attack)
    m = send(client, film).json()
    url = f"/api/uploads/{m['id']}"
    client.put(f"{url}/points", json={"points": marked()})
    both, check = threading.Barrier(2), uploads.check

    def slow(*args):  # holds the first request until the second one is just as far, if it can be
        with contextlib.suppress(threading.BrokenBarrierError):
            both.wait(0.5)
        return check(*args)
    monkeypatch.setattr(uploads, "check", slow)
    with ThreadPoolExecutor(2) as pool:
        codes = [r.status_code for r in pool.map(client.post, [f"{url}/start"] * 2)]
    assert sorted(codes) == [202, 409]
    assert settled(client, m["id"])["state"] == "done"
    assert client.get(f"/api/matches/{m['id']}/clips/1/video").status_code == 200


def test_unknown_matches_and_paths(client):
    for name in ("m12345678", "nope", "..%2Fclips"):
        assert client.get(f"/api/uploads/{name}").status_code == 404
    assert client.get("/new").status_code == 200


def test_images_are_taken_by_time_not_by_counting_frames(film, tmp_path, monkeypatch):
    class Nobody:
        def __init__(self, *args): ...

        def predict(self, picture, **kw):
            boxes = type("B", (), {"xyxy": FakeTensor((0, 4)), "conf": FakeTensor((0,))})
            return [type("R", (), {"boxes": boxes})]

    class FakeTensor:
        def __init__(self, shape): self.a = np.empty(shape)
        def cpu(self): return self
        def numpy(self): return self.a

    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", Nobody)
    path, seen = tmp_path / "v.mp4", []
    path.write_bytes(film)
    rows = players.detect(path, rows=(0, 200), progress=lambda done, total: seen.append((done, total)))
    assert rows[0, 0] == 60 and len(rows) == 1  # 12 s x 5; every 5th of 24 frames would give 58
    assert seen[-1] == (60, 60)


def test_keypoints_file_is_the_one_the_tools_read(client, film, monkeypatch):
    monkeypatch.setattr(matches, "detect_once", attack)
    m = send(client, film).json()
    client.put(f"/api/uploads/{m['id']}/points", json={"points": marked("centre")})
    client.post(f"/api/uploads/{m['id']}/start")
    settled(client, m["id"])
    path = uploads.ROOT / m["id"] / "keypoints.json"
    assert len(json.loads(path.read_text())) == len(LANDMARKS) - 1
    pitch = players.read_pitch(path, (1024, 360))
    np.testing.assert_allclose(pitch(panorama(np.array([[30., 20.]])) / 4), [[30, 20]], atol=0.3)
