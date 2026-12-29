import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from match_vision import api
from match_vision.counting import page
from match_vision.counting.pipeline import Event, FrameResult


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "UPLOADS", tmp_path)
    page.jobs.clear()
    return TestClient(api.app, "http://127.0.0.1")


def fake(source, line):
    for i in range(3):
        events = [Event(0.1, 7, "car", "in")] if i == 1 else []
        yield FrameResult(i, 3, 25, np.zeros((20, 20, 3), np.uint8), events)


def upload(client, name="a.mp4", **data):
    return client.post("/api/jobs", files={"file": (name, b"x")}, data=data)


def wait(client, job_id):
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_full_job(client, monkeypatch, tmp_path):
    monkeypatch.setattr(page.pipeline, "process", fake)
    job = wait(client, upload(client).json()["id"])
    assert job["status"] == "done" and job["frame"] == 3
    assert job["events"] == [{"time_s": 0.1, "track_id": 7, "cls": "car", "direction": "in"}]
    base = f"/api/jobs/{job['id']}"
    assert "0.1,7,car,in" in client.get(f"{base}/events.csv").text
    assert client.get(f"{base}/frame.jpg").content[:2] == b"\xff\xd8"
    assert b"--frame" in client.get(f"{base}/stream").content
    time.sleep(0.05)
    assert list(tmp_path.iterdir()) == []  # upload is deleted afterwards


def test_broken_video_fails_cleanly(client):
    job = wait(client, upload(client).json()["id"])
    assert job["status"] == "failed" and job["error"]


def test_rejects_bad_input(client, monkeypatch, tmp_path):
    assert upload(client, "a.exe").status_code == 415
    assert upload(client, y1="2").status_code == 422
    assert upload(client, x1="0.5", y1="0.5", x2="0.5", y2="0.5").status_code == 422
    monkeypatch.setattr(page, "MAX_BYTES", 0)
    assert upload(client).status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_unknown_job(client):
    assert client.get("/api/jobs/nope").status_code == 404


def test_dashboard_loads(client):
    assert client.get("/").status_code == 200


def test_answers_only_to_its_own_address(client):
    assert client.get("/", headers={"host": "localhost:8000"}).status_code == 200
    # Another site can point its own name at 127.0.0.1 and would then read everything here.
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://127.0.0.1:3000"])
def test_other_sites_cannot_change_anything(client, origin):
    send = {"files": {"file": ("a.mp4", b"x")}, "headers": {"origin": origin}}
    assert client.post("/api/jobs", **send).status_code == 403
    assert not page.jobs
    assert client.get("/", headers={"origin": origin}).status_code == 200


def test_its_own_pages_can(client, monkeypatch):
    monkeypatch.setattr(page.pipeline, "process", fake)
    r = client.post("/api/jobs", files={"file": ("a.mp4", b"x")}, headers={"origin": "http://127.0.0.1"})
    assert r.status_code == 201
    wait(client, r.json()["id"])
