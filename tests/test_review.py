import io
import threading
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from match_vision import api
from match_vision.clips import review
from match_vision.clips.matches import Clip, Match


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "MATCHES", tmp_path)
    review.cutting.clear()
    folder = tmp_path / "final"
    folder.mkdir()
    clips = [Clip(n, n * 100.0, n * 100.0 + 20, "left", (n * 100.0, n * 100.0 + 20), f"{n}.mp4")
             for n in (1, 2, 3)]
    for c in clips:
        (folder / c.file).write_bytes(b"clip %d" % c.id)
    Match(folder, tmp_path / "v.mp4", tmp_path / "k.json", 1000, clips).save()
    return TestClient(api.app, "http://127.0.0.1")


def fake_cut(self, clip, start, end):
    name = f"{clip.id}_{start:.0f}_{end:.0f}.mp4"
    (self.folder / name).write_bytes(b"new")
    return name


URL = "/api/matches/final"


def patch(client, clip_id, **change):
    return client.patch(f"{URL}/clips/{clip_id}", json=change)


def settled(client, clip_id):
    for _ in range(200):
        clip = client.get(URL).json()["clips"][clip_id - 1]
        if not clip["cutting"]:
            return clip
        time.sleep(0.02)
    raise AssertionError("still cutting")


def test_decisions_are_saved_on_disk(client, tmp_path):
    assert client.get("/api/matches").json() == [{"name": "final", "title": "final"}]
    assert patch(client, 2, status="keep").json()["status"] == "keep"
    patch(client, 3, status="drop")
    assert [c.status for c in Match.load(tmp_path / "final").clips] == ["new", "keep", "drop"]


def test_new_times_make_a_new_file(client, monkeypatch, tmp_path):
    monkeypatch.setattr(Match, "cut", fake_cut)
    assert patch(client, 1, start=95).json()["cutting"]
    clip = settled(client, 1)
    assert (clip["start"], clip["end"], clip["found"]) == (95, 120, [100, 120])
    assert client.get(f"{URL}/clips/1/video").content == b"new"
    time.sleep(0.05)
    assert not (tmp_path / "final" / "1.mp4").exists()


def test_decision_made_while_cutting_survives(client, monkeypatch):
    decided = threading.Event()

    def slow(self, clip, start, end):
        decided.wait(10)
        return fake_cut(self, clip, start, end)
    monkeypatch.setattr(Match, "cut", slow)
    patch(client, 1, start=95)
    patch(client, 1, status="keep")
    patch(client, 2, status="drop")
    assert patch(client, 1, start=90).status_code == 409
    assert client.get(f"{URL}/export").status_code == 409
    decided.set()
    assert settled(client, 1)["status"] == "keep"
    assert client.get(URL).json()["clips"][1]["status"] == "drop"


def test_failed_cut_keeps_the_old_clip(client, monkeypatch):
    def broken(self, clip, start, end):
        raise OSError("disk full")
    monkeypatch.setattr(Match, "cut", broken)
    patch(client, 1, start=95)
    clip = settled(client, 1)
    assert clip["error"] == "disk full" and clip["start"] == 100
    assert client.get(f"{URL}/clips/1/video").content == b"clip 1"


def test_export_has_only_the_kept_clips(client):
    assert client.get(f"{URL}/export").status_code == 409
    patch(client, 1, status="keep")
    patch(client, 2, status="drop")
    with zipfile.ZipFile(io.BytesIO(client.get(f"{URL}/export").content)) as z:
        assert sorted(z.namelist()) == ["1.mp4", "clips.csv"]
        assert "1.mp4,100.0,120.0,left" in z.read("clips.csv").decode()


def test_rejects_bad_input(client):
    for change in ({"start": 119}, {"end": 99}, {"start": -5}, {"end": 400}, {"status": "maybe"}):
        assert patch(client, 1, **change).status_code == 422
    assert patch(client, 3, end=1001).status_code == 422
    assert patch(client, 9, status="keep").status_code == 404
    assert client.get("/api/matches/nope").status_code == 404
    assert client.get("/api/matches/..%2Ffinal").status_code == 404


def test_page_loads_and_videos_can_be_skipped_through(client):
    assert client.get("/review").status_code == 200
    part = client.get(f"{URL}/clips/1/video", headers={"Range": "bytes=0-3"})
    assert part.status_code == 206 and part.content == b"clip"
