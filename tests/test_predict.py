import cv2
import numpy as np
import pytest

from match_vision import predict as p
from match_vision.config import USUAL, Counting, Settings


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A picture, a video by its name only, a detector by its name only."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    for name in (p.MODEL, "a.mp4", "k.json", "broken.jpg"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "لقطة.png").write_bytes(cv2.imencode(".png", np.zeros((60, 80, 3), np.uint8))[1].tobytes())
    monkeypatch.setattr(p, "people_in_picture", lambda image: np.zeros((0, 4)))
    return tmp_path


@pytest.mark.parametrize("file, more, said", [
    ("gone.jpg", {}, "no file gone.jpg"),
    ("a.mp4", {"keypoints": "gone.json"}, "no file gone.json"),
    ("a.mp4", {"attacker": 3}, "for a picture"),
    ("لقطة.png", {"keypoints": "k.json"}, "not for a picture"),
    ("لقطة.png", {"defender": 1}, "needs --attacker"),
    ("broken.jpg", {}, "not a picture"),
    ("a.mp4", {}, "Cannot open video")])
def test_a_mistake_is_said_in_words(files, file, more, said):
    more = {k: files / v if k == "keypoints" else v for k, v in more.items()}
    with pytest.raises(ValueError, match=said.split()[-1]):
        p.predict(files / file, files / "out", USUAL, **more)


def test_a_missing_detector_is_not_fetched_unseen(files):
    with pytest.raises(ValueError, match="download.py"):
        p.predict(files / "a.mp4", None, Settings(counting=Counting(model="models/other.pt")))


def test_review_decisions_are_not_overwritten(files):
    made = files / "runs/clips/a"
    made.mkdir(parents=True)
    (made / "clips.json").write_text("{}")
    with pytest.raises(ValueError, match="review decisions"):
        p.predict(files / "a.mp4", None, USUAL, files / "k.json")


def test_no_answer_without_a_pitch(files):
    result, out = p.predict(files / "لقطة.png", None, USUAL, attacker=0)
    assert not result["sure"] and "answer" not in result and "no answer" in p.tell(result, out)
    assert sorted(f.name for f in out.iterdir()) == ["offside.jpg", "result.json"]


@pytest.mark.parametrize("verdict, gap, said", [
    ("offside", 1.2, "offside: the attacker is 1.2 m nearer to"), ("onside", -.8, "not offside: the attacker is 0.8 m further from"),
    ("close", .1, "too close to call; nearer to offside"), ("ask", 0, "--defender")])
def test_the_answer_in_words(tmp_path, verdict, gap, said):
    answer = {"verdict": verdict, "gap": gap, "margin": .7, "side": "offside", "attacker": 1, "defender": 2, "keeper": "away"}
    text = p.tell({"task": "offside", "sure": True, "people": [], "answer": answer}, tmp_path)
    assert said in text and ("goalkeeper" in text) == (verdict != "ask")
