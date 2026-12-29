import shutil

import numpy as np
import pytest

from etv import players


@pytest.fixture
def looked(tmp_path, monkeypatch):
    """Every call that reached the model; in its place, each call gives a new number."""
    monkeypatch.chdir(tmp_path)
    calls = []

    def detect(video, model, imgsz, rows, progress):
        calls.append((video, model, imgsz, rows))
        return np.array([[len(calls), 0, 0, -1]])
    monkeypatch.setattr(players, "detect", detect)
    return calls


def film(folder, content, name="match.mp4"):
    folder.mkdir()
    (folder / name).write_bytes(content)
    return folder / name


def test_the_same_video_is_looked_at_once(looked, tmp_path):
    video = film(tmp_path / "a", b"first" * 1000)
    first = players.detect_once(video, "yolo.pt")
    np.testing.assert_array_equal(players.detect_once(video, "yolo.pt"), first)
    moved = tmp_path / "other name.mp4"
    shutil.copyfile(video, moved)
    np.testing.assert_array_equal(players.detect_once(moved, "yolo.pt"), first)
    assert len(looked) == 1


def test_another_video_with_the_same_name_is_looked_at_again(looked, tmp_path):
    a = film(tmp_path / "a", b"first" * 1000)
    b = film(tmp_path / "b", b"other" * 1000)  # the same length too
    assert players.detect_once(a, "yolo.pt")[0, 0] == 1
    assert players.detect_once(b, "yolo.pt")[0, 0] == 2
    assert players.detect_once(a, "yolo.pt")[0, 0] == 1


def test_a_change_anywhere_in_a_large_video_is_seen(tmp_path):
    content = bytearray(5 * players.PIECE)
    seen = {players.fingerprint(film(tmp_path / "a", content))}
    for at in (0, len(content) // 2, len(content) - 1):
        content[at] = 1
        seen.add(players.fingerprint(film(tmp_path / str(at), content)))
    assert len(seen) == 4


def test_other_settings_are_looked_at_again(looked, tmp_path):
    video = film(tmp_path / "a", b"first" * 1000)
    model, retrained = film(tmp_path / "m", b"x", "yolo.pt"), film(tmp_path / "n", b"y", "yolo.pt")
    players.detect_once(video, model)
    players.detect_once(video, model, imgsz=640)
    players.detect_once(video, model, rows=(77, 739))
    players.detect_once(video, retrained)
    assert len(looked) == 4
