import shutil

import numpy as np
import pytest

from match_vision.clips import players

ROWS = (80, 740)


@pytest.fixture
def looked(tmp_path, monkeypatch):
    """Every call that reached the model; in its place, each call gives a new number."""
    monkeypatch.chdir(tmp_path)
    calls = []

    def detect(video, rows, model, imgsz, progress):
        calls.append((video, rows, model, imgsz))
        return np.array([[len(calls), 0, 0, -1]])
    monkeypatch.setattr(players, "detect", detect)
    return calls


def film(folder, content, name="match.mp4"):
    folder.mkdir()
    (folder / name).write_bytes(content)
    return folder / name


def test_the_same_video_is_looked_at_once(looked, tmp_path):
    video = film(tmp_path / "a", b"first" * 1000)
    first = players.detect_once(video, ROWS, "yolo.pt")
    np.testing.assert_array_equal(players.detect_once(video, ROWS, "yolo.pt"), first)
    moved = tmp_path / "other name.mp4"
    shutil.copyfile(video, moved)
    np.testing.assert_array_equal(players.detect_once(moved, ROWS, "yolo.pt"), first)
    assert len(looked) == 1


def test_another_video_with_the_same_name_is_looked_at_again(looked, tmp_path):
    a = film(tmp_path / "a", b"first" * 1000)
    b = film(tmp_path / "b", b"other" * 1000)  # the same length too
    assert players.detect_once(a, ROWS, "yolo.pt")[0, 0] == 1
    assert players.detect_once(b, ROWS, "yolo.pt")[0, 0] == 2
    assert players.detect_once(a, ROWS, "yolo.pt")[0, 0] == 1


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
    players.detect_once(video, ROWS, model)
    players.detect_once(video, ROWS, model, imgsz=640)
    players.detect_once(video, (77, 739), model)
    players.detect_once(video, ROWS, retrained)
    assert len(looked) == 4


def test_people_at_the_far_touchline_do_not_move_the_average():
    playing, standing = [[63.0, 30], [84, 40]], [[10.5, 0.4], [10.5, 1.9]]
    x = players.average_x([np.array(playing + standing), np.array(standing), np.empty((0, 2))])
    np.testing.assert_allclose(x, [0.7, np.nan, np.nan])
    everybody = players.average_x([np.array(playing + standing)], far_line=-1)
    np.testing.assert_allclose(everybody, [0.4])


def test_a_player_just_inside_the_far_touchline_counts():
    np.testing.assert_allclose(players.average_x([np.array([[52.5, players.FAR_LINE]])]), [0.5])
