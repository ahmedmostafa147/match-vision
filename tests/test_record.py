import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from evaluate_camera import same_fit
from evaluate_count import main as evaluate_count
from match_vision.clips.matches import Match
from record import add_json, save


def parse(*words: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgsz", type=int, default=640)
    add_json(parser)
    return parser.parse_args(words)


def test_saves_the_result_with_settings_nobody_typed(tmp_path):
    video, out = tmp_path / "v.mp4", tmp_path / "new" / "r.json"
    video.write_bytes(b"video")
    result = {"found": np.int64(3), "error": np.float32(.5), "each": np.arange(2), "file": Path("a/b")}
    save(parse("--json", str(out)), result, video, tmp_path / "missing.mp4", "rtsp://camera")
    saved = json.loads(out.read_text(encoding="utf8"))
    assert saved["result"] == {"found": 3, "error": .5, "each": [0, 1], "file": "a/b"}
    made = saved["made_with"]
    assert made["settings"] == {"imgsz": 640} and list(made["inputs"]) == [video.as_posix()]
    assert made["packages"]["numpy"] == np.__version__ and made["time"]


def test_another_input_file_is_seen(tmp_path):
    video, seen = tmp_path / "v.mp4", []
    for content in (b"one", b"two"):
        video.write_bytes(content)
        save(parse("--json", str(tmp_path / "r.json")), {}, video)
        seen.append(json.loads((tmp_path / "r.json").read_text(encoding="utf8"))["made_with"]["inputs"])
    assert seen[0] != seen[1]


def test_saves_nothing_unless_asked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save(parse(), {"found": 3})
    assert not list(tmp_path.iterdir())


def test_a_count_keeps_how_it_was_made(tmp_path, monkeypatch, capsys):
    rows = "time_s,class,direction\n1.0,car,in\n2.0,bus,out\n"
    (tmp_path / "truth.csv").write_text(rows + "3.0,car,in\n", encoding="utf8")
    (tmp_path / "events.csv").write_text(rows, encoding="utf8")
    (tmp_path / "summary.json").write_text('{"made_with": {"settings": {"imgsz": 960}}}', encoding="utf8")
    monkeypatch.setattr("sys.argv", ["evaluate_count.py", "--truth", str(tmp_path / "truth.csv"),
                                     "--pred", str(tmp_path / "events.csv"), "--json", str(tmp_path / "r.json")])
    evaluate_count()
    result = json.loads((tmp_path / "r.json").read_text(encoding="utf8"))["result"]
    assert (result["matched"], result["missed"], result["extra"]) == (2, 1, 0)
    assert result["count_made_with"]["settings"]["imgsz"] == 960
    assert "matched 2/3" in capsys.readouterr().out


@pytest.mark.parametrize("moved, same", [(0, True), (.01, True), (3, False)])
def test_pictures_of_another_calibration_are_not_used(tmp_path, moved, same):
    fit = np.array([[10., 20], [50, 30]])
    np.savez(tmp_path / "with.npz", fit=fit + moved)
    np.savez(tmp_path / "old.npz", h=np.eye(3))
    assert same_fit(tmp_path / "with.npz", fit) == same
    assert not same_fit(tmp_path / "old.npz", fit)


def test_a_match_remembers_its_limits(tmp_path):
    Match(tmp_path, tmp_path / "v.mp4", tmp_path / "k.json", 10, [], "t", {"enter": .7}).save()
    assert Match.load(tmp_path).limits == {"enter": .7}
    old = json.loads((tmp_path / "clips.json").read_text(encoding="utf8"))
    del old["limits"]  # a match made before limits were kept
    (tmp_path / "clips.json").write_text(json.dumps(old), encoding="utf8")
    assert Match.load(tmp_path).limits == {}
