"""Every program from a file to its result, with the real detector. Only the films are made here.

They need models/yolo11n.pt (tools/download.py). Without it they are skipped, but never in CI: there a
missing detector must be seen.
"""
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from match_vision.config import MODEL, Counting, Players, Settings
from match_vision.offside.scene import read
from match_vision.pitch import LANDMARKS, turn_y
from match_vision.predict import predict

ROOT = Path(__file__).resolve().parents[1]
SHOT = ROOT / "web/example/now.jpg"
pytestmark = pytest.mark.skipif(not (ROOT / MODEL).is_file() and "CI" not in os.environ,
                                reason="no detector: python tools/download.py")
SETTINGS = Settings(counting=Counting(model=str(ROOT / MODEL)), players=Players(model=str(ROOT / MODEL)))


def film(path: Path, pictures, rate: int) -> Path:
    with av.open(str(path), "w") as out:
        stream = None
        for picture in pictures:
            if stream is None:
                stream = out.add_stream("libx264", rate=rate)
                c = stream.codec_context
                c.width, c.height, c.pix_fmt, c.time_base = picture.shape[1], picture.shape[0], "yuv420p", Fraction(1, rate)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")))
        out.mux(stream.encode())
    return path


def command(*words) -> str:
    done = subprocess.run([sys.executable, "-m", "match_vision", "predict", *map(str, words)],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf8")
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_offside_in_two_steps(tmp_path):
    assert "--attacker" in command(SHOT, "--out", tmp_path)
    first = json.loads((tmp_path / "result.json").read_text(encoding="utf8"))
    x, y = json.loads((SHOT.with_name("marks.json")).read_text(encoding="utf8"))["attacker"][0]
    (attacker,) = [p["id"] for p in first["people"] if p["box"][0] - 5 < x < p["box"][2] + 5 and p["box"][1] < y < p["box"][3] + 5]
    said = command(SHOT, "--attacker", attacker, "--out", tmp_path)
    assert said.startswith("offside: ")
    answer = json.loads((tmp_path / "result.json").read_text(encoding="utf8"))["answer"]
    assert answer["verdict"] == "offside" and answer["gap"] == pytest.approx(2.9, abs=.5)  # as on the public page
    assert cv2.imread(str(tmp_path / "offside.jpg")).shape == cv2.imread(str(SHOT)).shape


def test_a_bus_that_crosses_the_line_is_counted_once(tmp_path):
    from ultralytics.utils import ASSETS
    street = cv2.imread(str(ASSETS / "bus.jpg"))
    down = [cv2.warpAffine(street, np.float32([[1, 0, 0], [0, 1, 10 * n]]), street.shape[1::-1]) for n in range(36)]
    result, out = predict(film(tmp_path / "street.mp4", down, 25), tmp_path / "out", SETTINGS)
    assert result["frames"] == 36 and result["in"] | result["out"] == {"bus": 1}
    assert (out / "events.csv").read_text().count("bus") == 1
    assert cv2.VideoCapture(str(out / "annotated.mp4")).get(cv2.CAP_PROP_FRAME_COUNT) == 36


def test_an_attack_is_cut_out_of_a_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the players are saved in runs/
    shot = cv2.imread(str(SHOT))
    camera = read(shot, np.zeros((0, 4))).camera
    # What a user would mark: the places of the pitch that this camera sees, or nearly
    spots = {xy: camera.pixels(turn_y([xy]))[0] for _, xy in LANDMARKS.values()}
    marked = {str(xy): p.tolist() for xy, p in spots.items() if abs(p[0] - 640) < 1800 and 0 < p[1] < 1100}
    (tmp_path / "keypoints.json").write_text(json.dumps(marked), encoding="utf8")
    video = film(tmp_path / "match.mp4", [shot] * 40, 10)  # everybody is near the left goal
    result, out = predict(video, None, SETTINGS, tmp_path / "keypoints.json")
    (clip,) = result["clips"]
    assert clip["side"] == "left" and out == Path("runs/clips/match")
    with av.open(str(out / clip["file"])) as v:
        assert sum(1 for _ in v.decode(video=0)) == pytest.approx(40, abs=2)
