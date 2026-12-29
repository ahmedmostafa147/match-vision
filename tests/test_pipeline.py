"""The real loop of pipeline.py on small videos made here, with a model that needs no weights."""
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from match_vision.config import Counting
from match_vision.counting import pipeline
from match_vision.counting.reader import read_frames
from match_vision.detection import yolo


def film(path, times: list[float]) -> str:
    """A video whose frames are shown at these times, as phones and streams make them."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30, options={"bf": "0"})
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = 64, 48, "yuv420p"
        stream.time_base = coder.time_base = Fraction(1, 1000)
        for t in times:
            frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = round(t * 1000), Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return str(path)


class Model:
    """One car that goes down the picture, a step in every frame."""
    names, step, last = {2: "car"}, 4, None

    def __init__(self, _path: str) -> None:
        self.n, Model.last = 0, self

    def track(self, frame: np.ndarray, **settings) -> list:
        y, self.n, self.settings = self.n * self.step, self.n + 1, settings
        boxes = SimpleNamespace(xyxy=torch.tensor([[20., y - 1, 30, y + 1]]), id=torch.tensor([7.]),
                                cls=torch.tensor([2.]))
        return [SimpleNamespace(boxes=boxes, names=self.names, plot=lambda **_: frame.copy())]


@pytest.fixture(autouse=True)
def no_weights(monkeypatch):
    monkeypatch.setattr(yolo, "load", Model)


@pytest.mark.parametrize("threaded", [True, False])
def test_a_crossing_has_the_time_of_its_picture(tmp_path, threaded):
    slow = [i / 10 for i in range(5)]  # 10 frames per second, then 50
    times = slow + [.5 + i / 50 for i in range(25)]
    seen = list(pipeline.process(film(tmp_path / "v.mp4", times), Counting(width=64), threaded))
    assert [r.time_s for r in seen] == pytest.approx(times, abs=.002)
    (crossing,) = [(r.index, e) for r in seen for e in r.events]
    assert crossing[1].time_s == pytest.approx(times[crossing[0]], abs=.01)


class Camera:
    """A source that does not know the time of its pictures, like some webcams."""

    def __init__(self, positions: list[float]) -> None:
        self.positions, self.now = iter(positions), 0.

    def read(self):
        self.now = next(self.positions, None)
        return self.now is not None, np.zeros((4, 4, 3), np.uint8)

    def get(self, _what: int) -> float:
        return self.now


@pytest.mark.parametrize("positions, times", [
    ([0, 0, 0, 0], [0, .1, .2, .3]),  # never says
    ([0, 100, 100, 300], [0, .1, .2, .3]),  # says the same twice
    ([0, 100, float("nan"), 400], [0, .1, .2, .4])])
def test_time_always_goes_forward(positions, times):
    assert [t for t, _ in read_frames(Camera(positions), (4, 4), 10)] == pytest.approx(times)


def test_precision_is_given_to_the_model_only_on_a_gpu(tmp_path, monkeypatch):
    video = film(tmp_path / "v.mp4", [0, .1])
    for gpu, asked, given in ((True, 16, 16), (True, 32, 32), (False, 16, 32)):
        monkeypatch.setattr(torch.cuda, "is_available", lambda gpu=gpu: gpu)
        list(pipeline.process(video, Counting(width=64, precision=asked)))
        assert Model.last.settings["quantize"] == given
