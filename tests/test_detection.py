import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from match_vision.detection import onnx, yolo


class Network:
    """Remembers what it was asked, and finds two people."""

    def predict(self, image, **asked):
        self.asked = asked
        boxes = SimpleNamespace(xyxy=torch.tensor([[1., 2, 3, 4], [5, 6, 7, 8]]), conf=torch.tensor([.9, .4]))
        return [SimpleNamespace(boxes=boxes)]


def test_one_row_for_each_person():
    network = Network()
    found = yolo.people(network, np.zeros((4, 4, 3), np.uint8), 640, .25, 300)
    np.testing.assert_allclose(found, [[1, 2, 3, 4, .9], [5, 6, 7, 8, .4]], atol=1e-6)
    assert network.asked["classes"] == [0] and network.asked["quantize"] == 32
    assert "device" not in network.asked  # the library chooses, unless it is told


def test_the_server_looks_like_the_public_page(monkeypatch):
    network = Network()
    monkeypatch.setattr(yolo, "_on_cpu", lambda: network)
    assert yolo.people_in_picture(np.zeros((4, 4, 3), np.uint8)).tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    asked = {k: network.asked[k] for k in ("imgsz", "conf", "max_det", "device")}
    assert asked == {"imgsz": onnx.SIDE, "conf": onnx.SURE, "max_det": onnx.MOST, "device": "cpu"}


def test_the_detector_is_not_loaded_before_it_is_needed():
    """It takes seconds, so a page or a --help must not wait for it."""
    code = "import sys, match_vision.api; print([m for m in ('torch', 'ultralytics') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
