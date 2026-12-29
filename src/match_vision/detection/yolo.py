"""YOLO through its own library: the only place that calls it, for all three programs.

Everything is FP32 unless asked otherwise. On a GTX 1650 FP16 was slower, and gave NaN boxes at
imgsz 4096. The library is imported at the first use, because that takes seconds.
"""
import threading
from functools import cache

import numpy as np

from match_vision.config import MODEL
from match_vision.detection.onnx import MOST, SIDE, SURE

PERSON = 0  # classes of COCO
VEHICLES = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
gpu = threading.Lock()  # a 4 GB card handles one video at a time
cpu = threading.Lock()


def load(model: str = MODEL):
    """A new network. It keeps the memory of track(), so every video needs its own."""
    from ultralytics import YOLO
    return YOLO(model)


def people(network, image: np.ndarray, imgsz: int, conf: float, most: int, **where) -> np.ndarray:
    """One row per person, the surest first: x1, y1, x2, y2, confidence."""
    found = network.predict(image, imgsz=imgsz, conf=conf, classes=[PERSON], quantize=32,
                            max_det=most, verbose=False, **where)[0].boxes
    return np.c_[found.xyxy.cpu().numpy(), found.conf.cpu().numpy()]


def track(network, image: np.ndarray, imgsz: int, conf: float, precision: int):
    """The vehicles of the next picture of a video, with the numbers they had in the one before."""
    import torch
    # Pictures arrive one at a time, so persist=True keeps the tracker's memory.
    return network.track(image, persist=True, tracker="bytetrack.yaml", classes=VEHICLES, conf=conf, imgsz=imgsz,
                         quantize=precision if torch.cuda.is_available() else 32, verbose=False)[0]


@cache
def _on_cpu():
    return load()


def people_in_picture(image: np.ndarray) -> np.ndarray:
    """x1, y1, x2, y2 of everybody in one picture, as the public page finds them with onnx.py.

    On the CPU, so that it also works while the graphics card is busy with a match.
    """
    with cpu:
        return people(_on_cpu(), image, SIDE, SURE, MOST, device="cpu")[:, :4].astype(float)
