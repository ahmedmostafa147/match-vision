"""Find the players of a panoramic match video: where in the image, and where on the pitch."""
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from etv.pitch import Pitch

HZ = 5  # images looked at per second
ROWS = (80, 740)  # the part of a SoccerTrack panorama that holds the pitch
gpu = threading.Lock()  # a 4 GB card handles one video at a time
Progress = Callable[[int, int], None]  # images done, images in the video


def print_progress(done: int, total: int) -> None:
    if done % 500 == 0 or done == total:
        print(f"{done} of {total} images", flush=True)


def detect(video: Path, model: str = "models/yolo11n.pt", imgsz: int = 4096,
           rows: tuple[int, int] = ROWS, progress: Progress = print_progress) -> np.ndarray:
    """One row per person: image number, foot x, foot y, confidence.

    Image n is the first frame at or after n / HZ seconds. Counting frames instead would
    drift: at 24 frames per second by 2 minutes in a half. `progress` may raise to stop.
    """
    from ultralytics import YOLO
    capture, found, last = cv2.VideoCapture(str(video)), [], -1
    rate, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
    total = max(1, int(frames / rate * HZ)) if rate > 0 else 1
    try:
        with gpu:
            yolo = YOLO(model)
            while capture.grab():
                n = int(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 * HZ + 1e-6)
                if n <= last:
                    continue
                last = n
                # FP32 on purpose: FP16 gave NaN boxes at 4096 on a GTX 1650, and was slower.
                boxes = yolo.predict(capture.retrieve()[1][slice(*rows)], imgsz=imgsz, conf=0.1,
                                     classes=[0], quantize=32, max_det=300, verbose=False)[0].boxes
                b = boxes.xyxy.cpu().numpy()
                found.append(np.c_[np.full(len(b), n), (b[:, 0] + b[:, 2]) / 2,
                                   b[:, 3] + rows[0], boxes.conf.cpu().numpy()])
                progress(min(n + 1, total), total)
    finally:
        capture.release()
    return np.concatenate([[[last + 1, 0, 0, -1]], *found])  # first row: how many images


def detect_once(video: Path, model: str = "models/yolo11n.pt", imgsz: int = 4096,
                rows: tuple[int, int] = ROWS, progress: Progress = print_progress) -> np.ndarray:
    """detect(), saved in runs/ so that only the first call for a video is slow."""
    saved = Path("runs") / f"players_{Path(video).stem}_{Path(model).stem}_{imgsz}.npy"
    if not saved.exists():
        saved.parent.mkdir(exist_ok=True)
        part = saved.with_suffix(".part.npy")
        np.save(part, detect(video, model, imgsz, rows, progress))
        os.replace(part, saved)
    return np.load(saved)


def read_pitch(keypoints: Path, size: tuple[int, int] = (4096, 1080)) -> Pitch:
    """Keypoints file: {"(x metres, y metres)": [x pixel, y pixel], ...}."""
    points = json.loads(Path(keypoints).read_text(encoding="utf8"))
    metres = [[float(v) for v in k.strip("()").split(",")] for k in points]
    return Pitch(np.array(list(points.values())), np.array(metres), size)


def on_pitch(rows: np.ndarray, pitch: Pitch,
             conf: float = 0.25) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """People standing on the pitch, per image: their pixels, and their places in metres."""
    count, rows = int(rows[0, 0]), rows[1:]
    rows = rows[rows[:, 3] > conf]
    m = pitch(rows[:, 1:3])
    keep = (m[:, 0] > -1) & (m[:, 0] < 106) & (m[:, 1] > -1) & (m[:, 1] < 67.5)
    rows, m = rows[keep], m[keep]
    cuts = np.searchsorted(rows[:, 0], np.arange(1, count))
    return np.split(rows[:, 1:3], cuts), np.split(m, cuts)


def average_x(metres: list[np.ndarray]) -> np.ndarray:
    """The attack signal: average place along the pitch, 0..1, NaN when nobody was found."""
    return np.array([m[:, 0].mean() / 105 if len(m) else np.nan for m in metres])
