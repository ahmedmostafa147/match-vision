"""Find the players of a panoramic match video: where in the image, and where on the pitch."""
import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from etv.panorama import Panorama
from etv.pitch import LENGTH, WIDTH

log = logging.getLogger(__name__)

HZ = 5  # images looked at per second
LEAST = 0.1  # confidence; on_pitch() chooses again, so this only has to be low enough
PIECE = 1024 ** 2
gpu = threading.Lock()  # a 4 GB card handles one video at a time
Progress = Callable[[int, int], None]  # images done, images in the video


def log_progress(done: int, total: int) -> None:
    if done % 500 == 0 or done == total:
        log.info("%d of %d", done, total)


def detect(video: Path, rows: tuple[int, int], model: str = "models/yolo11n.pt", imgsz: int = 4096,
           progress: Progress = log_progress) -> np.ndarray:
    """One row per person: image number, foot x, foot y, confidence. `rows` is Panorama.crop().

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
                boxes = yolo.predict(capture.retrieve()[1][slice(*rows)], imgsz=imgsz, conf=LEAST,
                                     classes=[0], quantize=32, max_det=300, verbose=False)[0].boxes
                b = boxes.xyxy.cpu().numpy()
                found.append(np.c_[np.full(len(b), n), (b[:, 0] + b[:, 2]) / 2,
                                   b[:, 3] + rows[0], boxes.conf.cpu().numpy()])
                progress(min(n + 1, total), total)
    finally:
        capture.release()
    return np.concatenate([[[last + 1, 0, 0, -1]], *found])  # first row: how many images


def fingerprint(path: Path) -> str:
    """Tells files apart by what is in them, so a video may be moved or renamed.

    A half of a match is 3.5 GB, so only its size and a piece of its start, middle and end are read.
    """
    size = Path(path).stat().st_size
    seen = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        for at in (0, (size - PIECE) // 2, size - PIECE):
            f.seek(max(0, at))
            seen.update(f.read(PIECE))
    return seen.hexdigest()


def detect_once(video: Path, rows: tuple[int, int], model: str = "models/yolo11n.pt", imgsz: int = 4096,
                progress: Progress = log_progress) -> np.ndarray:
    """detect(), saved in runs/ so that only the first call for a video is slow.

    The file is named after everything that changes the result, so it is never used for another
    video, model or setting. What it was made with is written beside it.
    """
    made_with = {"video": fingerprint(video), "imgsz": imgsz, "rows": list(rows), "hz": HZ, "conf": LEAST,
                 # Ultralytics downloads its own models, so the file may not be here yet.
                 "model": fingerprint(model) if Path(model).is_file() else str(model)}
    key = hashlib.sha256(json.dumps(made_with, sort_keys=True).encode()).hexdigest()[:16]
    saved = Path("runs") / f"players_{key}.npy"
    if saved.exists():
        log.info("using the players saved in %s", saved)
    else:
        log.info("looking for players in %s", Path(video).name)
        saved.parent.mkdir(exist_ok=True)
        part = saved.with_suffix(".part.npy")
        np.save(part, detect(video, rows, model, imgsz, progress))
        saved.with_suffix(".json").write_text(
            json.dumps({"name": Path(video).name} | made_with, ensure_ascii=False, indent=1), encoding="utf8")
        os.replace(part, saved)
    return np.load(saved)


def read_pitch(keypoints: Path, size: tuple[int, int] = (4096, 1080)) -> Panorama:
    """Keypoints file: {"(x metres, y metres)": [x pixel, y pixel], ...}."""
    points = json.loads(Path(keypoints).read_text(encoding="utf8"))
    metres = [[float(v) for v in k.strip("()").split(",")] for k in points]
    return Panorama(np.array(list(points.values())), np.array(metres), size)


def on_pitch(rows: np.ndarray, pitch: Panorama,
             conf: float = 0.25) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """People standing on the pitch, per image: their pixels, and their places in metres."""
    count, rows = int(rows[0, 0]), rows[1:]
    rows = rows[rows[:, 3] > conf]
    m = pitch(rows[:, 1:3])
    keep = (m[:, 0] > -1) & (m[:, 0] < LENGTH + 1) & (m[:, 1] > -1) & (m[:, 1] < WIDTH - .5)
    rows, m = rows[keep], m[keep]
    cuts = np.searchsorted(rows[:, 0], np.arange(1, count))
    return np.split(rows[:, 1:3], cuts), np.split(m, cuts)


def average_x(metres: list[np.ndarray]) -> np.ndarray:
    """The attack signal: average place along the pitch, 0..1, NaN when nobody was found."""
    return np.array([m[:, 0].mean() / LENGTH if len(m) else np.nan for m in metres])
