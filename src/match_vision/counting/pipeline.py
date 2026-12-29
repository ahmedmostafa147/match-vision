"""Video in, counted and annotated frames out. Shared by the commands and the server."""
import csv
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from match_vision.config import USUAL, Counting
from match_vision.counting.counter import LineCounter
from match_vision.counting.reader import prefetch, read_frames
from match_vision.detection import yolo


@dataclass
class Event:
    time_s: float
    track_id: int
    cls: str
    direction: str


@dataclass
class FrameResult:
    index: int
    total: int  # 0 when unknown (webcam, stream)
    video_fps: float
    image: np.ndarray
    events: list[Event]  # crossings in this frame only
    ms: dict[str, float] = field(default_factory=dict)  # time per stage
    time_s: float = 0.0  # in the video


def size_of(cap: cv2.VideoCapture) -> tuple[float, float]:
    if not cap.isOpened():
        raise ValueError("Cannot open video source")
    size = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not all(size):
        raise ValueError("Video has no readable frames")
    return size


def crossed(counter: LineCounter, result, time_s: float) -> list[Event]:
    """The vehicles that crossed the line since the last picture."""
    events, boxes = [], result.boxes
    if boxes.id is None:  # nobody is tracked in this picture
        return events
    for (x1, y1, x2, y2), track, cls in zip(boxes.xyxy.tolist(), boxes.id.int().tolist(), boxes.cls.int().tolist()):
        name = result.names[cls]
        direction = counter.update(track, name, ((x1 + x2) / 2, (y1 + y2) / 2))
        if direction:
            events.append(Event(round(time_s, 2), track, name, direction))
    return events


def process(source: str, settings: Counting = USUAL.counting, threaded: bool = True) -> Iterator[FrameResult]:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    frames = None
    try:
        src_w, src_h = size_of(cap)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        line, w = settings.line, settings.width
        h = round(src_h * w / src_w / 2) * 2
        start, end = (line[0] * w, line[1] * h), (line[2] * w, line[3] * h)
        counter = LineCounter(start, end)
        model = yolo.load(settings.model)  # a new one per video, so track IDs start fresh
        frames = read_frames(cap, (w, h), fps)
        if threaded:
            frames = prefetch(frames)
        index, t0 = 0, time.perf_counter()
        for time_s, frame in frames:
            t1 = time.perf_counter()
            result = yolo.track(model, frame, settings.imgsz, settings.conf, settings.precision)
            t2 = time.perf_counter()
            events = crossed(counter, result, time_s)
            view = result.plot(line_width=2)
            cv2.line(view, tuple(map(int, start)), tuple(map(int, end)), (0, 255, 255), 3)
            t3 = time.perf_counter()
            ms = {"read": (t1 - t0) * 1e3, "model": (t2 - t1) * 1e3, "draw": (t3 - t2) * 1e3}
            yield FrameResult(index, total, fps, view, events, ms, time_s)
            index, t0 = index + 1, time.perf_counter()
    finally:
        if frames is not None:
            frames.close()  # stop the reader before releasing the video it reads
        cap.release()


def save(frames: Iterator[FrameResult], out: Path, show: Callable[[np.ndarray], bool] = lambda _: True) -> dict:
    """Write annotated.mp4 and events.csv, and return the counts. `show` sees each picture; False stops."""
    counts, events, n, writer = {"in": Counter(), "out": Counter()}, [], 0, None
    began = time.perf_counter()
    try:
        for frame in frames:
            n += 1
            for e in frame.events:
                counts[e.direction][e.cls] += 1
                events.append([e.time_s, e.track_id, e.cls, e.direction])
            for i, way in enumerate(counts):
                cv2.putText(frame.image, f"{way.upper()}: {counts[way].total()}", (20, 45 + 40 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            if writer is None:
                h, w = frame.image.shape[:2]
                writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         frame.video_fps, (w, h))
            writer.write(frame.image)
            if not show(frame.image):
                break
    finally:
        if writer is not None:
            writer.release()
    if not n:
        raise ValueError("Video has no readable frames")
    fps = round(n / (time.perf_counter() - began), 1)
    with open(out / "events.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["time_s", "track_id", "class", "direction"], *events])
    return {"task": "count", "frames": n, "pipeline_fps": fps, **{way: dict(c) for way, c in counts.items()}}
