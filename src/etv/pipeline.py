"""Video in, counted and annotated frames out. Shared by the CLI and the API."""
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from etv.counter import LineCounter
from etv.reader import prefetch, read_frames

VEHICLES = [1, 2, 3, 5, 7]  # COCO: bicycle, car, motorcycle, bus, truck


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


def process(source: str, line: tuple[float, float, float, float] = (0, 0.6, 1, 0.6),
            model_path: str = "models/yolo11n.pt", conf: float = 0.3,
            imgsz: int = 640, width: int = 1280,
            threaded: bool = True, precision: int = 32) -> Iterator[FrameResult]:
    """Line coordinates are fractions of the frame (0 to 1). `precision`: bits, 16 or 32, on a GPU."""
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    frames = None
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video source")
        src_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        src_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not src_w or not src_h:
            raise ValueError("Video has no readable frames")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        w, h = width, round(src_h * width / src_w / 2) * 2
        start, end = (line[0] * w, line[1] * h), (line[2] * w, line[3] * h)
        counter = LineCounter(start, end)
        model = YOLO(model_path)  # a new model per video, so track IDs start fresh
        frames = read_frames(cap, (w, h), fps)
        if threaded:
            frames = prefetch(frames)
        index, t0 = 0, time.perf_counter()
        for time_s, frame in frames:
            t1 = time.perf_counter()
            # Frames arrive one at a time, so persist=True keeps the tracker's memory.
            result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                 classes=VEHICLES, conf=conf, imgsz=imgsz,
                                 quantize=precision if torch.cuda.is_available() else 32,
                                 verbose=False)[0]
            t2 = time.perf_counter()
            events = []
            boxes = result.boxes
            if boxes.id is not None:
                for box, tid, cls in zip(boxes.xyxy.tolist(), boxes.id.int().tolist(),
                                         boxes.cls.int().tolist()):
                    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                    name = result.names[cls]
                    direction = counter.update(tid, name, center)
                    if direction:
                        events.append(Event(round(time_s, 2), tid, name, direction))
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
