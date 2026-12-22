"""Decode and resize frames in a background thread, so the model never waits for the disk."""
import queue
import threading
from collections.abc import Iterator

import cv2
import numpy as np


def read_frames(cap: cv2.VideoCapture, size: tuple[int, int]) -> Iterator[np.ndarray]:
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield cv2.resize(frame, size)


def prefetch(frames: Iterator[np.ndarray], maxsize: int = 4) -> Iterator[np.ndarray]:
    """Run `frames` in a thread. The queue is bounded, so a slow model can't fill the RAM."""
    q: queue.Queue = queue.Queue(maxsize)
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def work() -> None:
        error = None
        try:
            for frame in frames:
                if not put((frame, None)):
                    return
        except Exception as exc:  # hand it to the consumer
            error = exc
        put((None, error))  # end marker

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        while True:
            frame, error = q.get()
            if error:
                raise error
            if frame is None:
                return
            yield frame
    finally:  # also runs when the consumer stops early
        stop.set()
        thread.join()
