"""Decode and resize frames in a background thread, so the model never waits for the disk."""
import queue
import threading
from collections.abc import Iterator

import cv2
import numpy as np


def seconds(cap: cv2.VideoCapture, last: float, fps: float) -> float:
    """When the picture just read is shown. `last` is the answer for the one before it.

    Phones and streams do not keep a steady rate, so the number of the picture does not tell.
    A source that does not know its time, like some webcams, is taken to be steady.
    """
    now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    return now if now > last else last + 1 / fps


def read_frames(cap: cv2.VideoCapture, size: tuple[int, int],
                fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Each picture with its time in seconds."""
    at = -1 / fps
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        at = seconds(cap, at, fps)
        yield at, cv2.resize(frame, size)


def prefetch(frames: Iterator, maxsize: int = 4) -> Iterator:  # noqa: C901 - three short parts that share a queue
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
