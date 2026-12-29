"""Count vehicles by hand: press a key when a vehicle's CENTER crosses the line.

    python tools/label_count.py --source data/raw/street.mp4 --out data/processed/street_truth.csv
Do this before looking at the model's result. Use the same --line or --config for both.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from match_vision.config import Counting, parse
from match_vision.counting.reader import seconds

KEYS = {"c": "car", "m": "motorcycle", "b": "bus", "t": "truck", "y": "bicycle",
        "k": "tuktuk", "i": "microbus"}
HELP = "small = IN, CAPITAL = OUT | " + " ".join(f"{k}:{v}" for k, v in KEYS.items())
HELP2 = "space: pause | u: undo | a: back 2s | q: save and quit"


class Line:
    """The line to cross and an arrow to its "in" side, on the picture as it is shown."""

    def __init__(self, line: tuple[float, float, float, float], size: tuple[int, int]) -> None:
        x1, y1, x2, y2 = (round(v * s) for v, s in zip(line, size * 2))
        length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
        self.ends = (x1, y1), (x2, y2)
        self.mid = ((x1 + x2) // 2, (y1 + y2) // 2)
        # The "in" side is where counter.side() is positive.
        self.tip = (round(self.mid[0] - (y2 - y1) * 60 / length), round(self.mid[1] + (x2 - x1) * 60 / length))


def draw(frame: np.ndarray, size: tuple[int, int], line: Line, now: float, events: list) -> np.ndarray:
    view = cv2.resize(frame, size)
    cv2.line(view, *line.ends, (0, 255, 255), 2)
    cv2.arrowedLine(view, line.mid, line.tip, (0, 255, 0), 3)
    cv2.putText(view, "IN", line.tip, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    last = " ".join(events[-1][1:]) + f" @{events[-1][0]}" if events else "-"
    cv2.rectangle(view, (0, 0), (size[0], 85), (0, 0, 0), -1)
    for i, text in enumerate((HELP, HELP2, f"{now:.1f}s  n={len(events)}  last: {last}")):
        cv2.putText(view, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return view


def label(cap: cv2.VideoCapture, frame: np.ndarray, where: tuple, speed: float) -> tuple[list, float]:
    """Show the video and note every key. Returns the crossings, and the time where the user stopped."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = 1280, round(frame.shape[0] * 1280 / frame.shape[1])
    line, events = Line(where, size), []
    ok, index, paused, at = True, 0, False, 0.0
    while ok:
        start, now = time.perf_counter(), round(at, 2)
        cv2.imshow("Manual count", draw(frame, size, line, now, events))
        spent = (time.perf_counter() - start) * 1e3
        key = cv2.waitKey(30 if paused else max(1, round(1000 / fps / speed - spent))) & 0xFF
        char = chr(key) if key != 0xFF else ""
        if char == "q":
            break
        if char == " ":
            paused = not paused
        elif char == "u" and events:
            events.pop()
        elif char == "a":
            index = max(0, index - round(2 * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            at = seconds(cap, -1 / fps, fps)
            continue
        elif char and char.lower() in KEYS:
            events.append((now, KEYS[char.lower()], "in" if char.islower() else "out"))
        if not paused:
            ok, frame = cap.read()
            index += 1
            at = seconds(cap, at, fps) if ok else at
    return events, at


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--speed", type=float, default=0.5, help="playback speed")
    args, settings = parse(p, Counting, only=("line",))

    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} already exists; choose another name")
    cap = cv2.VideoCapture(args.source)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Cannot read the video")
    events, at = label(cap, frame, settings.line, args.speed)
    cap.release()
    cv2.destroyAllWindows()

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["time_s", "class", "direction"], *sorted(events)])
    print(f"{len(events)} crossings -> {out}  (stopped at {at:.1f}s)")


if __name__ == "__main__":
    main()
