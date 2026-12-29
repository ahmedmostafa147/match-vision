"""Count vehicles by hand: press a key when a vehicle's CENTER crosses the line.

    python tools/label_count.py --source data/raw/street.mp4 --out data/processed/street_truth.csv
Do this before looking at the model's result. Use the same --line for both.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

from etv.reader import seconds

KEYS = {"c": "car", "m": "motorcycle", "b": "bus", "t": "truck", "y": "bicycle",
        "k": "tuktuk", "i": "microbus"}
HELP = "small = IN, CAPITAL = OUT | " + " ".join(f"{k}:{v}" for k, v in KEYS.items())
HELP2 = "space: pause | u: undo | a: back 2s | q: save and quit"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--line", type=float, nargs=4, default=[0, 0.6, 1, 0.6],
                   metavar=("X1", "Y1", "X2", "Y2"), help="line as fractions of the frame")
    p.add_argument("--speed", type=float, default=0.5, help="playback speed")
    args = p.parse_args()

    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} already exists; choose another name")
    cap = cv2.VideoCapture(args.source)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Cannot read the video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = 1280, round(frame.shape[0] * 1280 / frame.shape[1])
    x1, y1, x2, y2 = (round(v * s) for v, s in zip(args.line, (w, h, w, h)))
    length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
    mid = ((x1 + x2) // 2, (y1 + y2) // 2)
    # The "in" side is where counter.side() is positive.
    tip = (round(mid[0] - (y2 - y1) * 60 / length), round(mid[1] + (x2 - x1) * 60 / length))

    events: list[tuple[float, str, str]] = []
    index, paused, at = 0, False, 0.0
    while ok:
        start, now = time.perf_counter(), round(at, 2)
        view = cv2.resize(frame, (w, h))
        cv2.line(view, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.arrowedLine(view, mid, tip, (0, 255, 0), 3)
        cv2.putText(view, "IN", tip, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        last = " ".join(events[-1][1:]) + f" @{events[-1][0]}" if events else "-"
        cv2.rectangle(view, (0, 0), (w, 85), (0, 0, 0), -1)
        for i, text in enumerate((HELP, HELP2, f"{now:.1f}s  n={len(events)}  last: {last}")):
            cv2.putText(view, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1)
        cv2.imshow("Manual count", view)
        spent = (time.perf_counter() - start) * 1e3
        key = cv2.waitKey(30 if paused else max(1, round(1000 / fps / args.speed - spent))) & 0xFF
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
    cap.release()
    cv2.destroyAllWindows()

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["time_s", "class", "direction"], *sorted(events)])
    print(f"{len(events)} crossings -> {out}  (stopped at {at:.1f}s)")


if __name__ == "__main__":
    main()
