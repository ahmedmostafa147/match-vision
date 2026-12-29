"""Detect, track and count vehicles crossing a line.

    python tools/count_vehicles.py --source data/raw/vehicles.mp4
Writes an annotated video, an events CSV and a summary JSON to --out.
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import cv2

from etv.pipeline import process
from record import made_with, write


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video path, stream URL or webcam index")
    p.add_argument("--model", default="models/yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--precision", type=int, choices=(16, 32), default=32, help="bits, on a GPU")
    p.add_argument("--width", type=int, default=1280, help="resize frames to this width")
    p.add_argument("--line", type=float, nargs=4, default=[0, 0.6, 1, 0.6],
                   metavar=("X1", "Y1", "X2", "Y2"), help="line as fractions of the frame")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", default="runs/count")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"in": Counter(), "out": Counter()}
    events, frames, writer, t0 = [], 0, None, time.perf_counter()
    for fr in process(args.source, tuple(args.line), args.model, args.conf,
                      args.imgsz, args.width, precision=args.precision):
        frames += 1
        for e in fr.events:
            counts[e.direction][e.cls] += 1
            events.append([e.time_s, e.track_id, e.cls, e.direction])
        for i, d in enumerate(counts):
            cv2.putText(fr.image, f"{d.upper()}: {counts[d].total()}", (20, 45 + 40 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        if writer is None:
            h, w = fr.image.shape[:2]
            writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fr.video_fps, (w, h))
        writer.write(fr.image)
        if args.show:
            cv2.imshow("Vehicle counter (q to quit)", fr.image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if frames == args.max_frames:
            break
    elapsed = time.perf_counter() - t0
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    with open(out / "events.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["time_s", "track_id", "class", "direction"], *events])
    summary = {"frames": frames, "pipeline_fps": round(frames / elapsed, 1),
               **{d: dict(c) for d, c in counts.items()}}
    write(out / "summary.json", summary | {"made_with": made_with(args, args.source, args.model)})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
