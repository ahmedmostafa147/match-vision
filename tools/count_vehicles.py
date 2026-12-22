"""Detect, track and count vehicles crossing a line.

    python tools/count_vehicles.py --source data/raw/vehicles.mp4
Writes an annotated video, an events CSV and a summary JSON to --out.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from etv.counter import LineCounter  # noqa: E402

VEHICLES = [1, 2, 3, 5, 7]  # COCO: bicycle, car, motorcycle, bus, truck


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--model", default="models/yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--width", type=int, default=1280, help="resize frames to this width")
    p.add_argument("--line", type=float, nargs=4, default=[0, 0.6, 1, 0.6],
                   metavar=("X1", "Y1", "X2", "Y2"), help="line as fractions of the frame")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", default="runs/count")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        sys.exit(f"Cannot open source: {args.source}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    src_w, src_h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    w = args.width
    h = round(src_h * w / src_w / 2) * 2

    x1, y1, x2, y2 = args.line
    start, end = (x1 * w, y1 * h), (x2 * w, y2 * h)
    counter = LineCounter(start, end)
    model = YOLO(args.model)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
    events, frames, t0 = [], 0, time.perf_counter()

    while not args.max_frames or frames < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (w, h))
        # Frames arrive one at a time, so persist=True keeps the tracker's memory.
        result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                             classes=VEHICLES, conf=args.conf, imgsz=args.imgsz,
                             quantize=16 if torch.cuda.is_available() else None, verbose=False)[0]
        boxes = result.boxes
        if boxes.id is not None:
            for box, tid, cls in zip(boxes.xyxy.tolist(), boxes.id.int().tolist(),
                                     boxes.cls.int().tolist()):
                name = result.names[cls]
                center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                direction = counter.update(tid, name, center)
                if direction:
                    events.append([round(frames / video_fps, 2), tid, name, direction])
        frames += 1

        view = result.plot(line_width=2)
        cv2.line(view, tuple(map(int, start)), tuple(map(int, end)), (0, 255, 255), 3)
        for i, d in enumerate(("in", "out")):
            text = f"{d.upper()}: {sum(counter.counts[d].values())}"
            cv2.putText(view, text, (20, 45 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 255, 255), 3)
        writer.write(view)
        if args.show:
            cv2.imshow("ETV counter (q to quit)", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    elapsed = time.perf_counter() - t0
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    with open(out / "events.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["time_s", "track_id", "class", "direction"], *events])
    summary = {"frames": frames, "pipeline_fps": round(frames / elapsed, 1),
               **{d: dict(c) for d, c in counter.counts.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
