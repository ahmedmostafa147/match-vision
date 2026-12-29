"""Measure end-to-end speed (read, model, draw, save) after a warmup.

    python tools/benchmark.py --source data/raw/vehicles.mp4 [--imgsz N] [--no-thread]
"read" is the time the model waited for a frame, not the full decode time.
"""
import argparse
import sys
import tempfile
import time
from collections import Counter

import cv2

from etv.pipeline import process
from record import add_json, save


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="data/raw/vehicles.mp4")
    p.add_argument("--model", default="models/yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--precision", type=int, choices=(16, 32), default=32, help="bits, on a GPU")
    p.add_argument("--no-thread", action="store_true")
    p.add_argument("--warmup", type=int, default=30)
    add_json(p)
    args = p.parse_args()

    total, counts, n, writer, start = Counter(), Counter(), 0, None, 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for fr in process(args.source, model_path=args.model, imgsz=args.imgsz,
                          threaded=not args.no_thread, precision=args.precision):
            counts.update(e.direction for e in fr.events)
            t = time.perf_counter()
            if writer is None:
                h, w = fr.image.shape[:2]
                writer = cv2.VideoWriter(f"{tmp}/x.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                         fr.video_fps, (w, h))
            writer.write(fr.image)
            now = time.perf_counter()
            if fr.index + 1 == args.warmup:
                start = now
            elif fr.index >= args.warmup:
                n += 1
                total.update({**fr.ms, "write": (now - t) * 1e3})
                end = now
        if writer:
            writer.release()
    if not n:
        sys.exit("Video is shorter than the warmup")
    fps, ms = n / (end - start), {k: v / n for k, v in total.items()}
    stages = "  ".join(f"{k} {v:.1f}" for k, v in ms.items())
    print(f"{fps:.1f} FPS over {n} frames | ms: {stages} | {dict(counts)}")
    save(args, {"fps": fps, "frames": n, "ms": ms, "counts": counts}, args.source, args.model)


if __name__ == "__main__":
    main()
