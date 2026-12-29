"""Detect, track and count vehicles crossing a line, with every setting as an option.

    python tools/count_vehicles.py --source data/raw/vehicles.mp4
Writes an annotated video, an events CSV and a summary JSON to --out. For the usual settings there is also
    python -m match_vision predict traffic.mp4
"""
import argparse
import json
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from match_vision.config import Counting, parse
from match_vision.counting.pipeline import process, save
from record import made_with, write


def show(image: np.ndarray) -> bool:
    cv2.imshow("Vehicle counter (q to quit)", image)
    return cv2.waitKey(1) & 0xFF != ord("q")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video path, stream URL or webcam index")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/count"))
    p.add_argument("--show", action="store_true")
    args, settings = parse(p, Counting)

    args.out.mkdir(parents=True, exist_ok=True)
    frames = islice(process(args.source, settings), args.max_frames or None)
    summary = save(frames, args.out, *[show] * args.show)
    write(args.out / "summary.json", summary | {"made_with": made_with(args, args.source, args.model)})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
