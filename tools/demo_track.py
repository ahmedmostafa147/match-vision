"""ETV-03: first real-time detection + tracking demo.

Usage:
    python tools/demo_track.py --source 0            # webcam
    python tools/demo_track.py --source video.mp4    # file
Press q to quit.
"""
import argparse
import time

import cv2
from ultralytics import YOLO

# COCO classes relevant to traffic: person, bicycle, car, motorcycle, bus, truck
TRAFFIC_CLASSES = [0, 1, 2, 3, 5, 7]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="webcam index or video path")
    parser.add_argument("--model", default="models/yolo11n.pt")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--conf", type=float, default=0.3)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.model)

    prev = time.perf_counter()
    fps = 0.0
    for result in model.track(
        source=source,
        tracker=args.tracker,
        classes=TRAFFIC_CLASSES,
        conf=args.conf,
        stream=True,
        persist=True,
        verbose=False,
        quantize=16,  # FP16 on GPU
    ):
        frame = result.plot()

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))  # smoothed
        prev = now
        n = 0 if result.boxes.id is None else len(result.boxes.id)
        cv2.putText(frame, f"FPS: {fps:.1f}  tracks: {n}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("ETV demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
