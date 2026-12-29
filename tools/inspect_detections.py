"""Show raw YOLO output before it's drawn.

Usage:
    python tools/inspect_detections.py --source models/bus.jpg
"""
import argparse

from ultralytics import YOLO

from match_vision.config import MODEL


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="https://ultralytics.com/images/bus.jpg")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--conf", type=float, default=0.3)
    args = parser.parse_args()

    model = YOLO(args.model)
    result = model(args.source, conf=args.conf, verbose=False)[0]

    print(f"\nعدد الـ boxes بعد NMS: {len(result.boxes)}\n")
    for i, box in enumerate(result.boxes):
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        print(
            f"Box {i}: class='{cls_name}'  confidence={confidence:.2f}  "
            f"box=({x1:.0f}, {y1:.0f}) -> ({x2:.0f}, {y2:.0f})"
        )


if __name__ == "__main__":
    main()
