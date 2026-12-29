# Model card: YOLO11n as used here

| | |
|---|---|
| Model | `yolo11n.pt`, Ultralytics assets v8.4.0, 5.6 MB |
| SHA-256 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| Trained by | Ultralytics, on COCO. **Nothing was trained or fine-tuned in this project** |
| Licence | AGPL-3.0; Ultralytics also sells an Enterprise licence |
| Get it | `python tools/download.py`, which refuses any other file |

## Settings
| Use | Classes | imgsz | Confidence | Precision |
|---|---|---|---|---|
| Players in a panorama | person | 4096 | 0.1 saved, 0.25 used | FP32 |
| Offside picture | person | 1920 | 0.15 | FP32, on the CPU |
| Vehicles | bicycle, car, motorcycle, bus, truck | 640 | 0.3 | FP16 on a GPU |

FP16 gave NaN boxes at 4096 on a GTX 1650. It was not seen at 640, but that was not tested on purpose.

## Measured
- **Players:** 89.2% of 316,140 were found within 3 m of their true place, with 2.9 extra people per
  image (referees and others). The median mistake was 0.81 m. One half of one match (118575).
- **Vehicles:** 117 of 142 crossings at 640 and 135 at 960, no extra ones. One 20 s clip.
- mAP was not measured: there are no labelled boxes for either use.

## Known weaknesses
- In a crowd in front of the goal, players hidden behind others are missed. That moves the average
  place of the players away from the goal, just when it matters most.
- It does not tell players from referees or people beside the pitch. The pitch lines remove most of them.
- Far vehicles are missed at 640, and cars, buses and trucks are confused with each other.
- Only day-time video was tried.

## Do not use it for
Decisions about people, identifying anybody, or official refereeing.
