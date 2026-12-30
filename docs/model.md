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
| Vehicles | bicycle, car, motorcycle, bus, truck | 640 | 0.3 | FP32 |

FP16 gave NaN boxes at 4096 on a GTX 1650. For vehicles it was compared with FP32 on the same card, on the
city clip (`count_vehicles.py` and `benchmark.py`, `--precision 16` or `32`):

| | FP16 | FP32 |
|---|---|---|
| Matched of 142 at 640 | 117 | 118 |
| Matched of 142 at 960 | 135 | 134 |
| Speed at 640, two runs each, nothing else measured at the time | 35.6 and 35.7 FPS | 39.6 and 38.9 FPS |
| NaN boxes at 640, 960 and 1280, 59 images each | 0 | not counted |

So FP32 is the default. Other cards may be faster with FP16; that was not measured.

## Measured
- **Players:** 89.2% of 316,140 were found within 3 m of their true place, with 3.0 extra people per
  image (referees and others). The median mistake was 0.82 m. One half of a match (118575).
  On one half of another match (117093): 90.9% of 297,431, 3.8 extra people per image, 0.75 m.
- **Vehicles:** 118 of 142 crossings at 640 and 134 at 960, no extra ones. One 20 s clip.
  With the class right as well, by `evaluate_count.py`:

  | | In the clip | Precision at 640 | Recall at 640 | F1 at 640 | Precision at 960 | Recall at 960 | F1 at 960 |
  |---|---|---|---|---|---|---|---|
  | car | 135 | 100% | 80.7% | 89.3% | 100% | 92.6% | 96.2% |
  | truck | 5 | 37.5% | 60.0% | 46.2% | 44.4% | 80.0% | 57.1% |
  | motorcycle | 2 | none found | 0% | 0% | none found | 0% | 0% |

  Five trucks and two motorcycles are too few to say how well those are told apart. At 640 one truck was called a bus.
- **Speed** (`benchmark.py`, GTX 1650, other programs open but quiet): `city.mp4` 37.6 to 40.2 FPS at 640 in four runs,
  and 35.0 to 35.8 with `--no-thread` in three; `vehicles.mp4`, which is 4K, 32.3 to 34.5 at 640 in three.
- mAP was not measured: there are no labelled boxes for either use.

## Known weaknesses
- In a crowd in front of the goal, players hidden behind others are missed. That moves the average
  place of the players away from the goal, just when it matters most.
- It does not tell players from referees or people beside the pitch. The pitch lines remove most of them, but not
  those at the touchline. So nobody within 2 m of the far touchline counts when attacks are looked for, not even a
  winger. On the match that the 2 m were chosen on (118575) the median error of the average place fell from 1.17 to
  0.72 m, and on 117093 from 2.43 to 1.13 m (`evaluate_video.py`, and with `--far-line -1`).
- Far vehicles are missed at 640, and cars, buses and trucks are confused with each other.
- Only day-time video was tried.

## Do not use it for
Decisions about people, identifying anybody, or official refereeing.
