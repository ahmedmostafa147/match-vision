# Egyptian Traffic Vision (ETV)

Real-time traffic analytics for Egyptian streets: detection, multi-object tracking,
counting, speed estimation and alerts, running at 25+ FPS on a GTX 1650.

> Work in progress. See [PLAN.md](PLAN.md) for the roadmap.

## Setup
```bash
uv venv .venv --python 3.12
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -r requirements.txt
```

## Quick demo
```bash
.venv/Scripts/python tools/demo_track.py --source 0          # webcam
.venv/Scripts/python tools/demo_track.py --source video.mp4  # video file
```
