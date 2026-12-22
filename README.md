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

## Vehicle counting
```bash
.venv/Scripts/python tools/count_vehicles.py --source data/raw/vehicles.mp4 --show
.venv/Scripts/python -m pytest
```
Outputs `annotated.mp4`, `events.csv` and `summary.json` in `runs/count/`.

## Dashboard and API
```bash
.venv/Scripts/python -m uvicorn etv.api:app --app-dir src
```
Open http://127.0.0.1:8000 for the dashboard, or `/docs` for the API reference.

![Dashboard](docs/dashboard.png)

Runs locally with no login, so do not expose it to the internet. Results are kept in memory
and are lost when the server restarts.
