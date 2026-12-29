# Egyptian Traffic Vision (ETV)

Real-time traffic analytics for Egyptian streets: detection, multi-object tracking,
counting, speed estimation and alerts, running at 25+ FPS on a GTX 1650.

> Work in progress. See [PLAN.md](PLAN.md) for the roadmap.

## Setup
```bash
uv sync --extra cu128    # NVIDIA GPU; without one: uv sync --extra cpu
```
This makes `.venv` with the exact versions of `uv.lock`. Use `.venv/Scripts/python` (Linux:
`.venv/bin/python`) as below: a plain `uv run` leaves the extra out and replaces PyTorch.

Checks, the same as on GitHub:
```bash
.venv/Scripts/ruff check
.venv/Scripts/python -m pytest -q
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
