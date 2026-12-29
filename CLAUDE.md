# match-vision

Three tools that share one package (`src/match_vision`): attack clips from a football match video, an offside
check from one picture, and vehicle counting. See `README.md` for what they do and how well.

Never write a number that was not measured. State its conditions, and the command that gives it.

## Commands
```
.venv\Scripts\python -m pytest -q
.venv\Scripts\ruff check                                          # both also run in CI
.venv\Scripts\python -m uvicorn match_vision.api:app              # http://127.0.0.1:8000/review /new /offside
.venv\Scripts\python -m match_vision predict web\example\now.jpg --attacker 3
.venv\Scripts\python tools\count_vehicles.py --source data\raw\vehicles.mp4 --show
.venv\Scripts\python tools\benchmark.py                          # add --no-thread to compare
```

## Code
- Shared: `pitch.py` (the pitch itself: sizes, lines, the two ways to count y), `detection/yolo.py` (the only place
  that calls Ultralytics), `detection/onnx.py` (the same detector without the library, for the browser)
- `clips/`: `panorama.py` (pixels to metres), `players.py` (players of a video, saved in `runs/`), `attacks.py` (when),
  `cutting.py` (the virtual camera), `matches.py` (one match on disk), `uploads.py` and `review.py` (the pages
  `new.html` and `review.html`), `soccertrack.py` (the data set)
- `offside/`: `camera.py` (finds the pitch in a picture), `scene.py` (teams, last defender, one-tap answer),
  `marks.py` (geometry of marks by hand), `paint.py` (moves a line onto the paint), `referee.py`
  (checks and answer), `page.py`, `offside.html`
- `counting/`: `counter.py`, `reader.py`, `pipeline.py`, `evaluate.py`, `page.py`, `dashboard.html`
- The three programs do not import each other
- Settings: `config.py` defines them once, with limits; `configs/*.yaml` change them. A new one also goes into
  `configs/default.yaml` (a test checks). Numbers fitted by measuring stay in the code
- Measuring: `tools/evaluate_*.py` and `benchmark.py`; `tools/record.py` is their `--json`: the result with
  its settings, commit, versions and input files
- Commands: `__main__.py` and `predict.py` (one file in, the answer out). `tests/test_smoke.py` runs all three
  programs with the real detector; it is skipped without `models/yolo11n.pt`, but not in CI
- Server: `api.py` starts everything; `guard.py` refuses other web sites
- `web/` and `tools/build_site.py`: the offside page as static files, with Python in the browser.
  These modules also run there, with OpenCV 4.11: `pitch.py`, `detection/onnx.py`, all of `offside/` but `page.py`
- Ruff refuses functions with more than 50 statements or 10 branches (`PLR0915`, `C901`): split them by job

## Environment
- Python 3.12. `uv sync --extra cu128` makes `.venv` from `uv.lock`; `--extra cpu` without a GPU
- New package: add it to `pyproject.toml`, then `uv lock`, then the same `uv sync`
- Never a plain `uv run` or `uv sync` here: without the extra they replace PyTorch
- Ultralytics: everything runs in FP32. On a GTX 1650 FP16 was slower, and gave NaN boxes at imgsz 4096.
  To try it use `quantize=16`; `half=True` is deprecated and prints a warning every frame
- Messages go through `logging` (`log.py`); only results of tools are printed
- The time of a picture comes from the video, never from its number: phones do not keep a steady rate
- `data/`, `models/` and `runs/` are git-ignored; `docs/data.md` says how to get them
- Expected count on `vehicles.mp4` with the default line: in = 5 car + 2 truck, out = 3 car
