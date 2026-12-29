# Contributing

Set up as in the [README](README.md#install). Before a pull request:
```bash
.venv/Scripts/ruff check
.venv/Scripts/python -m pytest -q
```
The tests need no model, data or GPU, and take a few minutes.

- **A bug fix** comes with a test that fails without it.
- **A number** in the documentation comes with its conditions and the command that gives it. If a change
  moves a result, run the measurement again (`--json` keeps its settings) and change the number in the same commit.
- **A setting** is never chosen on a match that is used for measuring ([docs/data.md](docs/data.md)).
- **A new package** goes into `pyproject.toml`, then `uv lock`.
- Do not commit videos, data, weights, or pictures whose licence is not known.
- `pitch.py`, `offside.py`, `paint.py`, `referee.py`, `people.py`, `camera.py` and `scene.py` also run in the browser
  with OpenCV 4.11, NumPy and Pydantic only: do not import anything else there.

Contributions are published under the licence of the project, AGPL-3.0.
