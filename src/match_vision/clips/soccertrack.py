"""Read SoccerTrack v2 (Scott et al., CC BY 4.0): player positions, ball and events."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from match_vision.pitch import LENGTH, WIDTH

FPS = 25
KEY_EVENTS = {"SHOT", "GOAL", "CROSS"}
FRAME = re.compile(r'frameNumber="(\d+)" eventPeriod="(\w+)"')
PLAYER = re.compile(r'<player [^>]*loc="\[([-\d.]+), ([-\d.]+)\]')


@dataclass
class Half:
    hz: float
    players: np.ndarray  # average player position per sample, 0 = left goal line, 1 = right
    ball: np.ndarray  # same scale; rebuilt from events by the authors, not measured
    events: list[tuple[float, str]]  # (second, label) for shots, goals and crosses


def read_positions(lines, step: int = 5) -> dict[str, np.ndarray]:
    """Average player x for every `step`-th frame of each half. NaN when nobody is listed."""
    rows: dict[str, list[tuple[int, float]]] = {}
    first: dict[str, int] = {}
    frame, period, xs, keep = 0, "", [], False
    for line in lines:
        if "<frame " in line:
            m = FRAME.search(line)
            frame, period, xs = int(m[1]), m[2], []
            frame -= first.setdefault(period, frame)
            keep = frame % step == 0
        elif keep and (m := PLAYER.search(line)):
            xs.append(float(m[1]))
        elif keep and "</frame>" in line:
            rows.setdefault(period, []).append((frame // step, np.mean(xs) if xs else np.nan))
    out = {}
    for period, r in rows.items():
        out[period] = np.full(r[-1][0] + 1, np.nan)  # frames missing from the file stay NaN
        for i, x in r:
            out[period][i] = x
    return out


def read_players(lines, period: str, frames: range) -> list[np.ndarray]:
    """Every player's place in metres, shape (n, 2), for the given frame numbers."""
    found: dict[int, list[tuple[float, float]]] = {}
    current = None
    for line in lines:
        if "<frame " in line:
            m = FRAME.search(line)
            frame = int(m[1])
            if m[2] == period and frame >= frames.stop:
                break
            current = found.setdefault(frame, []) if m[2] == period and frame in frames else None
        elif current is not None and (m := PLAYER.search(line)):
            current.append((float(m[1]) * LENGTH, float(m[2]) * WIDTH))
    return [np.array(found.get(f, []), float).reshape(-1, 2) for f in frames]


def load_match(root: Path, match: str, step: int = 5) -> list[Half]:
    with open(root / f"raw/{match}/{match}_tracker_box_data.xml", encoding="utf8") as f:
        positions = read_positions(f, step)
    actions = json.loads((root / f"bas/{match}/{match}_12_class_events.json")
                         .read_text(encoding="utf8"))["actions"]
    halves = []
    for n, period, name in ((1, "FIRST_HALF", "1st"), (2, "SECOND_HALF", "2nd")):
        ball = np.load(root / f"ball/{match}_{name}_ball.npz", allow_pickle=False)["x"]
        ball = ball[::step] / LENGTH + 0.5  # metres from the centre spot -> 0..1
        size = min(len(ball), len(positions[period]))
        events = [(int(a["position"]) / 1000, a["label"]) for a in actions
                  if a["gameTime"].startswith(str(n)) and a["label"] in KEY_EVENTS]
        halves.append(Half(FPS / step, positions[period][:size], ball[:size], events))
    return halves
