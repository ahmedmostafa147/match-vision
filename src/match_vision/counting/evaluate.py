"""Compare predicted line crossings with a manual count."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Crossing:
    time_s: float
    cls: str
    direction: str


def load(path: str | Path) -> list[Crossing]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [Crossing(float(r["time_s"]), r["class"].strip().lower(),
                         r["direction"].strip().lower()) for r in csv.DictReader(f)]
    bad = {r.direction for r in rows} - {"in", "out"}
    if bad:
        raise ValueError(f"{path}: direction must be in or out, got {sorted(bad)}")
    return rows


def match(truth: list[Crossing], pred: list[Crossing],
          tolerance: float = 1.0) -> list[tuple[int, int]]:
    """Pair each true crossing with at most one prediction: same direction, close in time.

    Makes as many pairs as possible, then prefers the same class, then the nearest time.
    """
    if not truth or not pred:
        return []
    impossible = 1e6
    cost = np.full((len(truth), len(pred)), impossible)
    for i, t in enumerate(truth):
        for j, p in enumerate(pred):
            gap = abs(t.time_s - p.time_s)
            if t.direction == p.direction and gap <= tolerance:
                cost[i, j] = gap + (t.cls != p.cls) * 2 * tolerance
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] < impossible]
