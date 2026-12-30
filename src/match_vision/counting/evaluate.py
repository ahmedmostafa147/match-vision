"""Compare predicted line crossings with a manual count."""
import csv
from dataclasses import dataclass, replace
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


def scores(truth: list[Crossing], pred: list[Crossing], pairs: list[tuple[int, int]],
           cls: str | None = None) -> dict[str, float | None]:
    """Precision: the share of the program's crossings that are real. Recall: the share of the real ones it found.

    With `cls` only crossings of that class count, and a pair only when both sides have it.
    None: there is nothing to take a share of.
    """
    right = sum(cls is None or truth[i].cls == pred[j].cls == cls for i, j in pairs)
    said, real = (sum(cls is None or c.cls == cls for c in side) for side in (pred, truth))
    return {"precision": right / said if said else None, "recall": right / real if real else None,
            "f1": 2 * right / (said + real) if said + real else None}


def by_chance(truth: list[Crossing], pred: list[Crossing], tolerance: float, length: float, tries: int = 50) -> float:
    """The F1 of the same predictions at wrong times: what a busy road gives without looking.

    All of them are moved by one amount, from 1 second up, and what leaves the end comes back at the start.
    """
    moved = [[replace(c, time_s=(c.time_s + by) % length) for c in pred]
             for by in np.linspace(1, length - 1, tries)]
    return float(np.mean([scores(truth, m, match(truth, m, tolerance))["f1"] for m in moved]))
