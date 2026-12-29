"""Find attacks from where the players are on the pitch, and score the result."""
from dataclasses import dataclass

import numpy as np

from match_vision.config import USUAL

# Tuned on the first half of the SoccerTrack v2 match 118575, from video.
# Do not change them to fit a match they are measured on.
# Attacks are the 14% of the match when the players are nearest to a goal: `share` in config.py.
GAP = 0.02  # from the limit that starts an attack to the one that ends it
RANGE = (0.66, 0.76)  # the limit stays here, for short videos and matches without attacks


@dataclass
class Attack:
    start: float  # seconds
    end: float
    side: str  # the goal being attacked: "left" or "right"


def smooth(x: list[float], hz: float, seconds: float) -> np.ndarray:
    """Fill unknown samples and take a moving average."""
    x = np.asarray(x, dtype=float)
    known = ~np.isnan(x)
    if not known.any():
        return np.empty(0)
    x = np.interp(np.arange(len(x)), np.flatnonzero(known), x[known])
    n = max(1, round(seconds * hz)) // 2 * 2 + 1  # odd, so the average stays centred
    return np.convolve(np.pad(x, n // 2, mode="edge"), np.ones(n) / n, mode="valid")


def limits(x: list[float], hz: float, share: float = USUAL.attacks.share) -> dict[str, float]:
    """Settings for find_attacks(), taken from the match itself.

    A fixed limit loses attacks when all places are half a metre off, and they are: every
    analyst marks the pitch a little differently. A share of the time does not move with them.
    """
    x = smooth(x, hz, 1.0)
    enter = float(np.quantile(np.maximum(x, 1 - x), 1 - share).clip(*RANGE)) if len(x) else RANGE[1]
    return {"enter": enter, "leave": enter - GAP, "min_s": 2, "before_s": 10}


def find_attacks(x: list[float], hz: float, enter: float = 0.62, leave: float = 0.54,
                 smooth_s: float = 1.0, min_s: float = 3.0,
                 before_s: float = 4.0, after_s: float = 2.0) -> list[Attack]:
    """x: average player position per sample, 0 = left goal line, 1 = right, NaN = unknown.

    An attack starts past `enter` and ends below `leave`. Two thresholds instead of one
    stop a small wobble around the limit from cutting one attack into many.
    """
    x, found = smooth(x, hz, smooth_s), []
    for side, pos in (("right", x), ("left", 1 - x)):
        clips, start = [], None
        for i, p in enumerate([*pos, -1.0]):  # -1 closes an attack still open at the end
            if start is None and p >= enter:
                start = i
            elif start is not None and p < leave:
                if (i - start) / hz >= min_s:
                    clips.append((start / hz, i / hz))
                start = None
        merged = []
        for a, b in clips:  # add context, then join clips that now overlap
            a, b = max(0.0, a - before_s), min(len(x) / hz, b + after_s)
            if merged and a <= merged[-1].end:
                merged[-1].end = b
            else:
                merged.append(Attack(a, b, side))
        found += merged
    return sorted(found, key=lambda c: c.start)


def score(truth: list[Attack], pred: list[Attack], cover: float = 0.5) -> dict[str, int]:
    """A real attack is found if one clip of the same side covers `cover` of it.

    One clip of the whole match would find everything, so report clip length next to this.
    """
    def hit(t: Attack, p: Attack) -> bool:
        shared = min(t.end, p.end) - max(t.start, p.start)
        return t.side == p.side and shared > 0 and shared >= cover * (t.end - t.start)

    found = sum(any(hit(t, p) for p in pred) for t in truth)
    false = sum(not any(hit(t, p) for t in truth) for p in pred)
    return {"found": found, "missed": len(truth) - found, "false": false}
