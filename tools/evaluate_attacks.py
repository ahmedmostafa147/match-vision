"""Tune attack detection on one match, then measure it once on another.

Usage:
    python tools/evaluate_attacks.py --tune 118575 --test 117093

Uses the positions that come with SoccerTrack v2, so the result says how good the idea is,
before any detection error from video is added.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np

from match_vision.clips.attacks import Attack, find_attacks, score
from match_vision.clips.soccertrack import Half, load_match
from record import add_json, save

MAX_SHARE = 1 / 3  # clips may not fill more than a third of the match
BUILD_UP = 5  # seconds an analyst needs to see before a shot, goal or cross


def real_attacks(half: Half) -> list[Attack]:
    """Ball in the last third for 2 seconds or more."""
    return find_attacks(half.ball, half.hz, enter=2 / 3, leave=0.6, smooth_s=0,
                        min_s=2, before_s=0, after_s=0)


def covered(half: Half, clips: list[Attack], shift: float = 0, lead: float = 0) -> int:
    """How many shots, goals and crosses fall inside a clip, `lead` seconds or more into it."""
    length = len(half.players) / half.hz
    return sum(any(c.start + lead <= (t + shift) % length <= c.end for c in clips)
               for t, _ in half.events)


def seconds(clips: list[Attack]) -> float:
    """Watching time. Clips of opposite sides can overlap, so join them first."""
    total, last = 0.0, 0.0
    for c in clips:
        total += max(0.0, c.end - max(c.start, last))
        last = max(last, c.end)
    return total


def measure(halves: list[Half], **params) -> dict[str, float]:
    r = dict.fromkeys(("found", "missed", "false", "clips", "events", "covered", "build_up", "chance"),
                      0.0)
    watch = length = 0.0
    for h in halves:
        clips = find_attacks(h.players, h.hz, **params)
        for k, v in score(real_attacks(h), clips).items():
            r[k] += v
        r["clips"] += len(clips)
        r["events"] += len(h.events)
        r["covered"] += covered(h, clips)
        r["build_up"] += covered(h, clips, lead=BUILD_UP)
        half_s = len(h.players) / h.hz
        # Same clips moved in time: what a detector that knows nothing would cover.
        r["chance"] += np.mean([covered(h, clips, s) for s in np.arange(60, half_s - 60, 30)])
        watch, length = watch + seconds(clips), length + half_s
    recall = r["found"] / max(1, r["found"] + r["missed"])
    precision = 1 - r["false"] / max(1, r["clips"])
    r |= {"recall": recall, "precision": precision, "minutes": watch / 60,
          "share": watch / length, "f1": 2 * recall * precision / max(1e-9, recall + precision)}
    return r


def show(name: str, r: dict[str, float]) -> None:
    print(f"{name}\n  attacks: found {r['found']:.0f} of {r['found'] + r['missed']:.0f} "
          f"({r['recall']:.0%}), {r['false']:.0f} of {r['clips']:.0f} clips are not attacks\n"
          f"  shots, goals, crosses inside clips: {r['covered']:.0f} of {r['events']:.0f} "
          f"({r['covered'] / r['events']:.0%}), by chance {r['chance'] / r['events']:.0%}\n"
          f"  with {BUILD_UP} s or more of build-up: {r['build_up']:.0f} of {r['events']:.0f}\n"
          f"  watching time: {r['minutes']:.1f} min ({r['share']:.0%} of the match)")


GRID = {"enter": np.arange(0.54, 0.721, 0.02).round(2), "gap": (0.02, 0.04, 0.08, 0.12),
        "min_s": (1, 2, 3, 5), "before_s": (4,)}


def tune(halves: list[Half], grid: dict = GRID, target: str = "f1") -> tuple[dict, dict]:
    """Best result, and its settings, among those that keep watching time under MAX_SHARE.

    Settings that reach the same `target` are told apart by the shorter watching time.
    """
    results = []
    for enter, gap, min_s, before_s in itertools.product(*grid.values()):
        params = {"enter": enter, "leave": enter - gap, "min_s": min_s, "before_s": before_s}
        results.append((measure(halves, **params), params))
    allowed = [x for x in results if x[0]["share"] <= MAX_SHARE]
    return max(allowed, key=lambda x: (x[0][target], -x[0]["minutes"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/raw/soccertrack_v2"))
    parser.add_argument("--tune", default="118575")
    parser.add_argument("--test", default="117093")
    add_json(parser)
    args = parser.parse_args()

    best, params = tune(load_match(args.root, args.tune))
    print("chosen:", {k: round(float(v), 2) for k, v in params.items()})
    show(f"{args.tune} (tuned on this match)", best)
    test = load_match(args.root, args.test)
    tested, guess = measure(test, **params), measure(test)
    show(f"{args.test} (never used for tuning)", tested)
    show(f"{args.test} with the first guess", guess)
    save(args, {"chosen": params, "tuned": best, "tested": tested, "first_guess": guess}, *(
        args.root / name for m in (args.tune, args.test) for name in (
            f"raw/{m}/{m}_tracker_box_data.xml", f"bas/{m}/{m}_12_class_events.json",
            f"ball/{m}_1st_ball.npz", f"ball/{m}_2nd_ball.npz")))


if __name__ == "__main__":
    main()
