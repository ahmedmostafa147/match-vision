"""Find players in a SoccerTrack v2 video, compare them with the true ones, measure the clips.

Usage:
    python tools/evaluate_video.py                    # the 4-minute clip of match 118575
    python tools/evaluate_video.py --video data/raw/soccertrack_v2/videos/118575/118575_panorama_1st_half.mp4
    ... --from-minute 40.1    # only the part of the video that the limits were not tuned on
    ... --tune                # search for new limits, only on a match kept for tuning

Detections are saved in runs/, so only the first run of a video is slow.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate_attacks import measure, show, tune
from match_vision import log
from match_vision.clips.attacks import find_attacks, limits
from match_vision.clips.players import HZ, average_x, detect_once, on_pitch, read_pitch
from match_vision.clips.soccertrack import FPS, load_match, read_players
from match_vision.config import Players, load, parse
from match_vision.pitch import LENGTH
from record import add_json, save

STEP = FPS // HZ  # video frames from one image to the next
MATCHED = 3.0  # metres
KICK_OFF = 251  # the tracker counts from this frame
STEP_2 = {"enter": 0.72, "leave": 0.68, "min_s": 1}  # tuned on the true positions of 118575
GRID = {"enter": np.arange(0.66, 0.801, 0.01).round(2), "gap": (0.02, 0.04, 0.08),
        "min_s": (1, 2, 3), "before_s": (4, 6, 8, 10)}


def find_start(found: list[np.ndarray], true: list[np.ndarray]) -> tuple[int, float, float]:
    """The tracker frame of the first image: the moment when both sets of places agree.

    Returns it with the average distance to the nearest true player there, and at the best
    moment more than 10 seconds away. The second must be much larger, or the answer is a guess.
    """
    before = 3000  # the video may start before the tracker does
    places = np.full((before + len(true) + len(found) * STEP, 22, 2), np.nan, np.float32)
    for i, t in enumerate(true):
        places[before + i, :len(t)] = t[:22]
    picks = np.linspace(0, len(found) - 1, 60).astype(int)

    def cost(starts: np.ndarray) -> np.ndarray:
        total, n = np.zeros(len(starts)), 0
        for k in picks:
            at = places[starts + k * STEP]
            nearest = np.full((len(starts), len(found[k])), 10, np.float32)
            for p in range(22):
                gap = found[k][None].astype(np.float32) - at[:, p, None]
                nearest = np.fmin(nearest, np.hypot(gap[..., 0], gap[..., 1]))
            total, n = total + nearest.sum(1), n + len(found[k])
        return total / n

    starts = np.arange(0, before + len(true), 10)
    rough = cost(starts)
    best = starts[rough.argmin()]
    fine = np.arange(max(0, best - 12), best + 13)
    c = cost(fine)
    return int(fine[c.argmin()]) - before, c.min(), rough[abs(starts - best) > 250].min()


def pair(found: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Distances of the best one-to-one pairs closer than MATCHED."""
    d = np.linalg.norm(found[:, None] - true[None], axis=2)
    i, j = linear_sum_assignment(np.minimum(d, MATCHED + 1))
    return d[i, j][d[i, j] <= MATCHED]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/raw/soccertrack_v2"))
    parser.add_argument("--match", default="118575")
    parser.add_argument("--half", type=int, choices=(1, 2), default=1)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--from-minute", type=float, default=0)
    parser.add_argument("--to-minute", type=float, default=1e6)
    parser.add_argument("--tune", action="store_true")
    add_json(parser)
    args, settings = parse(parser, Players)
    log.setup()
    args.share = load(args.config).attacks.share
    video = args.video or args.root / f"mot/clips/{args.match}.mp4"

    raw = args.root / "raw" / args.match
    inputs = (video, args.model, raw / f"{args.match}_keypoints.json", raw / f"{args.match}_tracker_box_data.xml",
              args.root / f"bas/{args.match}/{args.match}_12_class_events.json",
              args.root / f"ball/{args.match}_{('1st', '2nd')[args.half - 1]}_ball.npz")
    pitch = read_pitch(raw / f"{args.match}_keypoints.json")
    _, found = on_pitch(detect_once(video, pitch.crop(), settings.model, settings.imgsz), pitch, settings.conf)
    count = len(found)

    half = load_match(args.root, args.match)[args.half - 1]
    period = ("FIRST_HALF", "SECOND_HALF")[args.half - 1]
    with open(raw / f"{args.match}_tracker_box_data.xml", encoding="utf8") as f:
        true = read_players(f, period, range(0, KICK_OFF + len(half.players) * STEP))
    first, here, elsewhere = find_start(found, true)
    print(f"first image = tracker frame {first} ({here:.1f} m apart, {elsewhere:.1f} m elsewhere)")

    whole = average_x(found)
    part = slice(round(args.from_minute * 60 * HZ), round(args.to_minute * 60 * HZ))
    found, frames = found[part], first + np.arange(count)[part] * STEP
    use = [(f, true[n]) for f, n in zip(found, frames) if 0 <= n < len(true) and len(true[n])]
    gaps = [pair(f, t) for f, t in use]
    hits, players = sum(map(len, gaps)), sum(len(t) for _, t in use)
    result = {"first_frame": first, "images": len(use), "players": players, "players_found": hits,
              "extra_per_image": (sum(len(f) for f, _ in use) - hits) / len(use),
              "place_error_m": np.median(np.concatenate(gaps))}
    print(f"{len(use)} images, imgsz {args.imgsz}, conf {args.conf}\n"
          f"players found: {hits} of {players} ({hits / players:.1%}), extra people per image: "
          f"{result['extra_per_image']:.1f}\n"
          f"place error, median: {result['place_error_m']:.2f} m")

    # Put the video on the same clock as the true positions, one sample every STEP frames.
    signal = np.full(len(half.players), np.nan)
    for x, n in zip(average_x(found), np.round((frames - KICK_OFF) / STEP).astype(int)):
        if 0 <= n < len(signal):
            signal[n] = x
    ok = ~np.isnan(signal)
    result |= {"average_error_m": np.median(abs(signal - half.players)[ok]) * LENGTH,
               "average_correlation": np.corrcoef(signal[ok], half.players[ok])[0, 1]}
    print(f"average position: error median {result['average_error_m']:.2f} m, "
          f"correlation {result['average_correlation']:.3f}")

    seen = np.flatnonzero(ok)
    window = slice(seen[0], seen[-1] + 1)
    start = seen[0] / half.hz
    half.events = [(t - start, e) for t, e in half.events
                   if start <= t <= (seen[-1] + 1) / half.hz]
    half.ball, true_x, video_x = half.ball[window], half.players[window], signal[window]
    if len(video_x) < 5 * 60 * half.hz:  # too short for percentages: list the attacks
        for name, x in (("true places", true_x), ("video", video_x)):
            result[name] = [f"{c.side} {c.start + start:.0f}-{c.end + start:.0f}s"
                            for c in find_attacks(x, half.hz, **STEP_2)]
            print(f"{name:12}", *result[name])
        save(args, result, *inputs)
        return
    for name, x, used in (("true places, their own limits", true_x, limits(true_x, half.hz, args.share)),
                          ("video, limits from step 2", video_x, STEP_2),
                          ("video, limits of the whole video", video_x, limits(whole, HZ, args.share))):
        half.players = x
        result[name] = measure([half], **used) | {"limits": used}
        show(name, result[name])
    if args.tune:
        best, params = tune([half], GRID, target="build_up")
        result["tuned on this video"] = best | {"limits": params}
        print("chosen on this video:", {k: round(float(v), 2) for k, v in params.items()})
        show("video, new limits (tuned on this video)", best)
    save(args, result, *inputs)


if __name__ == "__main__":
    main()
