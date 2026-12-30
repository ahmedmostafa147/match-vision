"""Find players in a SoccerTrack v2 video, compare them with the true ones, measure the clips.

Usage:
    python tools/evaluate_video.py                    # the 4-minute clip of match 118575
    python tools/evaluate_video.py --video data/raw/soccertrack_v2/videos/118575/118575_panorama_1st_half.mp4
    ... --from-minute 40.1    # only the part of the video that the limits were not tuned on
    ... --tune                # search for new limits, only on a match kept for tuning
    ... --far-line -1         # count the people at the far touchline too, to see what leaving them out gives

Detections are saved in runs/, so only the first run of a video is slow.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate_attacks import measure, show, tune
from match_vision import log
from match_vision.clips.attacks import find_attacks, limits
from match_vision.clips.players import FAR_LINE, HZ, average_x, detect_once, on_pitch, read_pitch
from match_vision.clips.soccertrack import FPS, Half, load_match, read_players
from match_vision.config import Players, load, parse
from match_vision.pitch import LENGTH
from record import add_json, save

STEP = FPS // HZ  # video frames from one image to the next
MATCHED = 3.0  # metres
LONG = 5 * 60  # seconds: a shorter video has too few attacks for percentages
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


def compare_places(found: list[np.ndarray], frames: np.ndarray, true: list[np.ndarray]) -> dict[str, float]:
    """How many of the true players were found, and how far off they are."""
    use = [(f, true[n]) for f, n in zip(found, frames) if 0 <= n < len(true) and len(true[n])]
    gaps = [pair(f, t) for f, t in use]
    hits = sum(map(len, gaps))
    return {"images": len(use), "players": sum(len(t) for _, t in use), "players_found": hits,
            "extra_per_image": (sum(len(f) for f, _ in use) - hits) / len(use),
            "place_error_m": np.median(np.concatenate(gaps))}


def split_extra(found: list[np.ndarray], frames: np.ndarray,
                true: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The people found within MATCHED of a true player, and the extra ones, per image."""
    players, extra = [], []
    for f, n in zip(found, frames):
        t = true[n] if 0 <= n < len(true) else np.empty((0, 2))
        near = (np.linalg.norm(f[:, None] - t[None], axis=2) <= MATCHED).any(1)
        players.append(f[near])
        extra.append(f[~near])
    return players, extra


def shift(video_x: np.ndarray, true_x: np.ndarray) -> dict[str, float]:
    """How far the average place is off, in metres to the right, when play is near each goal."""
    return {side: round(float(np.nanmedian((video_x - true_x)[near])) * LENGTH, 2) if near.any() else None
            for side, near in (("left", true_x < .4), ("right", true_x > .6))}


def on_the_clock(x: np.ndarray, frames: np.ndarray, length: int) -> np.ndarray:
    """x, the average place from the video, on the clock of the true positions: one sample every STEP frames."""
    signal = np.full(length, np.nan)
    for place, n in zip(x, np.round((frames - KICK_OFF) / STEP).astype(int)):
        if 0 <= n < length:
            signal[n] = place
    return signal


def only_seen(half: Half, seen: np.ndarray) -> float:
    """Keep the part of the half between the first and last sample in `seen`. Returns its start in seconds."""
    start, end = seen[0] / half.hz, (seen[-1] + 1) / half.hz
    half.events = [(t - start, e) for t, e in half.events if start <= t <= end]
    window = slice(seen[0], seen[-1] + 1)
    half.ball, half.players = half.ball[window], half.players[window]
    return start


def compare_attacks(half: Half, video_x: np.ndarray, players_x: np.ndarray, start: float,
                    whole: dict[str, float], share: float) -> dict:
    """The attacks from the true places and from the video. whole: the limits of the whole video.

    players_x is video_x without the extra people. That takes the true places, so it is no result of the
    program: it says how much is lost because of them.
    """
    true_x, result = half.players, {}
    if len(video_x) < LONG * half.hz:  # too short for percentages: list the attacks
        for name, x in (("true places", true_x), ("video", video_x)):
            result[name] = [f"{c.side} {c.start + start:.0f}-{c.end + start:.0f}s"
                            for c in find_attacks(x, half.hz, **STEP_2)]
            print(f"{name:12}", *result[name])
        return result
    for name, x, used in (("true places, their own limits", true_x, limits(true_x, half.hz, share)),
                          ("video, limits from step 2", video_x, STEP_2),
                          ("video, limits of the whole video", video_x, whole),
                          ("video, extra people taken out with the true places", players_x,
                           limits(players_x, half.hz, share))):
        half.players = x
        result[name] = measure([half], **used) | {"limits": used}
        show(name, result[name])
    return result


def options() -> tuple[argparse.Namespace, Players]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/raw/soccertrack_v2"))
    parser.add_argument("--match", default="118575")
    parser.add_argument("--half", type=int, choices=(1, 2), default=1)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--from-minute", type=float, default=0)
    parser.add_argument("--to-minute", type=float, default=1e6)
    parser.add_argument("--far-line", type=float, default=FAR_LINE, metavar="M",
                        help="people this near to the far touchline do not count in the average (usual: %(default)g)")
    parser.add_argument("--tune", action="store_true")
    add_json(parser)
    args, settings = parse(parser, Players)
    args.share = load(args.config).attacks.share
    return args, settings


def main() -> None:
    args, settings = options()
    log.setup()
    video = args.video or args.root / f"mot/clips/{args.match}.mp4"
    raw = args.root / "raw" / args.match
    keypoints, tracker = raw / f"{args.match}_keypoints.json", raw / f"{args.match}_tracker_box_data.xml"
    pitch = read_pitch(keypoints)
    _, found = on_pitch(detect_once(video, pitch.crop(), settings.model, settings.imgsz), pitch, settings.conf)
    whole = limits(average_x(found, args.far_line), HZ, args.share)

    half = load_match(args.root, args.match)[args.half - 1]
    with open(tracker, encoding="utf8") as f:
        true = read_players(f, ("FIRST_HALF", "SECOND_HALF")[args.half - 1],
                            range(0, KICK_OFF + len(half.players) * STEP))
    first, here, elsewhere = find_start(found, true)
    print(f"first image = tracker frame {first} ({here:.1f} m apart, {elsewhere:.1f} m elsewhere)")

    part = slice(round(args.from_minute * 60 * HZ), round(args.to_minute * 60 * HZ))
    found, frames = found[part], first + np.arange(len(found))[part] * STEP
    result = {"first_frame": first} | compare_places(found, frames, true)
    print(f"{result['images']} images, imgsz {args.imgsz}, conf {args.conf}\n"
          f"players found: {result['players_found']} of {result['players']} "
          f"({result['players_found'] / result['players']:.1%}), extra people per image: "
          f"{result['extra_per_image']:.1f}\n"
          f"place error, median: {result['place_error_m']:.2f} m")

    players, extra = split_extra(found, frames, true)
    result["extra_at_far_line"] = sum((e[:, 1] < FAR_LINE).sum() for e in extra) / len(extra)
    signal = on_the_clock(average_x(found, args.far_line), frames, len(half.players))
    seen = np.flatnonzero(~np.isnan(signal))
    result |= {"average_error_m": np.median(abs(signal - half.players)[seen]) * LENGTH,
               "average_correlation": np.corrcoef(signal[seen], half.players[seen])[0, 1]}
    result["average_shift_m"] = shift(signal, half.players)
    print(f"average position: error median {result['average_error_m']:.2f} m, "
          f"correlation {result['average_correlation']:.3f}\n"
          f"  off to the right, with play near each goal: {result['average_shift_m']} m\n"
          f"  extra people within {FAR_LINE:.0f} m of the far touchline: {result['extra_at_far_line']:.2f} per image")

    players_x = on_the_clock(average_x(players, args.far_line), frames, len(half.players))
    start = only_seen(half, seen)
    window = slice(seen[0], seen[-1] + 1)
    video_x = signal[window]
    result |= compare_attacks(half, video_x, players_x[window], start, whole, args.share)
    if args.tune and len(video_x) >= LONG * half.hz:
        half.players = video_x
        best, params = tune([half], GRID, target="build_up")
        result["tuned on this video"] = best | {"limits": params}
        print("chosen on this video:", {k: round(float(v), 2) for k, v in params.items()})
        show("video, new limits (tuned on this video)", best)
    save(args, result, video, args.model, keypoints, tracker,
         args.root / f"bas/{args.match}/{args.match}_12_class_events.json",
         args.root / f"ball/{args.match}_{('1st', '2nd')[args.half - 1]}_ball.npz")


if __name__ == "__main__":
    main()
