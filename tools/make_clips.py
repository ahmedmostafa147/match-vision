"""Match video in, attack clips out.

Usage:
    python tools/make_clips.py --video match.mp4 --keypoints match_keypoints.json

Writes runs/clips/<video name>/: one MP4 per attack, and clips.json for the review page.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from etv.matches import Match  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--keypoints", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("runs/clips") / args.video.stem
    if (out / "clips.json").exists():
        sys.exit(f"{out} was made before and may hold review decisions. "
                 "Delete the folder, or choose another with --out.")
    out.mkdir(parents=True, exist_ok=True)
    match = Match.analyse(out, args.video, args.keypoints, args.video.stem)
    began = time.time()
    match.cut_all()
    match.save()
    print(f"{len(match.clips)} clips in {time.time() - began:.0f} s -> {out}")


if __name__ == "__main__":
    main()
