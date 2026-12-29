"""The command `match-vision`, also as `python -m match_vision`."""
import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="match-vision")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser(
        "predict", help="one picture or video in, the answer out",
        description="A picture: is the attacker offside? A video: count the vehicles that cross a line. "
                    "A video with --keypoints: cut the attacks out of a match.")
    p.add_argument("file", type=Path)
    p.add_argument("--attacker", type=int, metavar="NUMBER",
                   help="picture: who gets the pass; the first run numbers everybody")
    p.add_argument("--defender", type=int, metavar="NUMBER",
                   help="picture: the last defender, when the program chose wrong")
    p.add_argument("--keypoints", type=Path, metavar="JSON", help="match: marked points of the pitch")
    p.add_argument("--out", type=Path, metavar="FOLDER",
                   help="usual: runs/predict/NAME, and runs/clips/NAME for a match")
    p.add_argument("--config", type=Path, metavar="FILE", help="YAML file with settings, see configs/")
    args = parser.parse_args()

    from match_vision import config, log, predict  # not before: --help should not wait for them
    log.setup()
    try:
        result, out = predict.predict(args.file, args.out, config.load(args.config), args.keypoints,
                                      args.attacker, args.defender)
    except ValueError as error:
        sys.exit(f"match-vision: {error}")
    print(predict.tell(result, out))


if __name__ == "__main__":
    main()
