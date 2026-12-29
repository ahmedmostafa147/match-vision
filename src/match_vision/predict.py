"""One file in, the answer out, without the server: see main() for the command.

What is done follows from the file: a picture is an offside question, a video is traffic to count,
and a video with the marked points of its pitch is a match to cut into attacks.
"""
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from match_vision.clips.matches import Match
from match_vision.config import MODEL, Settings
from match_vision.counting import pipeline
from match_vision.detection.yolo import people_in_picture
from match_vision.offside import scene as offside

PICTURES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLOURS = {0: (0, 200, 255), 1: (255, 190, 60), -1: (255, 255, 255)}  # the teams; -1: neither
LINES = {"attacker": (0, 200, 255), "defender": (255, 190, 60)}


def predict(file: Path, out: Path | None, settings: Settings, keypoints: Path | None = None,
            attacker: int | None = None, defender: int | None = None) -> tuple[dict, Path]:
    """The result, and the folder it was written to. ValueError says in words what is wrong."""
    picture = file.suffix.lower() in PICTURES
    if picture and keypoints:
        raise ValueError("--keypoints is for the video of a match, not for a picture")
    if not picture and (attacker is not None or defender is not None):
        raise ValueError("--attacker and --defender are for a picture")
    if defender is not None and attacker is None:
        raise ValueError("--defender needs --attacker")
    needed = MODEL if picture else settings.players.model if keypoints else settings.counting.model
    for path in filter(None, (file, keypoints)):
        if not path.is_file():
            raise ValueError(f"there is no file {path}")
    if not Path(needed).is_file():  # Ultralytics would fetch one by itself, without checking it
        raise ValueError(f"there is no detector at {needed}; get it with: python tools/download.py")
    if keypoints:
        out = out or Path("runs/clips") / file.stem  # where the review page looks
        return cut_match(file, keypoints, out, settings), out
    out = out or Path("runs/predict") / file.stem
    out.mkdir(parents=True, exist_ok=True)
    result = judge_picture(file, out, attacker, defender) if picture else pipeline.save(
        pipeline.process(str(file), settings.counting), out)
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    return result, out


def cut_match(video: Path, keypoints: Path, out: Path, settings: Settings) -> dict:
    if (out / "clips.json").exists():
        raise ValueError(f"{out} was made before and may hold review decisions. "
                         "Delete the folder, or choose another with --out")
    out.mkdir(parents=True, exist_ok=True)
    match = Match.analyse(out, video, keypoints, video.stem, settings=settings)
    match.cut_all()
    match.save()
    return {"task": "clips", "clips": [{k: v for k, v in asdict(c).items() if k in ("start", "end", "side", "file")}
                                       for c in match.clips]}


def judge_picture(file: Path, out: Path, attacker: int | None, defender: int | None) -> dict:
    # not cv2.imread(): on Windows it cannot open a name with Arabic letters
    image = cv2.imdecode(np.frombuffer(file.read_bytes() or b"?", np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{file} is not a picture")
    seen = offside.read(image, people_in_picture(image))
    result = {"task": "offside"} | offside.report(seen)
    people = {p["id"] for p in result["people"]}
    for who in (attacker, defender):
        if who is not None and result["sure"] and who not in people:
            raise ValueError(f"there is no person {who} on the pitch; run it without --attacker to see the numbers")
    if attacker is not None and result["sure"]:
        result["answer"] = offside.answer(seen, attacker, defender)
    done, code = cv2.imencode(".jpg", draw(image, result), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "offside.jpg").write_bytes(code.tobytes())
    return result


def draw(image: np.ndarray, result: dict) -> np.ndarray:
    """The found pitch, everybody with their number, and the two lines when there is an answer."""
    view, thick = image.copy(), max(1, round(image.shape[1] / 900))
    for line in result["lines"]:
        cv2.polylines(view, [np.int32(line)], False, (230, 80, 220), thick, cv2.LINE_AA)
    for name, ends in result.get("answer", {}).get("lines", {}).items():
        cv2.polylines(view, [np.int32(ends)], False, LINES[name], 2 * thick, cv2.LINE_AA)
    for p in result["people"]:
        x1, y1, x2, y2 = map(int, p["box"])
        cv2.rectangle(view, (x1, y1), (x2, y2), COLOURS[p["team"]], thick)
        for colour, width in (((0, 0, 0), 4 * thick), (COLOURS[p["team"]], thick)):
            cv2.putText(view, str(p["id"]), (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .55 * thick, colour, width)
    return view


def tell(result: dict, out: Path) -> str:
    """The result in a few lines, for a person."""
    if result["task"] == "clips":
        clips = [f"  {c['start']:.0f} to {c['end']:.0f} s, attack on the {c['side']} goal: {c['file']}"
                 for c in result["clips"]]
        return "\n".join([f"{len(clips)} attacks in {out}", *clips])
    if result["task"] == "count":
        ways = [f"  {way}: {', '.join(f'{n} {name}' for name, n in result[way].items()) or 'nothing'}"
                for way in ("in", "out")]
        return "\n".join([f"{result['frames']} pictures counted, results in {out}", *ways])
    picture = out / "offside.jpg"
    if not result["sure"]:
        return (f"The pitch was not found with certainty, so there is no answer. {picture} shows what was found.\n"
                "On the page /offside you can mark the lines by hand.")
    if "answer" not in result:
        return (f"{len(result['people'])} people on the pitch. "
                f"Find the attacker in {picture}, then add --attacker NUMBER")
    a = result["answer"]
    if a["verdict"] == "ask":
        return f"The last defender was not found. Find them in {picture}, then add --defender NUMBER"
    side = {"offside": "offside", "onside": "not offside",
            "close": f"too close to call; nearer to {a['side']}"}[a["verdict"]]
    return "\n".join([
        f"{side}: the attacker is {abs(a['gap'])} m {'nearer to' if a['gap'] > 0 else 'further from'} the goal than the"
        f" last defender, give or take {a['margin']} m",
        f"  attacker {a['attacker']}, defender {a['defender']}"
        + ("" if a["keeper"] == "seen" else "; no goalkeeper was found, so one is taken to be behind the defender"),
        f"  {picture}; look whether the drawn pitch lies on the real lines"])
