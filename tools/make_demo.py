"""The short video that shows the programs: runs/demo/match-vision.mp4. Everything in it is their real output.

    python tools/make_demo.py
    python tools/make_demo.py --street runs/count        # with what tools/count_vehicles.py wrote there
Needs the first half of match 118575 with its players already found (see docs/data.md), and the Segoe UI font.
Not with data/raw/city.mp4: its licence, the Mixkit Restricted License, is for personal use only.
The numbers on the screen are those of README.md: change them there first.
"""
import argparse
import csv
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from match_vision.clips.cutting import camera_path, look
from match_vision.clips.matches import Seen, find_players
from match_vision.clips.players import HZ, average_x
from match_vision.detection.yolo import people_in_picture
from match_vision.offside import scene
from match_vision.pitch import LENGTH, WIDTH, markings

W, H, FPS = 1280, 720, 25
OUT, MATCH = Path("runs/demo"), Path("data/raw/soccertrack_v2")
START, GOAL, END = 408.0, 413.9, 425.8  # s in the video: the attack as the program cuts it, and its goal in the data set
ATTACKER = 3  # in web/example/now.jpg
BACK, WHITE, GREY = (24, 20, 16), (255, 255, 255), (190, 184, 176)  # BGR
YELLOW, BLUE, GREEN, RED = (0, 200, 255), (255, 190, 60), (120, 220, 90), (80, 80, 255)


def blank() -> np.ndarray:
    return np.full((H, W, 3), BACK, np.uint8)


def write(image: np.ndarray, *lines: tuple) -> np.ndarray:
    """Draw (text, x, y, size, colour[, bold]) on a picture. x None: in the middle."""
    picture = Image.fromarray(image[..., ::-1])
    pen = ImageDraw.Draw(picture)
    for text, x, y, size, colour, *bold in lines:
        font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
        x = (W - pen.textlength(text, font)) / 2 if x is None else x
        pen.text((x, y), text, colour[::-1], font)
    return np.array(picture)[..., ::-1].copy()


def still(image: np.ndarray, seconds: float) -> Iterator[np.ndarray]:
    """A picture that stays, coming out of the dark and going back into it."""
    n = round(seconds * FPS)
    for i in range(n):
        light = min(1, (i + 1) / 10, (n - i) / 10)
        yield cv2.addWeighted(image, light, blank(), 1 - light, 0)


def title() -> Iterator[np.ndarray]:
    return still(write(
        blank(), ("match-vision", None, 215, 84, WHITE, True),
        ("Football video analysis that says how often it is wrong", None, 335, 34, GREY),
        ("attack clips   ·   offside from one picture   ·   vehicle counting", None, 420, 28, YELLOW)), 3)


def panorama(video: Path, start: float, end: float) -> Iterator[tuple[float, av.VideoFrame]]:
    with av.open(str(video)) as source:
        stream = source.streams.video[0]
        stream.cctx.thread_type = "AUTO"
        zero = stream.start_time or 0
        source.seek(int(start / stream.time_base) + zero, stream=stream)
        for frame in source.decode(stream):
            t = float((frame.pts - zero) * stream.time_base)
            if t >= end:
                return
            if t >= start - 1e-6:
                yield t, frame


def small_pitch(metres: np.ndarray, average: float, scale: float = 4.6) -> np.ndarray:
    """The pitch from above, with everybody on it and their average place."""
    edge = 14
    to = lambda p: np.int32(np.asarray(p) * scale * 8 + edge * 8)  # noqa: E731  eighths of a pixel
    view = np.full((round(WIDTH * scale) + 2 * edge, round(LENGTH * scale) + 2 * edge, 3), (58, 92, 40), np.uint8)
    for line in markings():
        cv2.polylines(view, [to(line)], False, (190, 215, 190), 1, cv2.LINE_AA, 3)
    cv2.line(view, to((average * LENGTH, 0)).tolist(), to((average * LENGTH, WIDTH)).tolist(), YELLOW, 2, cv2.LINE_AA, 3)
    for p in metres:
        cv2.circle(view, to(p).tolist(), 5 * 8, WHITE, -1, cv2.LINE_AA, 3)
    return view


def finding(video: Path, seen: Seen, views: np.ndarray) -> Iterator[np.ndarray]:
    """The whole panorama with the people found in it, and the same people in metres."""
    averages, scale = average_x(seen.metres), W / seen.size[0]
    for t, frame in panorama(video, START, GOAL + .6):
        i = int(t * HZ)
        image, top = blank(), 70
        pano = cv2.resize(frame.to_ndarray(format="bgr24"), (W, round(seen.size[1] * scale)), interpolation=cv2.INTER_AREA)
        for x, y in seen.pixels[i] * scale:
            cv2.ellipse(pano, (round(x), round(y)), (9, 4), 0, 0, 360, YELLOW, 2, cv2.LINE_AA)
        left, up, width = (np.interp((t - START) * HZ, np.arange(len(views)), v) * scale for v in views.T)
        cv2.rectangle(pano, (round(left), round(up)), (round(left + width), round(up + width * 9 / 20)), WHITE, 2, cv2.LINE_AA)
        image[top:top + len(pano)] = pano
        pitch = cv2.resize(small_pitch(seen.metres[i], averages[i]), None, fx=.84, fy=.84, interpolation=cv2.INTER_AREA)
        image[424:424 + len(pitch), 60:60 + pitch.shape[1]] = pitch
        yield write(image, ("1   Attack clips", 40, 12, 34, WHITE, True),
                    ("One fixed camera sees the whole pitch", 560, 440, 30, WHITE, True),
                    ("YOLO11n finds the people; each one gets a place in metres", 560, 490, 25, GREY),
                    ("Yellow line: their average place. Near a goal, it is an attack", 560, 530, 25, YELLOW),
                    ("White frame: the virtual camera that follows the play", 560, 570, 25, GREY))


def clip(video: Path, views: np.ndarray) -> Iterator[np.ndarray]:
    """The same attack as the clip that comes out."""
    for t, frame in panorama(video, START, START + 9):
        view = [np.interp((t - START) * HZ, np.arange(len(views)), v) for v in views.T]
        image = blank()
        image[70:646] = cv2.cvtColor(look(frame, *view, (W, 576)), cv2.COLOR_YUV2BGR_I420)
        lines = [("1   Attack clips", 40, 12, 34, WHITE, True),
                 ("The clip that comes out, cut and framed by the program", 40, 662, 28, GREY)]
        if t >= GOAL:
            lines += [("GOAL", 1140, 12, 34, GREEN, True), ("marked in the data set:", 900, 22, 22, GREY)]
        yield write(image, *lines)


def offside_answer() -> tuple[np.ndarray, dict, dict]:
    picture = cv2.imread("web/example/now.jpg")
    seen = scene.read(picture, people_in_picture(picture))
    return picture, scene.report(seen), scene.answer(seen, ATTACKER, None)


def part(line, share: float) -> np.ndarray:
    """The first share of a line of two points, drawn from the near side."""
    a, b = np.array(line, float)
    return np.int32([a, a + (b - a) * min(1, max(0, share))])


def offside() -> Iterator[np.ndarray]:
    """One tap, then what the program draws, one thing after the other."""
    picture, found, answer = offside_answer()
    people = {p["id"]: p["box"] for p in found["people"]}
    x1, y1, x2, y2 = people[ATTACKER]
    verdict = {"offside": "OFFSIDE", "onside": "NOT OFFSIDE", "close": "TOO CLOSE TO CALL"}[answer["verdict"]]
    for n in range(round(9.5 * FPS)):
        t, view = n / FPS, picture.copy()
        says = "Tap the attacker in one picture"
        if t > 1.2:
            cv2.circle(view, (round((x1 + x2) / 2), round((y1 + y2) / 2)), round(16 + 60 * max(0, 1.7 - t)), YELLOW, 3, cv2.LINE_AA)
        if t > 2.2:
            says = "It finds the pitch lines by itself..."
            cv2.polylines(view, [np.int32(line) for line in found["lines"]], False, (230, 80, 220), 2, cv2.LINE_AA)
        if t > 3.8:
            says = "...then the two teams and the last defender"
            for who, colour in ((answer["defender"], BLUE), (ATTACKER, YELLOW)):
                a, b, c, d = map(round, people[who])
                cv2.rectangle(view, (a, b), (c, d), colour, 2)
            cv2.polylines(view, [part(answer["lines"]["defender"], t - 3.8)], False, BLUE, 4, cv2.LINE_AA)
            cv2.polylines(view, [part(answer["lines"]["attacker"], t - 4.6)], False, YELLOW, 4, cv2.LINE_AA)
        image = blank()
        image[70:646] = view[:576]
        lines = [("2   Offside from one picture", 40, 12, 34, WHITE, True), (says, 40, 662, 28, GREY)]
        if t > 5.8:
            lines[1] = (f"{verdict}:  {abs(answer['gap']):.1f} m, give or take {answer['margin']:.1f} m", 40, 654, 38, RED, True)
            lines.append(("one camera does not replace VAR", 880, 668, 24, GREY))
        yield write(image, *lines)


def counting(folder: Path, seconds: float = 7, start: float = 4) -> Iterator[np.ndarray]:
    """The video that tools/count_vehicles.py wrote, from `start`."""
    cap = cv2.VideoCapture(str(folder / "annotated.mp4"))
    if not cap.isOpened():
        raise SystemExit(f"There is no annotated.mp4 in {folder}")
    rate, at, view = cap.get(cv2.CAP_PROP_FPS), -1, None
    with open(folder / "events.csv", encoding="utf-8") as f:
        events = [(float(e["time_s"]), e["direction"]) for e in csv.DictReader(f)]
    for n in range(round(seconds * FPS)):
        while at < (start + n / FPS) * rate:
            at, view = at + 1, cap.read()[1]
        image = blank()
        image[70:646] = view[:576]
        ways = [way for t, way in events if t <= at / rate]
        yield write(image, ("3   Vehicle counting", 40, 12, 34, WHITE, True),
                    (f"in {ways.count('in')}    out {ways.count('out')}", 1000, 12, 34, YELLOW, True),
                    ("YOLO11n + ByteTrack: each vehicle is counted once, when it crosses the line", 40, 662, 28, GREY))
    cap.release()


def results() -> Iterator[np.ndarray]:
    return still(write(
        blank(), ("How good is it?", 90, 50, 52, WHITE, True),
        ("32 of 41", 90, 160, 50, GREEN, True), ("shots, goals and crosses are inside the clips; 33% by chance", 400, 164, 28, WHITE),
        ("half a match the limits were not tuned on, but it gave the idea for one fix", 400, 202, 23, GREY),
        ("51 of 70", 90, 290, 50, GREEN, True), ("times the pitch was found in one picture, none over 5 m off", 400, 294, 28, WHITE),
        ("pictures cut from one match", 400, 332, 23, GREY),
        ("No training", 90, 420, 50, GREEN, True), ("the detector is YOLO11n as published", 400, 424, 28, WHITE),
        ("the work is in the geometry, the rules and the measuring", 400, 462, 23, GREY),
        ("One half of each of two matches, one data set, one kind of camera.", 90, 580, 27, YELLOW),
        ("The README lists every number with its conditions and its command.", 90, 620, 27, GREY)), 8)


def end(street: bool) -> Iterator[np.ndarray]:
    return still(write(
        blank(), ("Try the offside check in your browser", None, 170, 34, GREY),
        ("offside-line.vercel.app", None, 215, 60, YELLOW, True),
        ("Code", None, 345, 34, GREY), ("github.com/ahmedmostafa147/match-vision", None, 388, 42, WHITE, True),
        ("Football: SoccerTrack v2, Scott et al., CC BY 4.0, cropped and drawn on", None, 590, 22, GREY),
        *([("Street: Mixkit, drawn on", None, 622, 22, GREY)] if street else [])), 4.5)


def save(scenes: dict[str, Iterator[np.ndarray]], out: Path) -> None:
    with av.open(str(out), "w", options={"movflags": "faststart"}) as target:
        stream = target.add_stream("libx264", rate=FPS, options={"preset": "medium", "crf": "21"})
        c = stream.cctx
        c.width, c.height, c.pix_fmt, c.time_base = W, H, "yuv420p", Fraction(1, FPS)
        n = 0
        for name, frames in scenes.items():
            began = n
            for image in frames:
                frame = av.VideoFrame.from_ndarray(image, "bgr24")
                frame.pts, n = n, n + 1
                target.mux(stream.encode(frame))
            print(f"{name}: {began / FPS:.1f} to {n / FPS:.1f} s")
        target.mux(stream.encode(None))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*", help="make only these scenes, to look at them")
    p.add_argument("--street", type=Path, help="folder with the annotated.mp4 and events.csv of tools/count_vehicles.py")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    video = MATCH / "videos/118575/118575_panorama_1st_half.mp4"
    seen = find_players(video, MATCH / "raw/118575/118575_keypoints.json")
    views = camera_path(seen.pixels[int(START * HZ):int(END * HZ) + 1], "left", seen.size[0], seen.pitch_rows, seen.size[1])
    scenes = {"title": title(), "finding": finding(video, seen, views), "clip": clip(video, views), "offside": offside(),
              **({"counting": counting(args.street)} if args.street else {}), "results": results(), "end": end(bool(args.street))}
    save({k: v for k, v in scenes.items() if not args.only or k in args.only},
         OUT / ("part.mp4" if args.only else "match-vision.mp4"))


if __name__ == "__main__":
    main()
