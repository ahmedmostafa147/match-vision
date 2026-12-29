"""The marked shot of the public page: web/example. From match 118575 (SoccerTrack v2, CC BY 4.0).

The panorama bends lines. The straight picture of evaluate_offside.py makes players lean, so it
is turned back to how the camera saw them: a projective change, which keeps lines straight.
The panorama itself hangs askew by about 18 degrees, so the picture is then levelled like a TV camera:
turning a camera on its spot is a projective change too.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

import evaluate_offside as e
from match_vision.detection.yolo import people_in_picture as find_people
from match_vision.offside import camera, referee, scene
from match_vision.offside.marks import Marks
from match_vision.pitch import AREA, turn_y

SECOND, OUT = 1856.0, Path("web/example")
W, H = 1280, 600
SIZE = 1280, 640  # of the levelled picture


def level(ground: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The levelled picture -> the askew one, from the askew one's place on the grass."""
    seen, metres = e.project(np.linalg.inv(ground), grid), turn_y(grid)
    at = lambda c: e.project(camera.to_picture(c[None], W, H)[0], metres)  # noqa: E731
    fit = least_squares(lambda c: (at(c) - seen).ravel(), [2, 14, 40, 51, -16, 8, -.2], x_scale=[.1, 1, 1, 3, 3, 1, .02])
    print(f"askew camera {fit.x.round(2).tolist()}, {np.abs(fit.fun).max():.1f} px off at most")
    straight = np.r_[fit.x[0] * .8, 15, 38, fit.x[3:6], 0]
    return camera.to_picture(fit.x[None], W, H)[0] @ np.linalg.inv(camera.to_picture(straight[None], *SIZE)[0])


def make_pictures() -> tuple[np.ndarray, np.ndarray]:
    """Write the three moments. Returns the places of this picture in the askew one, and on the grass."""
    box = e.Box("left")
    grid = np.array([(x, y) for x in np.linspace(0, AREA, 12) for y in np.linspace(14, 53, 20)])
    flat = box.pixels(grid)
    pano = np.stack([cv2.remap(m, *flat.T.astype(np.float32)[:, None], cv2.INTER_LINEAR)[0] for m in box.straight], 1)
    left, scale = pano.min(0) + [232, -45], 2.1  # the part of the panorama to show, and its size
    seen = (pano - left) * scale
    turn = cv2.findHomography(flat, seen)[0]  # straight picture -> this picture
    at = e.project(turn, flat)
    terms = lambda q: np.stack([(q[..., 0] / W) ** i * (q[..., 1] / H) ** j for i in range(4) for j in range(4 - i)], -1)  # noqa: E731
    bend = np.linalg.lstsq(terms(at), seen - at, rcond=None)[0]
    print(f"lens took {np.abs(seen - at).max():.1f} px at most; the correction leaves {np.abs(terms(at) @ bend - seen + at).max():.2f} px")
    askew = box.h @ np.linalg.inv(turn)  # the askew picture -> metres
    back = level(askew, grid)
    x, y = np.meshgrid(np.arange(SIZE[0], dtype=float), np.arange(SIZE[1], dtype=float))
    q = e.project(back, np.stack([x, y], -1).reshape(-1, 2)).reshape(*x.shape, 2)
    source = ((q + (terms(q) @ bend).clip(-12, 12)) / scale + left).astype(np.float32)
    ground = askew @ back  # this picture -> metres
    images = {n: cv2.remap(box.frame(SECOND + d), source[..., 0], source[..., 1], cv2.INTER_CUBIC)
              for n, d in (("before", -.04), ("now", 0), ("after", .04))}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        cv2.imwrite(str(OUT / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return back, ground


def mark(back: np.ndarray, ground: np.ndarray) -> dict:
    """Marks as a visitor would make them: whole pixels, and the feet by eye on the enlarged picture."""
    spot = lambda x, y: [[x, y], [x, y]]  # noqa: E731
    here = lambda *p: e.project(np.linalg.inv(back), [p])[0].round().astype(int).tolist()  # noqa: E731
    marks = {"goal": "left", "defender": spot(*here(806, 267)), "attacker": spot(*here(647, 290)),
             "lines": {str(m): e.project(np.linalg.inv(ground), [(m, a), (m, b)]).round().tolist()
                       for m, a, b in ((16.5, 17, 48), (5.5, 26, 42), (0, 17, 40))}}
    (OUT / "marks.json").write_text(json.dumps(marks), encoding="utf8")
    return marks


def ask(marks: dict, ground: np.ndarray) -> dict:
    """What the program says about the example, next to the truth. Returns the answer to the marks."""
    now, *around = (cv2.imread(str(OUT / f"{n}.jpg")) for n in ("now", "before", "after"))
    player = lambda who: {"part": marks[who][0], "ground": marks[who][1][1]}  # noqa: E731
    case = referee.Case(picture="", marks=Marks(
        goal="left", defender=player("defender"), attacker=player("attacker"),
        lines=[{"points": p, "metres": float(m)} for m, p in marks["lines"].items()]))
    shot = referee.Picture(now, find_people(now))
    r = referee.decide(case, shot, *around)
    auto = scene.scene_of(shot)
    print('found by itself:', auto.sure, round(auto.camera.miss, 2), auto.camera.numbers)
    x = lambda i: e.project(ground, [[shot.people[i][0] + .125 * np.ptp(shot.people[i][[0, 2]]), shot.people[i][3]]])[0, 0]  # noqa: E731
    tapped = referee.box_of(shot.people, referee.Player(**player("attacker")))
    one = scene.answer(auto, tapped)
    print("one tap:", {k: v for k, v in one.items() if k != "lines"}, f"true gap of these two: {x(one['defender']) - x(tapped):.2f} m")
    d, a = e.project(ground, [marks["defender"][0], marks["attacker"][0]])
    print(f"true gap {d[0] - a[0]:.2f} m; the page says {r['verdict']}, {r['gap']} m, margin {r['margin']}")
    for p in r["people"]:
        x1, _, x2, y2 = p["box"]
        print(p, "metres", e.project(ground, [((x1 + x2) / 2, y2)])[0].round(1).tolist())
    ids = [p["id"] for p in r["people"]]
    whites = {i for i in ids if abs(shot.people[i][0] - 230) < 15 or abs(shot.people[i][0] - 568) < 12}  # keeper, defender
    case.theirs = {i: i in whites for i in ids}
    r = referee.decide(case, shot, *around)
    print("answered:", r["verdict"], r["gap"], r["margin"], [(c["name"], c["state"], c["text"]) for c in r["checks"]])
    return r


def make_card(marks: dict, r: dict) -> None:
    """The picture LinkedIn shows with a link, 1200 x 627."""
    card = cv2.imread(str(OUT / "now.jpg"))
    for who, colour in (("defender", (255, 181, 77)), ("attacker", (77, 91, 255))):
        (x1, y1), (x2, y2) = r["lines"][who]["line"]
        cv2.line(card, (round(x1), round(y1)), (round(x2), round(y2)), colour, 3, cv2.LINE_AA)
        cv2.circle(card, tuple(marks[who][0]), 6, colour, -1, cv2.LINE_AA)
    x, y, w = 330, 40, 800
    card = cv2.resize(card[y:y + round(w * 627 / 1200), x:x + w], (1200, 627), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(OUT / "card.jpg"), card, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    back, ground = make_pictures()
    marks = mark(back, ground)
    make_card(marks, ask(marks, ground))


if __name__ == "__main__":
    main()
