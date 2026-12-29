"""How often is the offside page wrong, on real pictures where the right answer is known?

    .venv\\Scripts\\python tools\\evaluate_offside.py gaps [straight | bent] | marks | tap | people | moment
    ... --json FILE    # also save the result (not for people, which only makes pictures)

The pictures are both penalty areas of match 118575 (SoccerTrack v2, CC BY 4.0), cut from the
panorama with the camera calibration of the data set. The painted lines have the sizes of the
laws of the game, so they tell where every blade of grass is: a small correction for the lens
is fitted on seven lines; the penalty spot and the arc are not used, and check the result.
"""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from match_vision.detection.yolo import people_in_picture as find_people
from match_vision.offside import referee
from match_vision.offside.marks import Line, Marks, Player, judge
from match_vision.offside.paint import find_line
from match_vision.pitch import AREA, AREA_HALF, LENGTH, SIX, SIX_HALF, SPOT, WIDTH
from record import add_json, save

ROOT = Path("data/raw/soccertrack_v2")
VIDEO = ROOT / "videos/118575/118575_panorama_1st_half.mp4"
# y from the far touchline, rounded like the names in the keypoints file
FAR, NEAR, FAR_6, NEAR_6 = (round(WIDTH / 2 + d, 2) for d in (-AREA_HALF, AREA_HALF, -SIX_HALF, SIX_HALF))
CORNERS = {"goal far": (0, FAR), "goal near": (0, NEAR), "box far": (AREA, FAR), "box near": (AREA, NEAR),
           "six far": (SIX, FAR_6), "six near": (SIX, NEAR_6), "g6 far": (0, FAR_6), "g6 near": (0, NEAR_6)}
EDGES = [("goal far", "goal near", 0, 0), ("box far", "box near", 0, AREA), ("six far", "six near", 0, SIX),
         ("goal far", "box far", 1, FAR), ("goal near", "box near", 1, NEAR),
         ("g6 far", "six far", 1, FAR_6), ("g6 near", "six near", 1, NEAR_6)]
PAINT = {0: (14.5, 53), 5.5: (25.5, 42.5), 16.5: (14.5, 53)}  # where each parallel line is painted
W = 1920
GAPS = (.1, .3, .5, 1., 2., 3.)


def project(h, points):
    return cv2.perspectiveTransform(np.float64(points).reshape(1, -1, 2), h)[0]


class Box:
    """One penalty area. metres are from its goal line, and from the far touchline."""

    def __init__(self, side: str, frames=(1000, 1500)):
        self.side, self.cap = side, cv2.VideoCapture(str(VIDEO))
        saved = Path("runs") / f"offside_reference_{side}.npz"  # delete it to fit again
        if saved.exists():
            z = np.load(saved)
            self.size, self.maps, self.straight = tuple(z["size"].tolist()), tuple(z["maps"]), tuple(z["straight"])
            self.lens, self.h, self.back = z["lens"], z["h"], np.linalg.inv(z["h"])
            self.left_over = dict(zip(PAINT, z["left_over"].tolist()))
            return
        raw = ROOT / "raw/118575"
        fx, fy = (m.astype(np.float32) for m in cv2.convertMaps(
            np.load(raw / "118575_mapx.npy"), np.load(raw / "118575_mapy.npy"), cv2.CV_32FC1))
        clicked = {tuple(map(float, k.strip("()").split(","))): v for k, v in
                   json.loads((raw / "118575_keypoints.json").read_text(encoding="utf8")).items()}
        rough = {}
        for name, (x, y) in CORNERS.items():
            p = clicked.get((x if side == "left" else LENGTH - x, y))
            if p is not None:
                rough[name] = np.unravel_index(((fx - p[0]) ** 2 + (fy - p[1]) ** 2).argmin(), fx.shape)[::-1]
        a = np.array(list(rough.values()), float)
        low, high = a.min(0) - [25, 12], a.max(0) + [25, 20]
        k = W / (high[0] - low[0])
        self.size = (W, round((high[1] - low[1]) * k))
        x, y = np.meshgrid(low[0] + np.arange(W) / k, low[1] + np.arange(self.size[1]) / k)
        x, y = x.astype(np.float32), y.astype(np.float32)
        self.maps = cv2.remap(fx, x, y, cv2.INTER_LINEAR), cv2.remap(fy, x, y, cv2.INTER_LINEAR)
        self.fit({n: (np.array(p) - low) * k for n, p in rough.items()}, frames)
        self.straight_maps()
        np.savez(saved, size=self.size, maps=self.maps, straight=self.straight, lens=self.lens, h=self.h,
                 left_over=list(self.left_over.values()))

    def frame(self, second: float):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, round(second * 25))
        return self.cap.read()[1]

    def fit(self, corner, frames) -> None:
        points, axis, value, weight = [], [], [], []
        for second in frames:
            image = cv2.remap(self.frame(second), *self.maps, cv2.INTER_CUBIC)
            for a, b, ax, v in EDGES:
                q = trace(image, corner[a], corner[b])
                if len(q) > 8:
                    points.append(q), axis.append(np.full(len(q), ax)), value.append(np.full(len(q), v))
                    weight.append(np.full(len(q), len(q) ** -0.5))
        points, axis, value, weight = map(np.concatenate, (points, axis, value, weight))
        names = [n for n in CORNERS if n in corner]
        start = cv2.findHomography(np.array([corner[n] for n in names]), np.array([CORNERS[n] for n in names]))[0]
        scale = abs(start.ravel()[:8]) + 1e-9

        def miss(p):
            h, q = np.append(p[:8] * scale, 1).reshape(3, 3), self.warp(points, p[8:])
            ground = project(h, q)
            on_line = ground.copy()
            on_line[np.arange(len(ground)), axis] = value
            return ((project(np.linalg.inv(h), on_line) - q) * weight[:, None]).ravel()

        p = least_squares(miss, np.r_[start.ravel()[:8] / scale, np.zeros(8)], loss="soft_l1", f_scale=.02,
                          x_scale=np.r_[np.ones(8), np.full(8, .01)], max_nfev=300).x
        self.lens, self.h = p[8:], np.append(p[:8] * scale, 1).reshape(3, 3)
        self.back = np.linalg.inv(self.h)
        error = project(self.h, self.warp(points, self.lens))[np.arange(len(points)), axis] - value
        self.left_over = {v: float(np.sqrt(np.median(error[(axis == 0) & (value == v)] ** 2))) for v in PAINT}

    @staticmethod
    def warp(q, a):
        x, y = ((np.asarray(q, float).reshape(-1, 2) - [960, 160]) / 960).T
        r = np.stack([x * x, x * y, x ** 3, x * x * y], 1)
        return np.asarray(q, float).reshape(-1, 2) + 960 * np.stack([r @ a[:4], r @ a[4:]], 1)

    def straight_maps(self) -> None:
        """Maps of a picture without lens bend, where self.h is exact."""
        x, y = np.meshgrid(np.arange(W, dtype=float), np.arange(self.size[1], dtype=float))
        goal = q = np.stack([x.ravel(), y.ravel()], 1)
        for _ in range(12):  # undo the correction
            q = q + goal - self.warp(q, self.lens)
        qx, qy = (q[:, i].reshape(x.shape).astype(np.float32) for i in (0, 1))
        self.straight = tuple(cv2.remap(m, qx, qy, cv2.INTER_LINEAR) for m in self.maps)

    def upright(self, second: float) -> np.ndarray:
        """This box in the panorama itself, 1920 wide. In the straight picture people at the edge
        lean by 35 degrees, which no TV camera shows."""
        points = np.array([v for k, v in json.loads((ROOT / "raw/118575/118575_keypoints.json").read_text(
            encoding="utf8")).items() if self.near(*map(float, k.strip("()").split(",")))])
        (x1, y1), (x2, y2) = (points.min(0) - [40, 60]).astype(int), (points.max(0) + [40, 20]).astype(int)
        part = self.frame(second)[max(0, y1):y2, max(0, x1):x2]
        k = W / part.shape[1]
        return cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)

    def near(self, x: float, y: float) -> bool:
        return (x if self.side == "left" else LENGTH - x) < 17 and 13 < y < 55

    def image(self, frame, bent: bool = False):
        return cv2.remap(frame, *(self.maps if bent else self.straight), cv2.INTER_CUBIC)

    def pixels(self, metres, bent: bool = False):
        q = goal = project(self.back, metres)
        for _ in range(12 if bent else 0):
            q = q + goal - self.warp(q, self.lens)
        return q


def trace(image, a, b, reach=8.5):
    """The middle of the paint along a line, allowing for a bend."""
    along = b - a
    side = np.array([-along[1], along[0]]) / np.hypot(*along)
    t = np.linspace(.03, .97, max(12, int(np.hypot(*along) / 6)))
    o = np.arange(-reach, reach + .1, .25)
    at = (a + t[:, None, None] * along + o[None, :, None] * side).astype(np.float32)
    white = cv2.blur(cv2.remap(image.min(2), at[..., 0], at[..., 1], cv2.INTER_LINEAR).astype(np.float32), (3, 3))
    ridge = white[:, 16:-16] - np.maximum(white[:, :-32], white[:, 32:])
    o, best = o[16:-16], ridge.argmax(1)
    ok = (best > 0) & (best < len(o) - 1) & (ridge[np.arange(len(t)), best] > 14)
    if ok.sum() < 9:
        return np.zeros((0, 2))
    keep = ok
    for _ in range(5):
        curve = np.polyfit(t[keep], o[best[keep]], 2)
        keep = ok & (abs(np.polyval(curve, t) - o[best]) < 1)
        if keep.sum() < 9:
            return np.zeros((0, 2))
    return a + t[keep, None] * along + o[best[keep], None] * side


def hand(box, lines, defender, attacker, rng, image_bent=False, click=2.0) -> Marks:
    """Marks as a person would place them: on the right spot, `click` pixels wrong."""
    shake = lambda q: (q + rng.normal(0, click, q.shape)).tolist()  # noqa: E731
    marked = []
    for m in lines:
        a, b = PAINT[m]
        ends = [(m, a + rng.uniform(0, .25) * (b - a)), (m, b - rng.uniform(0, .25) * (b - a))]
        marked.append(Line(points=shake(box.pixels(ends, image_bent)), metres=m))
    d, a = (shake(box.pixels([p], image_bent))[0] for p in (defender, attacker))
    return Marks(lines=marked, goal=box.side, defender=Player(part=d, ground=d[1]), attacker=Player(part=a, ground=a[1]))


def boxes():
    return [Box("left"), Box("right")]


def check_reference(both) -> None:
    for box in both:
        gray = box.image(box.frame(1000)).min(2)
        y, x = np.mgrid[0:gray.shape[0], 0:W]
        g = project(box.h, np.stack([x.ravel(), y.ravel()], 1))
        near = (abs(g[:, 1] - WIDTH / 2) < 3) & (g[:, 0] > 18.8) & (g[:, 0] < 21.4)
        r, light = np.hypot(g[near, 0] - SPOT, g[near, 1] - WIDTH / 2), gray.ravel()[near]
        rings = np.arange(8.2, 10, .04)
        arc = rings[np.argmax([np.median(light[abs(r - v) < .06]) if (abs(r - v) < .06).sum() > 5 else 0 for v in rings])]
        print(f"reference {box.side}: lines off by {', '.join(f'{100 * v:.0f}' for v in box.left_over.values())} cm;"
              f" arc (not used) radius {arc:.2f} m, by the laws 9.09")


def gaps(bends=(False, True), tries=60, click=2.0) -> list[dict]:
    """Two spots of grass a known distance apart: is the right one called nearer to the goal?"""
    both = boxes()
    check_reference(both)
    result = []
    for bent in bends:
        pictures = [box.image(box.frame(1000), bent) for box in both]
        for lines, paint in (((16.5, 5.5), True), ((16.5, 5.5, 0), True), ((16.5, 5.5, 0), False)):
            print(f"\n{'lens bends lines' if bent else 'straight picture'}, {len(lines)} lines, "
                  f"{'moved onto the paint' if paint else 'by hand only'}\n  gap     right wrong close | margin m, truth inside")
            rng, stopped, table = np.random.default_rng(7), 0, {g: [0, 0, 0, 0, []] for g in GAPS}
            for n in range(tries):
                box, image = both[n % 2], pictures[n % 2]
                x, y, sign = rng.uniform(2, 20), rng.uniform(18, 50, 2), rng.choice([-1, 1])  # 1: offside
                seed = rng.integers(1 << 30)
                fixed = None
                for gap, row in table.items():  # the same hand marks the same lines for every gap
                    m = hand(box, lines, (x, y[0]), (x - sign * gap, y[1]), np.random.default_rng(seed), bent, click)
                    sigma = None
                    if paint:
                        fixed = fixed or referee.on_paint(image, m)
                        m, sigma = m.model_copy(update={"lines": fixed[0].lines}), fixed[1]
                        if fixed[2]:
                            stopped += gap == GAPS[0]
                            continue
                    r = judge(m, sigma)
                    if r["misfit"]:
                        stopped += gap == GAPS[0]
                        continue
                    row[2 if r["verdict"] == "close" else int((r["verdict"] == "offside") != (sign > 0))] += 1
                    if r["gap"] is not None:
                        row[4].append(r["margin"])
                        row[3] += abs(r["gap"] - sign * gap) <= r["margin"]
            for gap, (right, wrong, close, inside, margins) in table.items():
                print(f"  {100 * gap:3.0f} cm  {right:5d} {wrong:5d} {close:5d} | "
                      + (f"{np.median(margins):.2f}, {inside} of {len(margins)}" if margins else "-"))
                result.append({"bent": bent, "lines": len(lines), "on_paint": paint, "gap_m": gap, "tries": tries,
                               "right": right, "wrong": wrong, "close": close, "stopped": stopped,
                               "margin_m": np.median(margins) if margins else None, "margin_held": inside})
            print(f"  stopped as wrong marks: {stopped} of {tries}")
    return result


def marks(tries=60) -> list[dict]:
    """Lines marked in the wrong place: is it noticed?"""
    both = boxes()
    pictures = [box.image(box.frame(1000)) for box in both]
    cases = {"all right": None, "on bare grass": "grass", "two kinds swapped": "swap", "wrong side for the goal": "goal",
             "a side line of the box": "side", "one end 1 m off": 1.0, "one end 3 m off": 3.0}
    result = []
    for name, how in cases.items():
        rng, noticed, back, worst = np.random.default_rng(3), 0, 0, 0.
        for n in range(tries):
            box = both[n % 2]
            m = hand(box, (16.5, 5.5, 0), (9, 30), (7, 40), rng)
            i = rng.integers(3)
            new = None
            if how == "grass":
                x = rng.uniform(8, 14)
                new = box.pixels([(x, 20), (x, 48)])
            elif how == "side":
                new = box.pixels([(1, 54.16), (15.5, 54.16)])
            elif isinstance(how, float):
                x = m.lines[i].metres
                new = box.pixels([(x, 26), (x + how, 42)])
            if new is not None:
                m.lines[i] = Line(points=(new + rng.normal(0, 2, (2, 2))).tolist(), metres=m.lines[i].metres)
            if how == "swap":
                a, b = rng.choice(3, 2, replace=False)
                m.lines[a].metres, m.lines[b].metres = m.lines[b].metres, m.lines[a].metres
            if how == "goal":
                m.goal = {"left": "right", "right": "left"}[m.goal]
            try:
                fixed, sigma, missing, _ = referee.on_paint(pictures[n % 2], m)
                bad = bool(missing) or judge(fixed, sigma)["misfit"]
                noticed += bad
                ground = [project(box.h, l.points)[:, 0] - l.metres for l in fixed.lines]
                back += not bad and np.abs(ground).max() < .15
                worst = max(worst, 0 if bad else np.abs(ground).max())
            except ValueError:
                noticed += 1
        print(f"{name:25s} stopped {noticed}, put back on the right paint {back}, more than 15 cm off {tries - noticed - back} (most {worst:.2f} m), of {tries}")
        result.append({"case": name, "tries": tries, "stopped": noticed, "put_back": back, "worst_m": worst})
    return result


def tap(lines=(16.5, 5.5, 0, None), tries=60, near=10) -> list[dict]:
    """One tap near a painted line instead of two: is the right line found, and all of it?"""
    both, rng = boxes(), np.random.default_rng(5)
    pictures = [[box.image(box.frame(s)) for s in (1000, 1856, 324)] for box in both]
    result = []
    for metres in lines:
        right, none, worst, length, bad = 0, 0, 0., [], []
        for n in range(tries):
            box = both[n % 2]
            a, b = PAINT[metres or 0]
            x = rng.uniform(8, 14) if metres is None else metres
            y = rng.uniform(20, 48) if metres is None else rng.uniform(a + .5, b - .5)
            at = box.pixels([(x, y)])[0] + rng.normal(0, 3, 2)
            found = find_line(pictures[n % 2][n // 2 % 3], at, near)
            if found is None:
                none += 1
                continue
            ground = project(box.h, found)
            off = np.abs(ground[:, 0] - (metres or 0)).max()
            if metres is not None and off < .2:
                right, worst = right + 1, max(worst, off)
                length.append(np.ptp(ground[:, 1]))
            else:
                bad.append((box.side, round(float(y), 1), ground.round(1).tolist()))
        name = "bare grass" if metres is None else f"{metres} m line"
        print(f"{name:12s} right {right}, nothing found {none}, wrong {len(bad)}, of {tries}"
              + (f"; worst end {worst:.2f} m, median length {np.median(length):.0f} m" if right else ""), bad[:6])
        result.append({"line": name, "tries": tries, "right": right, "nothing": none, "wrong": len(bad)})
    return result


def teams(frames: set[int]) -> dict[int, np.ndarray]:
    """Per frame of the first half: rows of (team 0 or 1, x metres, y metres)."""
    out, now = {}, None
    with open(ROOT / "raw/118575/118575_tracker_box_data.xml", encoding="utf8") as f:
        for line in f:
            if m := re.search(r'frameNumber="(\d+)" eventPeriod="(\w+)"', line):
                if m[2] != "FIRST_HALF":
                    break
                now = out.setdefault(int(m[1]) - 251, []) if int(m[1]) - 251 in frames else None
            elif now is not None and (m := re.search(r'playerId="(\d+)" loc="\[([-\d.]+), ([-\d.]+)\]', line)):
                now.append((int(m[1]) > 476364, float(m[2]) * LENGTH, float(m[3]) * WIDTH))
    return {k: np.array(v, float) for k, v in out.items()}


def people(pictures=10) -> None:
    """Pictures with everybody YOLO found, to count by eye who is missing.

    The places in the data set cannot do it: they are up to several metres wrong here.
    """
    rng = np.random.default_rng(2026)
    seconds = np.sort(rng.uniform(30, 2700, 400)).round(1)
    places = teams({round(s * 25) for s in seconds})
    for box in boxes():
        done = []
        for s in rng.permutation(seconds):
            p = places.get(round(s * 25))
            if p is None or sum(box.near(x, y) for _, x, y in p) < 5:
                continue
            image = box.upright(s)
            found = find_people(image)
            for a in found.astype(int):
                cv2.rectangle(image, tuple(a[:2]), tuple(a[2:]), (0, 255, 255), 1)
            cv2.putText(image, f"{s} s, {len(found)} found", (700, image.shape[0] - 15), 0, 1.2, (255, 255, 255), 2)
            done.append(image)
            if len(done) == pictures:
                break
        for i in range(0, len(done), 5):
            name = Path("runs") / f"offside_people_{box.side}_{i // 5}.jpg"
            cv2.imwrite(str(name), np.vstack(done[i:i + 5]))
            print(name)


def moment(tries=40) -> dict:
    """A turning and zooming camera is made from real frames. Does the following of marks hold?"""
    both, rng = boxes(), np.random.default_rng(11)
    lines, still, lost, same = [], [], 0, []
    for n in range(tries):
        box, s = both[n % 2], rng.uniform(60, 2600)
        first, second = box.image(box.frame(s)), box.image(box.frame(s + .04))
        a = referee.Picture(first, find_people(first))
        inside = [b for b in a.people if b[1] > 45 and b[3] < box.size[1] - 12 and 40 < b[0] and b[2] < W - 40]
        if len(inside) < 2:
            continue
        d, t = (inside[i] for i in rng.choice(len(inside), 2, replace=False))
        m = hand(box, (16.5, 5.5, 0), (9, 30), (7, 40), rng, click=0)
        for who, b in (("defender", d), ("attacker", t)):
            setattr(m, who, Player(part=((b[0] + b[2]) / 2, b[3]), ground=b[3]))
        zoom, shift = rng.uniform(.98, 1.02), rng.uniform([-30, -6], [30, 6])
        camera = np.array([[zoom, 0, (1 - zoom) * W / 2 + shift[0]], [0, zoom, shift[1]], [0, 0, 1.]])
        plain = referee.follow(a, second, m)
        turned = referee.follow(a, cv2.warpPerspective(second, camera, box.size), m)
        if plain is None or turned is None:
            lost += 1
            continue
        want = project(camera, [p for l in m.lines for p in l.points])
        lines.append(np.abs(np.array([p for l in turned.lines for p in l.points]) - want).max())
        for who in ("defender", "attacker"):
            x = [getattr(m, who).part, getattr(plain, who).part]
            back = project(np.linalg.inv(camera), [getattr(turned, who).part])[0]
            metres = project(box.h, [*x, back])[:, 0]
            still.append(abs(metres[1] - metres[0]))
            same.append(abs(metres[2] - metres[1]))
    print(f"{len(lines)} pairs, lost {lost}. Lines carried to the next picture: worst end {np.median(lines):.2f} px median, {np.max(lines):.2f} most")
    print(f"players: moved {100 * np.median(still):.0f} cm median, {100 * np.quantile(still, .95):.0f} cm 95%, in one picture (0.04 s);"
          f" with and without a turning camera differ by {100 * np.median(same):.0f} cm median, {100 * np.quantile(same, .95):.0f} cm 95%")
    return {"pairs": len(lines), "lost": lost, "line_px": np.median(lines), "line_px_worst": np.max(lines),
            "player_m": np.median(still), "player_m_95": np.quantile(still, .95),
            "camera_m": np.median(same), "camera_m_95": np.quantile(same, .95)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("gaps", "marks", "tap", "people", "moment"))
    parser.add_argument("only", nargs="?", choices=("straight", "bent", "16.5", "5.5", "0", "grass"),
                        help="gaps: straight or bent. tap: one line")
    add_json(parser)
    args = parser.parse_args()
    if args.only and (args.what not in ("gaps", "tap") or (args.what == "gaps") != (args.only in ("straight", "bent"))):
        parser.error(f"{args.only} does not go with {args.what}")
    if args.json and args.what == "people":
        parser.error("people only makes pictures, there is nothing to save")
    if args.what == "gaps" and args.only:
        result = gaps([args.only == "bent"])
    elif args.what == "tap" and args.only:
        result = tap([None if args.only == "grass" else float(args.only)])
    else:
        result = {"gaps": gaps, "marks": marks, "tap": tap, "people": people, "moment": moment}[args.what]()
    raw = ROOT / "raw/118575"
    save(args, result, VIDEO, raw / "118575_keypoints.json", raw / "118575_mapx.npy", raw / "118575_mapy.npy")


if __name__ == "__main__":
    main()
