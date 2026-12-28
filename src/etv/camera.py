"""Finds the pitch in one picture by itself: where the camera stands, where it looks, its zoom.

1. paint()    what looks like a painted line: a long thin bright bar with darker grass on both sides
2. pitch()    the lines of a real pitch, in metres; the laws of the game fix nearly all of them
3. locate()   thousands of cameras are tried. In the right one the drawn pitch lies on the paint
              and all of the paint lies on the drawn pitch. The best tries are then improved.

A camera is seven numbers: zoom, the place it looks at (x, y), the place it stands (x, y, height)
and roll. x runs along the pitch from the left goal line, y from the near touchline, in metres.
Only numpy and OpenCV, because the public page runs this inside the browser.
"""
from dataclasses import dataclass

import cv2
import numpy as np

LENGTH, WIDTH = 105.0, 68.0
CIRCLE = 9.15
WIDE = 1080  # the picture is worked on at this width; pixels below are pixels of it
EDGE, CELLS = 40, 4  # metres around the pitch in the distance map, and its cells per metre
USUAL = np.array([0, 0, 0, LENGTH / 2, -40, 15, 0])  # where TV cameras stand, and how far from
SPREAD = np.array([np.inf, np.inf, np.inf, 45, 45, 12, .025])  # it they may be
PAINT = 2.6  # pixels, how far the paint may pull a camera; tools/evaluate_camera.py sets it
STEP = np.array([.15, 3, 3, 8, 8, 3, .02])  # a change of about the same size in the picture


# ---- the paint ---------------------------------------------------------------------------

def grass(image: np.ndarray) -> np.ndarray:
    """1 on the pitch: the hull of the largest green area."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (29, 46, 26), (89, 255, 255)) // 255
    kernel = np.ones((17, 17), np.uint8)
    green = cv2.morphologyEx(cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    shapes, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    field = np.zeros_like(green)
    if shapes:
        cv2.drawContours(field, [cv2.convexHull(max(shapes, key=cv2.contourArea))], -1, 1, -1)
    return field


def bars(light: np.ndarray, long: int = 34, angles: int = 18) -> np.ndarray:
    """How much brighter a thin bar is than the grass on both sides of it, the best of all angles."""
    r = long // 2 + 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    best = np.full(light.shape, -99, np.float32)
    for wide in (1.6, 3.2):
        for a in np.arange(angles) * np.pi / angles:
            along, across = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
            bar = np.clip(long / 2 + .5 - abs(along), 0, 1) * np.clip(wide / 2 + .5 - abs(across), 0, 1)
            here = cv2.filter2D(light, -1, bar / bar.sum())
            far = wide / 2 + 2.6
            dx, dy = -np.sin(a) * far, np.cos(a) * far
            sides = [cv2.warpAffine(here, np.float32([[1, 0, s * dx], [0, 1, s * dy]]), here.shape[::-1],
                                    borderMode=cv2.BORDER_REPLICATE) for s in (-1, 1)]
            best = np.maximum(best, here - np.maximum(*sides))
    return best


def paint(image: np.ndarray, people: np.ndarray, field: np.ndarray) -> np.ndarray:
    """1 where there is a painted line. The speckle of the grass itself sets how clear it must be."""
    light = image.min(2)  # white is bright in all three colours, grass is not
    light = np.minimum(light.astype(np.float32), cv2.medianBlur(light, 21).astype(np.float32) + 90)
    best = bars(light)
    clean = field.astype(bool)
    clean[:6] = clean[-6:] = clean[:, :3] = clean[:, -3:] = False  # the frame of the picture is no line
    for x1, y1, x2, y2 in people:
        a = .15 * (x2 - x1) + 2
        clean[max(0, int(y1 - a)):int(y2 + a), max(0, int(x1 - a)):int(x2 + a)] = False
    if clean.sum() < 5000:
        return np.zeros(clean.shape, np.uint8)
    need, tall = np.full(len(best), 1e9, np.float32), max(8, len(best) // 18)
    middle = np.median(best[clean])
    for y in range(0, len(best), tall):  # far grass is smoother than near grass
        rows = slice(max(0, y - tall), y + 2 * tall)
        speckle = best[rows][clean[rows]]
        if len(speckle) > 500:
            low, high = np.percentile(speckle, [40, 75])
            need[y:y + tall] = max(7, middle + 5 * ((high - low) / .93 + .4))
    mask = ((best > need[:, None]) & clean).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    _, _, w, h, area = stats.T
    line = (np.maximum(w, h) >= 30) & (area < 9 * np.hypot(w, h))  # a channel's logo is a lump
    line[0] = False
    return line[label].astype(np.uint8)


# ---- the pitch ---------------------------------------------------------------------------

def pitch(step: float = .5) -> list[np.ndarray]:
    """The painted lines of a pitch as rows of points, step metres apart."""
    def line(*ends) -> np.ndarray:
        a, b = np.array(ends, float)
        return np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / step)))

    def round_(x: float, half: float) -> np.ndarray:
        t = np.arange(-half, half, step / CIRCLE)
        return np.stack([x + CIRCLE * np.cos(t), WIDTH / 2 + CIRCLE * np.sin(t)], 1)

    m, lines = WIDTH / 2, [line((0, 0), (LENGTH, 0)), line((0, WIDTH), (LENGTH, WIDTH)),
                           line((LENGTH / 2, 0), (LENGTH / 2, WIDTH)), round_(LENGTH / 2, np.pi)]
    end = [line((0, 0), (0, WIDTH)), round_(11, .927)]
    for deep, half in ((16.5, 20.16), (5.5, 9.16)):
        end += [line((deep, m - half), (deep, m + half)),
                line((0, m - half), (deep, m - half)), line((0, m + half), (deep, m + half))]
    return lines + end + [np.stack([LENGTH - p[:, 0], p[:, 1]], 1) for p in end]


def distance_map() -> np.ndarray:
    """For every place on and around the pitch: metres to the nearest painted line."""
    free = np.ones((int((WIDTH + 2 * EDGE) * CELLS), int((LENGTH + 2 * EDGE) * CELLS)), np.uint8)
    x, y = ((np.concatenate(pitch(.1)) + EDGE) * CELLS).round().astype(int).T
    free[y, x] = 0
    return cv2.distanceTransform(free, cv2.DIST_L2, 5) / CELLS


def look_up(table: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Values between the cells, so that a small move makes a small change."""
    x, y = x.clip(0, table.shape[1] - 1.001), y.clip(0, table.shape[0] - 1.001)
    i, j = x.astype(np.int32), y.astype(np.int32)
    a, b = x - i, y - j
    flat, k = table.ravel(), j * table.shape[1] + i
    down = table.shape[1]
    return (flat[k] * (1 - a) + flat[k + 1] * a) * (1 - b) + (flat[k + down] * (1 - a) + flat[k + down + 1] * a) * b


# ---- the camera --------------------------------------------------------------------------

def to_picture(cameras: np.ndarray, wide: float, tall: float) -> np.ndarray:
    """(n, 7) cameras -> (n, 3, 3) matrices from places on the grass to pixels."""
    zoom, ax, ay, x, y, z, roll = cameras.T
    ahead = np.stack([ax - x, ay - y, -z], -1)
    ahead /= np.linalg.norm(ahead, axis=-1, keepdims=True)
    right = np.stack([ahead[:, 1], -ahead[:, 0], 0 * x], -1)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    down = np.cross(ahead, right)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    turn = np.stack([c * right + s * down, c * down - s * right, ahead], 1)
    move = -(turn @ np.stack([x, y, z], -1)[..., None])
    lens = np.zeros((len(cameras), 3, 3))
    lens[:, 0, 0] = lens[:, 1, 1] = zoom * wide
    lens[:, 0, 2], lens[:, 1, 2], lens[:, 2, 2] = wide / 2, tall / 2, 1
    return lens @ np.concatenate([turn[:, :, :2], move], -1)


@dataclass
class Camera:
    h: np.ndarray  # places on the grass (metres) -> pixels of the picture
    miss: float  # 0: pitch and paint lie on each other; above 1: they have nothing in common
    lead: float  # how much worse the best different camera is
    numbers: list[float]
    others: np.ndarray  # (n, 3, 3) like h: cameras the paint does not exclude; the first is h

    def metres(self, pixels) -> np.ndarray:
        return cv2.perspectiveTransform(np.float64(pixels).reshape(1, -1, 2), np.linalg.inv(self.h))[0]

    def pixels(self, metres) -> np.ndarray:
        return cv2.perspectiveTransform(np.float64(metres).reshape(1, -1, 2), self.h)[0]


class Search:
    """Compares cameras with the paint of one picture."""

    def __init__(self, image: np.ndarray, people: np.ndarray) -> None:
        self.tall, self.wide = image.shape[:2]
        field = grass(image)
        mask = paint(image, people, field)
        self.mask = mask
        self.seen = cv2.erode(field, np.ones((7, 7), np.uint8))  # where paint could have been found
        self.seen[-8:] = self.seen[:, :2] = self.seen[:, -2:] = 0
        for x1, y1, x2, y2 in people:
            self.seen[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = 0
        self.to_paint = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        self.to_line = distance_map()
        inner = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        y, x = np.nonzero((inner >= cv2.dilate(inner, np.ones((3, 3))) - 1e-3) & (mask > 0))
        _, one = np.unique(x // 6 * 10000 + y // 6, return_index=True)  # one point in every 6 pixels
        self.all = np.stack([x[one], y[one]], 1).astype(float)

    def detail(self, points: int, step: float) -> None:
        some = np.random.default_rng(0).permutation(len(self.all))[:points]
        self.points = np.c_[self.all[some], np.ones(len(some))].T
        self.lines = np.concatenate(pitch(step))

    def misses(self, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixels from paint to the nearest pitch line, from pitch lines to paint, and which are in view."""
        h = to_picture(c, self.wide, self.tall)
        with np.errstate(all="ignore"):
            g = np.linalg.inv(h) @ self.points
            x, y = (np.nan_to_num(g[:, i] / g[:, 2], nan=-1e3, posinf=1e3, neginf=-1e3) for i in (0, 1))
        outside = (np.maximum(-EDGE - x, x - LENGTH - EDGE).clip(0, 25) + np.maximum(-EDGE - y, y - WIDTH - EDGE).clip(0, 25))
        away = look_up(self.to_line, (x + EDGE) * CELLS, (y + EDGE) * CELLS) + outside
        far = np.sqrt((x - c[:, 3:4]) ** 2 + (y - c[:, 4:5]) ** 2 + c[:, 5:6] ** 2).clip(5, 400)
        # pixels of one metre there: the mean of along and across the view
        paint_miss = (away * c[:, :1] * self.wide / far * np.sqrt((c[:, 5:6] / far).clip(.02, 1))).clip(0, 300)
        u, v, w = np.moveaxis(h @ np.c_[self.lines, np.ones(len(self.lines))].T, 1, 0)
        w = np.where(w > 1, w, np.nan)
        u, v = u / w, v / w
        view = (u >= 0) & (u < self.wide - 1) & (v >= 0) & (v < self.tall - 1)
        u, v = np.where(view, u, 0), np.where(view, v, 0)
        view &= self.seen[v.astype(np.int32), u.astype(np.int32)] > 0
        return paint_miss, np.where(view, look_up(self.to_paint, u, v), 0), view

    def score(self, c: np.ndarray, soft: float, misses=None) -> np.ndarray:
        """0 is perfect. soft: a miss of this many pixels counts half."""
        a, b, view = self.misses(c) if misses is None else misses
        n = view.sum(1)
        lines = (b * b / (b * b + soft * soft)).sum(1) / np.maximum(n, 1)
        return ((a * a / (a * a + soft * soft)).mean(1) + np.where(n > 8, lines, 1)
                + .02 * (((c - USUAL) / SPREAD) ** 2).sum(1))

    def slopes(self, c: np.ndarray, soft: float, now: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How the misses change with the seven numbers (in STEPs), far misses counting little."""
        a, b, view = now
        wa = 1 / (1 + (a / soft) ** 2) / a.shape[1] ** .5
        wb = view / (1 + (b / soft) ** 2) / np.sqrt(np.maximum(view.sum(1, keepdims=True), 8))
        slope = np.empty((len(c), a.shape[1] + b.shape[1], 7))
        for k in range(7):
            a2, b2, view2 = self.misses(c + np.eye(7)[k] * STEP * .01)
            slope[:, :a.shape[1], k] = (a2 - a) * 100 * wa
            slope[:, a.shape[1]:, k] = np.where(view & view2, (b2 - b) * 100, 0) * wb
        square = slope.transpose(0, 2, 1) @ slope + np.diag((STEP / SPREAD * soft * .15) ** 2)
        return square, slope, np.concatenate([a * wa, b * wb], 1)

    def others(self, c: np.ndarray, n: int) -> np.ndarray:
        """n cameras that fit the paint about as well: wide apart when little paint is seen."""
        square = self.slopes(c[None], 3, self.misses(c[None]))[0][0]
        values, ways = np.linalg.eigh(square)
        size = PAINT / np.sqrt(np.maximum(values, 1e-6))
        moves = np.random.default_rng(0).normal(0, 1, (n, 7)) * size.clip(0, 3) @ ways.T
        moves[0] = 0
        out = c + moves * STEP
        out[:, 0], out[:, 5] = out[:, 0].clip(.4, 10), out[:, 5].clip(3, 50)
        return out

    def better(self, c: np.ndarray, soft: float, rounds: int) -> tuple[np.ndarray, np.ndarray]:
        """Moves every camera downhill (Levenberg-Marquardt; far misses count little)."""
        damp, now = np.full(len(c), .1), self.misses(c)
        score = self.score(c, soft, now)
        for _ in range(rounds):
            square, slope, miss = self.slopes(c, soft, now)
            pull = STEP / SPREAD * soft * .15
            down = (slope.transpose(0, 2, 1) @ miss[..., None])[..., 0] + pull * (c - USUAL) / SPREAD * soft * .15
            square += np.eye(7) * (damp[:, None] * (np.einsum("njj->nj", square) + 1e-3))[:, :, None]
            new = c - np.linalg.solve(square, down[..., None])[..., 0].clip(-3, 3) * STEP
            new[:, 0], new[:, 5] = new[:, 0].clip(.5, 9), new[:, 5].clip(4, 45)
            new[:, 3], new[:, 4] = new[:, 3].clip(-20, LENGTH + 20), np.minimum(new[:, 4], -5)
            there = self.misses(new)
            new_score = self.score(new, soft, there)
            good = new_score < score
            c, score = np.where(good[:, None], new, c), np.where(good, new_score, score)
            now = tuple(np.where(good[:, None], n, o) for n, o in zip(there, now))
            damp = np.where(good, damp * .4, damp * 4).clip(1e-4, 1e3)
        return c, score


def starts() -> np.ndarray:
    c = np.array(np.meshgrid([.8, 1.15, 1.65, 2.4, 3.4, 4.8], np.arange(4, 102, 6.), [12, 23, 34, 45, 56],
                             [20, 42, 63, 85], [-10, -20, -36, -60], [8, 17], [0.], indexing="ij")).reshape(7, -1).T
    seen = np.hypot(c[:, 1] - c[:, 3], c[:, 2] - c[:, 4]) / c[:, 0]  # metres from side to side
    return c[(seen > 12) & (seen < 150)]


FIRST = 120, 4
COARSE = ((40, 4, 160), (30, 4, 100), (20, 5, 60))


def locate(image: np.ndarray, people: np.ndarray) -> Camera | None:
    """The camera of a picture, or None when there is not enough paint to tell."""
    k = WIDE / image.shape[1]
    small = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    s = Search(small, np.asarray(people, float).reshape(-1, 4) * k)
    if len(s.all) < 25:
        return None
    s.detail(*FIRST)
    c = starts()
    first = np.concatenate([s.score(c[i:i + 1000], 25) for i in range(0, len(c), 1000)])
    chosen, taken = [], {}
    for i in first.argsort():  # the best of every region, not many of one
        place = round(c[i, 1] / 12), round(c[i, 3] / 42), round(c[i, 4] / 30), round(np.log(c[i, 0]) / .5)
        if taken.get(place, 0) < 3:
            taken[place] = taken.get(place, 0) + 1
            chosen.append(i)
        if len(chosen) == 300:
            break
    c = c[chosen]
    for soft, rounds, keep in COARSE:
        c, score = s.better(c, soft, rounds)
        c = c[s.score(c, soft / 2).argsort()[:keep]]
    s.detail(400, 1.5)
    for soft, rounds, keep in ((10, 5, 25), (5, 5, 12), (3, 8, 12)):
        c, score = s.better(c, soft, rounds)
        order = score.argsort()[:keep]
        c, score = c[order], score[order]
    other = [v for a, v in zip(c, score) if abs(a[1:3] - c[0, 1:3]).max() > 3 or abs(np.log(a[0] / c[0, 0])) > .3]
    h = np.diag([1 / k, 1 / k, 1]) @ to_picture(s.others(c[0], 200), s.wide, s.tall)
    return Camera(h[0], float(score[0]), float(min(other, default=9) - score[0]), c[0].tolist(), h)
