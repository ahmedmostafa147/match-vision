"""Finds the pitch in one picture by itself: where the camera stands, where it looks, its zoom.

1. paint()    what looks like a painted line: a long thin bright bar with darker grass on both sides
2. markings() the lines of a real pitch, in metres (pitch.py); the laws of the game fix nearly all of them
3. locate()   thousands of cameras are tried: spread out evenly, and worked out from three or four
              straight lines of the paint. In the right one the drawn pitch lies on the paint and all of
              the paint lies on the drawn pitch. The best tries are then improved.

A camera is seven numbers: zoom, the place it looks at (x, y), the place it stands (x, y, height)
and roll. x runs along the pitch from the left goal line, y from the near touchline, in metres.
Only numpy and OpenCV, because the public page runs this inside the browser.
"""
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from match_vision.pitch import AREA, AREA_HALF, LENGTH, SIX, SIX_HALF, WIDTH, markings

WIDE = 1080  # the picture is worked on at this width; pixels below are pixels of it
EDGE, CELLS = 40, 4  # metres around the pitch in the distance map, and its cells per metre
USUAL = np.array([0, 0, 0, LENGTH / 2, -40, 15, 0])  # where TV cameras stand, and how far from
SPREAD = np.array([np.inf, np.inf, np.inf, 45, 45, 12, .025])  # it they may be
PAINT = 2.6  # pixels, how far the paint may pull a camera; tools/evaluate_camera.py sets it
NET = 30  # the same for lines that touch: a whole penalty area is up to five lines, each 5 wide
DENSE, FULL = 31, .4  # pixels; the share of such a square that lines never fill
BEYOND = 12  # pixels; the edge of the grass is not found better than this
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
    line = thin(mask)
    # A goal net or a board is a lump, but so is a whole penalty area, whose lines all touch.
    # Only the full parts go: the net, and the corners, which leaves the lines one by one.
    lump = mask & ~line & 1
    full = cv2.boxFilter(lump.astype(np.float32), -1, (DENSE, DENSE), borderType=cv2.BORDER_CONSTANT) > FULL
    lump[cv2.dilate(full.astype(np.uint8), np.ones((9, 9))) > 0] = 0
    return line | thin(lump, NET)


def thin(mask: np.ndarray, most: float = 9) -> np.ndarray:
    """The parts of the mask that are long and thin; a channel's logo is a lump.

    most: how much paint a part may have for its length, in pixels.
    """
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    _, _, w, h, area = stats.T
    line = (np.maximum(w, h) >= 30) & (area < most * np.hypot(w, h))
    line[0] = False
    return line[label].astype(np.uint8)


# ---- the pitch ---------------------------------------------------------------------------

def distance_map() -> np.ndarray:
    """For every place on and around the pitch: metres to the nearest painted line."""
    free = np.ones((int((WIDTH + 2 * EDGE) * CELLS), int((LENGTH + 2 * EDGE) * CELLS)), np.uint8)
    x, y = ((np.concatenate(markings(.1)) + EDGE) * CELLS).round().astype(int).T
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
    lead: float  # how much worse the best camera is that puts the picture somewhere else on the pitch
    numbers: list[float]
    others: np.ndarray  # (n, 3, 3) like h: cameras the paint does not exclude; the first is h
    shown: float = 999.  # metres of pitch line that this camera puts in the picture

    def metres(self, pixels) -> np.ndarray:
        return cv2.perspectiveTransform(np.float64(pixels).reshape(1, -1, 2), np.linalg.inv(self.h))[0]

    def play(self, wide: int, tall: int) -> float:
        """Metres: how much the gap of two near places differs between the cameras not excluded.

        About .7 in a good picture. A camera in a wrong place mostly has far more.
        """
        p = np.stack(np.meshgrid(np.linspace(.05, .95, 14) * wide, np.linspace(.18, .97, 12) * tall), -1).reshape(-1, 2)
        g = np.linalg.inv(self.others) @ np.c_[p, np.ones(len(p))].T
        x, y = g[:, 0] / g[:, 2], g[:, 1] / g[:, 2]
        on = (x[0] > 0) & (x[0] < LENGTH) & (y[0] > 0) & (y[0] < WIDTH)
        x, y = x[:, on], y[0, on]
        if x.shape[1] < 2:
            return 99.
        a, b = np.random.default_rng(1).integers(0, x.shape[1], (2, 5000))
        near = (abs(x[0, a] - x[0, b]) < 5) & (abs(y[a] - y[b]) < 30)
        a, b = a[near][:600], b[near][:600]
        if not len(a):
            return 99.
        return float(np.median(np.quantile(abs(x[:, a] - x[:, b] - (x[0, a] - x[0, b])), .95, axis=0)))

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
        # The pitch is on the grass: a camera that draws its lines over the stands is a wrong one.
        beyond = cv2.distanceTransform(1 - field, cv2.DIST_L2, 5)
        self.asked = self.seen | (beyond > BEYOND)  # where a pitch line counts
        self.to_paint = np.where(beyond > BEYOND, np.maximum(self.to_paint, beyond), self.to_paint).astype(np.float32)
        self.to_line = distance_map()
        inner = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        y, x = np.nonzero((inner >= cv2.dilate(inner, np.ones((3, 3))) - 1e-3) & (mask > 0))
        _, one = np.unique(x // 6 * 10000 + y // 6, return_index=True)  # one point in every 6 pixels
        self.all = np.stack([x[one], y[one]], 1).astype(float)

    def detail(self, points: int, step: float) -> None:
        some = np.random.default_rng(0).permutation(len(self.all))[:points]
        self.points = np.c_[self.all[some], np.ones(len(some))].T
        self.lines = np.concatenate(markings(step))

    def misses(self, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixels from paint to the nearest pitch line, from pitch lines to paint, and which are in view."""
        h = to_picture(c, self.wide, self.tall)
        with np.errstate(all="ignore"):
            g = np.linalg.inv(h) @ self.points
            x, y = (np.nan_to_num(g[:, i] / g[:, 2], nan=-1e3, posinf=1e3, neginf=-1e3) for i in (0, 1))
        outside = (np.maximum(-EDGE - x, x - LENGTH - EDGE).clip(0, 25)
                   + np.maximum(-EDGE - y, y - WIDTH - EDGE).clip(0, 25))
        away = look_up(self.to_line, (x + EDGE) * CELLS, (y + EDGE) * CELLS) + outside
        far = np.sqrt((x - c[:, 3:4]) ** 2 + (y - c[:, 4:5]) ** 2 + c[:, 5:6] ** 2).clip(5, 400)
        # pixels of one metre there: the mean of along and across the view
        paint_miss = (away * c[:, :1] * self.wide / far * np.sqrt((c[:, 5:6] / far).clip(.02, 1))).clip(0, 300)
        u, v, w = np.moveaxis(h @ np.c_[self.lines, np.ones(len(self.lines))].T, 1, 0)
        w = np.where(w > 1, w, np.nan)
        u, v = u / w, v / w
        view = (u >= 0) & (u < self.wide - 1) & (v >= 0) & (v < self.tall - 1)
        u, v = np.where(view, u, 0), np.where(view, v, 0)
        view &= self.asked[v.astype(np.int32), u.astype(np.int32)] > 0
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

    def scatter(self, c: np.ndarray, spread: float, tries: int = 40) -> np.ndarray:
        """The best camera around each one. A close view needs smaller steps than starts() makes."""
        view = np.hypot(c[:, 1] - c[:, 3], c[:, 2] - c[:, 4]) / c[:, 0]  # metres from side to side
        move = np.random.default_rng(0).normal(0, spread, (tries, len(c), 7))
        move[0] = 0
        new = np.repeat(c[None], tries, 0)
        new[..., 0] *= np.exp(.15 * move[..., 0])
        new[..., 1:3] += .12 * view[:, None] * move[..., 1:3]
        new[..., 3:6] += [8, 8, 4] * move[..., 3:6]
        new[..., 6] += .01 * move[..., 6]
        new[..., 0], new[..., 5] = new[..., 0].clip(.5, 9), new[..., 5].clip(4, 45)
        new[..., 3], new[..., 4] = new[..., 3].clip(-20, LENGTH + 20), np.minimum(new[..., 4], -5)
        flat = new.reshape(-1, 7)
        score = np.concatenate([self.score(flat[i:i + 1000], 25) for i in range(0, len(flat), 1000)])
        return new[score.reshape(tries, -1).argmin(0), np.arange(len(c))]

    def views(self, c: np.ndarray) -> np.ndarray:
        """(n, 2, m) what the picture shows with each camera: places on the grass."""
        y, x = np.nonzero(self.seen[::40, ::40])
        g = np.linalg.inv(to_picture(c, self.wide, self.tall)) @ np.stack([x * 40., y * 40., np.ones(len(x))])
        return g[:, :2] / g[:, 2:]

    def apart(self, c: np.ndarray, score: np.ndarray, keep: int) -> np.ndarray:
        """The best cameras, at most three of one place, so that rivals are left to compare with."""
        views, chosen = self.views(c), []
        for i in score.argsort():
            away = np.median(np.hypot(*np.moveaxis(views[chosen] - views[i], 1, 0)), 1) if chosen else np.zeros(0)
            if (away < 1).sum() < 3:
                chosen.append(i)
            if len(chosen) == keep:
                break
        return np.array(chosen, int)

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


NETTED = .08  # the share of the 20 pixels beside a line


def straight(mask: np.ndarray, most: int = 10) -> np.ndarray:
    """(n, 2, 2) the two ends of the straight lines with the most paint."""
    found = cv2.HoughLinesP(mask * 255, 1, np.pi / 360, 50, minLineLength=60, maxLineGap=60)
    tried, spots = [], np.argwhere(mask)[:, ::-1].astype(np.float32)
    ends = np.reshape(found if found is not None else [], (-1, 2, 2)).astype(float)
    seen = np.zeros((0, 3))
    for a, b in ends[np.argsort(-np.hypot(*(ends[:, 1] - ends[:, 0]).T))]:
        if len(seen) == 80:
            break
        if (abs(np.c_[[a, b], [1, 1]] @ seen.T).max(0) < 4).any():
            continue  # one line is found many times
        size, middle = np.hypot(*(b - a)), (a + b) / 2
        way = (b - a) / size
        along = (spots - a) @ way
        for wide in (5, 3):  # through all of its paint: half a degree matters in a close view
            own = (abs((spots - middle) @ [-way[1], way[0]]) < wide) & (along > -5) & (along < size + 5)
            if own.sum() > 20:
                dx, dy, x, y = cv2.fitLine(spots[own], cv2.DIST_HUBER, 0, .01, .01).ravel().astype(float)
                way, middle = np.array([dx, dy]), np.array([x, y])
        seen = np.r_[seen, [[-way[1], way[0], way[1] * middle[0] - way[0] * middle[1]]]]
        paint = len(np.unique(along[own].round()))  # its painted length, without the gaps
        aside = ((spots - middle) @ [-way[1], way[0]])[(along > 0) & (along < size)]
        if min(((aside * k > 6) & (aside * k < 26)).sum() for k in (-1, 1)) > NETTED * 20 * size:
            continue  # paint all along both sides: a thread of the goal net
        tried.append((paint, np.array([middle + (q - middle) @ way * way for q in (a, b)])))
    lines = []
    for _, new in sorted(tried, key=lambda q: -q[0]):
        if all(abs((new - o[0]) @ [o[0, 1] - o[1, 1], o[1, 0] - o[0, 0]]).max() > 9 * np.hypot(*(o[1] - o[0]))
               for o in lines):
            lines.append(new)
    return np.reshape(lines[:most], (-1, 2, 2))


def through(ends: np.ndarray) -> np.ndarray:
    """(n, 3) the lines through two points each: a u + b v + c = 0, (a, b) of length 1."""
    (x1, y1), (x2, y2) = np.moveaxis(ends, 0, -1)
    return np.stack([y1 - y2, x2 - x1, x1 * y2 - x2 * y1], 1) / np.hypot(x2 - x1, y2 - y1)[:, None]


def lay(c: np.ndarray, which: np.ndarray, names: np.ndarray, ends: np.ndarray, wide: float, tall: float) -> np.ndarray:
    """Improves worked-out cameras: line number which[i, j] of the paint is line names[i, j] of the pitch.

    A lens bends lines a little, so a camera worked out from them can be 50 pixels off elsewhere.
    Only a few numbers are compared here, so thousands of cameras take no longer than one in Search.
    """
    if not len(c):
        return c
    points = np.concatenate([ends[which], np.ones((*which.shape, 2, 1))], -1)  # (camera, line, end, 3)

    def off(c: np.ndarray) -> np.ndarray:
        line = names @ np.linalg.inv(to_picture(c, wide, tall))
        line /= np.linalg.norm(line[..., :2], axis=-1, keepdims=True) + 1e-12
        far = (points @ line[..., None])[..., 0].reshape(len(c), -1)
        return np.c_[far, (c - USUAL) / SPREAD * [0, 0, 0, 2, 2, 2, 2]]  # and a little to where cameras stand

    now, damp = off(c), np.full(len(c), .01)
    for _ in range(12):
        slope = np.stack([(off(c + np.eye(7)[k] * STEP * .01) - now) * 100 for k in range(7)], -1)
        square = slope.transpose(0, 2, 1) @ slope
        square += np.eye(7) * (damp[:, None] * (np.einsum("njj->nj", square) + 1e-3))[:, :, None]
        new = c - np.linalg.solve(square, slope.transpose(0, 2, 1) @ now[..., None])[..., 0].clip(-4, 4) * STEP
        new[:, 0], new[:, 5], new[:, 4] = new[:, 0].clip(.5, 9), new[:, 5].clip(4, 45), np.minimum(new[:, 4], -5)
        there = off(new)
        good = (there ** 2).sum(1) < (now ** 2).sum(1)
        c, now = np.where(good[:, None], new, c), np.where(good[:, None], there, now)
        damp = np.where(good, damp * .3, damp * 5).clip(1e-6, 1e4)
    fits = abs(now[:, :-7]).max(1) < 12
    c = c[fits][np.argsort((now[fits] ** 2).sum(1))]
    _, one = np.unique((c / STEP / .4).round(), axis=0, return_index=True)  # many end in the same place
    return c[np.sort(one)]


ACROSS = np.array([0, SIX, AREA, LENGTH / 2, LENGTH - AREA, LENGTH - SIX, LENGTH])  # x of the straight lines
ALONG = WIDTH / 2 + np.array([-WIDTH / 2, -AREA_HALF, -SIX_HALF, SIX_HALF, AREA_HALF, WIDTH / 2])  # and y of the others


Known = tuple[np.ndarray, np.ndarray, np.ndarray]  # cameras, and the lines each came from: see lay()


def no_cameras() -> Known:
    return np.zeros((0, 7)), np.zeros((0, 4), int), np.zeros((0, 4, 3))


def quadrilaterals(lines: np.ndarray, wide: float) -> tuple[np.ndarray, np.ndarray]:
    """Every two lines across the pitch with every two along it: their four crossings, and which lines.

    The crossings are (n, 2 across, 2 along, 3): first the left line across, and the lower one along.
    """
    two = np.array([(i, j) for i in range(len(lines)) for j in range(i)])
    four = np.array([(*a, *b) for a in two for b in two if not set(a) & set(b)])
    across, along = lines[four[:, :2]], lines[four[:, 2:]]
    corner = np.cross(across[:, :, None], along[:, None])
    good = (abs(corner[..., 2]) > .05).all((1, 2))
    corner, four = corner[good] / corner[good][..., 2:], four[good]
    good = (abs(corner[..., :2]) < 6 * wide).all((1, 2, 3))
    corner, four = corner[good], four[good]
    if len(corner):
        swap = corner[:, 0, :, 0].mean(1) > corner[:, 1, :, 0].mean(1)  # the left one has the smaller x
        corner[swap], four[swap] = corner[swap][:, ::-1], four[swap][:, [1, 0, 2, 3]]
        swap = corner[:, :, 0, 1].mean(1) < corner[:, :, 1, 1].mean(1)  # the lower one has the smaller y
        corner[swap], four[swap] = corner[swap][:, :, ::-1], four[swap][:, [0, 1, 3, 2]]
    return corner, four


def from_square(corner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The matrix that takes the unit square to each four crossings, and for which of them there is one."""
    p00, p10, p11, p01 = corner[:, 0, 0], corner[:, 1, 0], corner[:, 1, 1], corner[:, 0, 1]
    three = np.stack([p10, p01, p00], -1)
    good = abs(np.linalg.det(three)) > 1
    if not good.any():
        return np.zeros((0, 3, 3)), good
    k = np.linalg.solve(three[good], p11[good][..., None])
    px, py, p0 = p10[good] * k[:, 0], p01[good] * k[:, 1], -p00[good] * k[:, 2]
    return np.stack([px - p0, py - p0, p0], -1), good


# every rectangle that two lines across the pitch and two along it make: x, x, y, y
BOXES = np.array([(a, b, c, d) for i, a in enumerate(ACROSS) for b in ACROSS[i + 1:]
                  for j, c in enumerate(ALONG) for d in ALONG[j + 1:]])


def from_boxes(unit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The columns of the matrix from metres to the picture, for each of `unit` with each of BOXES."""
    x, y = BOXES[:, 0], BOXES[:, 2]
    long, wide = BOXES[:, 1] - x, BOXES[:, 3] - y
    return ((unit[:, None, :, 0] / long[:, None]).reshape(-1, 3),
            (unit[:, None, :, 1] / wide[:, None]).reshape(-1, 3),
            (unit[:, None, :, 2] - unit[:, None, :, 0] * (x / long)[:, None]
             - unit[:, None, :, 1] * (y / wide)[:, None]).reshape(-1, 3))


def real_cameras(h1: np.ndarray, h2: np.ndarray, h3: np.ndarray, wide: float) -> tuple[np.ndarray, np.ndarray]:
    """The cameras behind matrices with these columns, and which of them are one that films a match."""
    # a real camera sees x and y at a right angle and equally long; that gives the zoom, and a check
    a1, c1 = h1[:, 0] * h2[:, 0] + h1[:, 1] * h2[:, 1], h1[:, 2] * h2[:, 2]
    a2, c2 = (h1[:, :2] ** 2).sum(1) - (h2[:, :2] ** 2).sum(1), h1[:, 2] ** 2 - h2[:, 2] ** 2
    with np.errstate(all="ignore"):
        w = -(a1 * c1 + a2 * c2) / (a1 ** 2 + a2 ** 2)
        zoom = 1 / np.sqrt(w) / wide
    keep = np.flatnonzero((zoom > .5) & (zoom < 9))
    lens = np.stack([w[keep] ** .5, w[keep] ** .5, np.ones(len(keep))], 1)
    r1, r2, move = h1[keep] * lens, h2[keep] * lens, h3[keep] * lens
    n1, n2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
    fits = (abs(np.log(n1 / n2)) < .4) & (abs((r1 * r2).sum(1)) < .4 * n1 * n2)
    keep, r1, r2, move, size = keep[fits], r1[fits], r2[fits], move[fits], np.sqrt(n1 * n2)[fits][:, None]
    r1, r2, move = r1 / size, r2 / size, move / size
    r3 = np.cross(r1, r2)
    place = -np.stack([(r * move).sum(1) for r in (r1, r2, r3)], 1)
    flip = place[:, 2] < 0  # the matrix is known up to its sign
    r1[flip], r2[flip], place[flip, 2] = -r1[flip], -r2[flip], -place[flip, 2]
    ahead = np.stack([r1[:, 2], r2[:, 2], r3[:, 2]], 1)
    with np.errstate(all="ignore"):
        aim = place + ahead * (-place[:, 2] / ahead[:, 2])[:, None]
    c = np.c_[zoom[keep], aim[:, :2], place, np.arctan2(-r3[:, 0], -r3[:, 1])]
    fine = (ahead[:, 2] < -.02) & (place[:, 2] > 3) & (place[:, 2] < 60) & (place[:, 1] < 0)
    fine &= (abs(aim[:, :2]) < 140).all(1)
    fine &= (place[:, 0] > -30) & (place[:, 0] < LENGTH + 30) & (place[:, 1] > -160)
    fine &= (aim[:, 1] > place[:, 1]) & (abs(c[:, 6]) < .1)
    return c[fine], keep[fine]


def from_lines(lines: np.ndarray, wide: float, tall: float) -> Known:
    """Cameras worked out from the paint: two lines along the pitch and two across it fix a camera.

    Which lines of the pitch they are is not known, so all of them are tried. Most give a lens
    or a place that no camera has.
    """
    if len(lines) < 4:
        return no_cameras()
    lines = lines + np.outer(lines @ [wide / 2, tall / 2, 0], [0, 0, 1])  # pixels from the middle of the picture
    corner, four = quadrilaterals(lines, wide)
    unit, good = from_square(corner)
    if not len(unit):
        return no_cameras()
    c, which = real_cameras(*from_boxes(unit), wide)
    one = np.ones(len(BOXES))
    names = np.stack([np.stack([one, 0 * one, -BOXES[:, 0]], 1), np.stack([one, 0 * one, -BOXES[:, 1]], 1),
                      np.stack([0 * one, one, -BOXES[:, 2]], 1), np.stack([0 * one, one, -BOXES[:, 3]], 1)], 1)
    return c, four[good][which // len(BOXES)], names[which % len(BOXES)]


ZOOMS = np.geomspace(.6, 8, 60)


def turns(rays: np.ndarray, i: int, j: int) -> Iterator[tuple[bool, int, float, np.ndarray]]:
    """How the camera is turned if lines i and j have one direction on the grass, and k the other.

    Yields whether the two run along the pitch (or across it), k, the zoom, and the turn as its
    three axes: the direction of the two, that of k, and up. rays: (line, zoom, 3).
    """
    way = np.cross(rays[i], rays[j])
    if np.linalg.norm(way, axis=1).min() < 1e-6:
        return
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    up = np.stack([0 * ZOOMS, -way[:, 2], way[:, 1]], 1)
    up *= np.where(up[:, 1] > 0, -1, 1)[:, None] / (np.linalg.norm(up, axis=1, keepdims=True) + 1e-9)
    for along in (True, False):
        a = way * np.where(way[:, 0 if along else 2] < 0, -1, 1)[:, None]  # to the right, or away from the camera
        b = np.cross(up, a) if along else np.cross(a, up)
        for k in set(range(len(rays))) - {i, j}:
            off = (rays[k] * b).sum(1)  # 0 at the zoom where k is at a right angle to the two
            for z in np.flatnonzero(off[:-1] * off[1:] < 0):
                part = off[z] / (off[z] - off[z + 1])
                zoom, *turn = (q[z] + part * (q[z + 1] - q[z]) for q in (ZOOMS, a, b, up))
                yield along, k, zoom, np.array([v / np.linalg.norm(v) for v in turn])


def places(three: np.ndarray, along: bool, zoom: float, turn: np.ndarray, wide: float,
           tall: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The cameras with this zoom and turn, one for every way to name the three lines, and the names.

    None if such a camera looks up, or away from the pitch.
    """
    xs, ys = (ALONG, ACROSS) if along else (ACROSS, ALONG)  # of the two lines, and of the third
    ray = three @ [[zoom * wide, 0, wide / 2], [0, zoom * wide, tall / 2], [0, 0, 1]]
    p, q, s = (g.ravel() for g in np.meshgrid(xs, xs, ys))
    p, q, s = p[p != q], q[p != q], s[p != q]
    move = -np.linalg.pinv(ray) @ [ray[0] @ turn[1] * p, ray[1] @ turn[1] * q, ray[2] @ turn[0] * s]
    if not along:
        turn = turn[[1, 0, 2]]
    place, ahead = -(turn @ move).T, turn[:, 2]
    if not (ahead[2] < -.02 and ahead[1] > 0):
        return None
    aim = place - ahead * place[:, 2:] / ahead[2]
    one, no = np.ones(len(p)), np.zeros(len(p))
    pair = (no, one) if along else (one, no)
    names = np.stack([np.stack([*pair, -p], 1), np.stack([*pair, -q], 1)] + [np.stack([*pair[::-1], -s], 1)] * 2, 1)
    return np.c_[0 * p + zoom, aim[:, :2], place, 0 * p], names


def from_three(lines: np.ndarray, wide: float, tall: float) -> Known:
    """Like from_lines, from three lines, for a camera that does not lean to a side (roll 0).

    Lines with one direction on the grass meet in one point of the picture. For a given zoom that
    point tells how the camera is turned. The third line, at a right angle to them on the grass,
    fits only one zoom.
    """
    found, which, names = ([a] for a in no_cameras())
    f, middle = ZOOMS * wide, np.array([wide / 2, tall / 2, 1])
    rays = np.stack([lines[:, :1] * f, lines[:, 1:2] * f, np.outer(lines @ middle, 1 + 0 * f)], -1)  # (line, zoom, 3)
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    for i in range(len(lines)):
        for j in range(i):
            for along, k, zoom, turn in turns(rays, i, j):
                stands = places(lines[[i, j, k]], along, zoom, turn, wide, tall)
                if stands is not None:
                    found.append(stands[0])
                    which.append(np.tile([i, j, k, k], (len(stands[0]), 1)))
                    names.append(stands[1])
    c, which, names = np.concatenate(found), np.concatenate(which), np.concatenate(names)
    low, high = np.array([[0, -10, -10, -20, -140, 4, -1], [9, LENGTH + 10, WIDTH + 10, LENGTH + 20, -5, 45, 1]])
    fine = ((c >= low) & (c <= high)).all(1)
    return c[fine], which[fine], names[fine]


FIRST = 120, 4
SCATTER = 1., .6, .35  # steps around each start, large to small
COARSE = ((40, 4, 160), (30, 4, 100), (20, 5, 60))  # softness, rounds, how many are kept
FINE = (10, 5, 25), (5, 5, 12), (3, 8, 12)


def spread_out(s: Search) -> np.ndarray:
    """The best starts of every region, not many of one."""
    c = starts()
    first = np.concatenate([s.score(c[i:i + 1000], 25) for i in range(0, len(c), 1000)])
    chosen, taken = [], Counter()
    for i in first.argsort():
        place = round(c[i, 1] / 12), round(c[i, 3] / 42), round(c[i, 4] / 30), round(np.log(c[i, 0]) / .5)
        if taken[place] < 3:
            taken[place] += 1
            chosen.append(i)
        if len(chosen) == 300:
            break
    return c[chosen]


def with_paint(s: Search, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The starts `c` with the best cameras worked out from painted lines, and the best of those alone."""
    ends = straight(s.mask)
    ways = [f(through(ends), s.wide, s.tall) for f in (from_lines, from_three)]
    known = np.concatenate([lay(*way, ends, s.wide, s.tall) for way in ways])
    if len(known):
        c = np.concatenate([c[:200], known[s.score(known, 25).argsort()[:100]]])
        # Many of these are nearly right already; the rough rounds would lose them among worse ones.
        s.detail(200, 1.)  # finer than FIRST: a close view shows few metres of line
        known = known[np.unique([s.score(known, soft).argsort()[:40] for soft in (8, 20)])]
        s.detail(*FIRST)
    return c, known


def refine(s: Search, c: np.ndarray) -> np.ndarray:
    for soft, rounds, keep in FINE:
        if len(c):
            c, score = s.better(c, soft, rounds)
            c = c[s.apart(c, score, keep)]
    return c


def locate(image: np.ndarray, people: np.ndarray) -> Camera | None:
    """The camera of a picture, or None when there is not enough paint to tell."""
    k = WIDE / image.shape[1]
    small = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    s = Search(small, np.asarray(people, float).reshape(-1, 4) * k)
    if len(s.all) < 25:
        return None
    s.detail(*FIRST)
    c, known = with_paint(s, spread_out(s))
    for spread in SCATTER:
        c = s.scatter(c, spread)
    for soft, rounds, keep in COARSE:
        c, _ = s.better(c, soft, rounds)
        c = c[s.score(c, soft / 2).argsort()[:keep]]
    s.detail(400, 1.5)
    c = np.concatenate([refine(s, c), refine(s, known)])  # apart, so that the rough ones stay as rivals for `lead`
    score = s.score(c, 3)
    c, score = c[score.argsort()], np.sort(score)
    views = s.views(c)
    away = np.median(np.hypot(*np.moveaxis(views - views[:1], 1, 0)), 1)
    other = score[away > 2.5]
    h = np.diag([1 / k, 1 / k, 1]) @ to_picture(s.others(c[0], 200), s.wide, s.tall)
    shown = 1.5 * s.misses(c[:1])[2].sum()
    return Camera(h[0], float(score[0]), float(min(other, default=9) - score[0]), c[0].tolist(), h, float(shown))
