"""Offside line on one picture, from a few points the user marks.

Lines that are parallel on the pitch (goal line, penalty area, 6-yard box) meet in one point
of the picture, the vanishing point. The offside line of a player goes through that point and
the grass under the player, so two such lines are enough and the camera may stand anywhere
along the side. With three lines whose places are known, the gap is also given in metres.

Every mark is a few pixels wrong. The result is therefore computed again for 2000 slightly
moved sets of marks, and a side is only named when nearly all of them agree.

This file is only the geometry. The checks around it are in referee.py.
"""
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

CLICK = 2.0  # pixels, usual size of the mistake of one mark
LEAN = 0.03  # a vertical body is this much off vertical in the picture, per pixel of height
SURE = 0.99  # a side is named when this share of the moved marks agree
TRIES = 2000
MISFIT = 9.0  # three parallel lines miss one common point by more than 3 times the usual mistake


def leaning(share: float) -> dict:
    """The likelier side, named in every call however close, and the share of the tries on it.

    Exactly half is no offside: a player who is level is not offside.
    """
    return {"side": "offside" if share > .5 else "onside", "agree": round(max(share, 1 - share), 3)}


XY = tuple[float, float]


class Line(BaseModel):
    points: tuple[XY, XY]
    metres: float | None = None  # distance from the goal line, when known


class Player(BaseModel):
    part: XY  # the part of the body nearest to the goal
    ground: float  # image row of the grass straight below it


class Marks(BaseModel):
    lines: list[Line] = Field(min_length=2, max_length=4)
    goal: Literal["left", "right"]  # where the attacked goal is in the picture
    defender: Player  # the second-last opponent; the goalkeeper is usually the last
    attacker: Player


def meeting_point(lines: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The vanishing point of parallel lines, for many tries at once, and how badly they miss it.

    lines: (tries, n, 2, 2) marked points; sigma: (n,) usual mistake of a mark, in pixels.
    Each line counts by how far its own ends would have to move to reach the point, so a long
    and well placed line weighs more than a short one. The miss is a chi-square, n - 2 free.
    """
    middle, size = lines[0].mean((0, 1)), np.ptp(lines[0], axis=(0, 1)).max()
    p = np.concatenate([(lines - middle) / size, np.ones((*lines.shape[:-1], 1))], -1)
    rows = np.cross(p[:, :, 0], p[:, :, 1])
    rows /= np.linalg.norm(rows[..., :2], axis=-1, keepdims=True)
    half = np.linalg.norm(lines[0, :, 1] - lines[0, :, 0], axis=-1) / 2
    weight = np.ones(lines.shape[:2])
    for _ in range(4):
        point = np.linalg.svd(rows * weight[..., None])[2][:, -1]
        away = np.linalg.norm(point[:, None, :2] - point[:, None, 2:] * p.mean(2)[..., :2], axis=-1)
        weight = half / (away * sigma)
    miss = 2 * ((weight * (rows @ point[..., None])[..., 0]) ** 2).sum(-1)
    point = point * [size, size, 1]
    point[:, :2] += point[:, 2:] * middle
    return point, miss


def crossings(lines: np.ndarray, feet: np.ndarray, vanish: np.ndarray,
              row: float) -> tuple[np.ndarray, np.ndarray]:
    """x at an image row of the marked lines (tries, n) and of the players' lines (tries, 2).

    The marked lines are drawn through the vanishing point too, from their middle.
    """
    def at_row(through: np.ndarray) -> np.ndarray:
        through = np.concatenate([through, np.ones((*through.shape[:2], 1))], -1)
        line = np.cross(vanish[:, None], through)
        return -(line[..., 1] * row + line[..., 2]) / line[..., 0]

    return at_row(lines.mean(2)), at_row(feet)


def to_metres(x: np.ndarray, known_x: np.ndarray, metres: np.ndarray) -> np.ndarray:
    """Along one image row, metres = (a x + b) / (c x + 1). Three known lines give a, b, c."""
    m = np.broadcast_to(metres, known_x.shape)
    rows = np.stack([known_x, np.ones_like(known_x), -m * known_x], -1)
    a, b, c = np.moveaxis(np.linalg.pinv(rows) @ m[..., None], -2, 0)[..., 0]
    return (a[:, None] * x + b[:, None]) / (c[:, None] * x + 1)


def refuse(marks: Marks) -> None:
    """Say what is wrong with marks that cannot be right, before anything is computed from them."""
    lines = np.array([l.points for l in marks.lines], float)
    slope = lines[:, 1] - lines[:, 0]
    if (np.hypot(*slope.T) < 40).any():
        raise ValueError("النقطتين بتوع كل خط لازم يكونوا بعيد عن بعض")
    if (abs(slope[:, 1]) < 0.12 * abs(slope[:, 0])).any():
        raise ValueError("الخطوط دي نايمة في الصورة. محتاجين لقطة من جنب الملعب، مش من ورا المرمى")
    if any(p.ground < p.part[1] - 1 for p in (marks.defender, marks.attacker)):
        raise ValueError("نقطة الأرض لازم تكون تحت جسم اللاعب")
    known = [l.metres for l in marks.lines if l.metres is not None]
    if len(set(known)) < len(known):
        raise ValueError("فيه خطين متعلّمين بنفس النوع")


def moved_marks(lines: np.ndarray, part: np.ndarray, ground: np.ndarray,
                sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TRIES times the lines (n, 2, 2) and the players' feet (2, 2), each a little wrong in its own way.

    The first try is the marks as they are.
    """
    rng = np.random.default_rng(0)
    lines = lines + (rng.normal(0, 1, (TRIES, *lines.shape)) * sigma[:, None, None]
                     * (np.arange(TRIES) > 0)[:, None, None, None])
    shake = rng.normal(0, CLICK, (TRIES, 2, 2))
    shake[..., 0] += rng.normal(0, LEAN, (TRIES, 2)) * (ground - part[:, 1])
    shake[0] = 0
    return lines, np.stack([part[:, 0], ground], 1) + shake


def gap_in_metres(marks: Marks, x: np.ndarray, known_x: np.ndarray) -> tuple[float | None, float | None]:
    """How much nearer to the goal the attacker is, and how far off that may be. Needs three known lines."""
    use = [i for i, l in enumerate(marks.lines) if l.metres is not None]
    if len(use) < 3:
        return None, None
    place = to_metres(x, known_x[:, use], np.array([marks.lines[i].metres for i in use], float))
    gaps = place[:, 0] - place[:, 1]  # distance to the goal line: smaller is nearer
    low, high = np.quantile(gaps, [0.025, 0.975])
    return round(float(gaps[0]), 2), round(float(high - low) / 2, 2)


def to_draw(lines: np.ndarray, feet: np.ndarray, vanish: np.ndarray) -> dict:
    """The offside line of each player as marked, and the band that holds 95% of the tries.

    lines (n, 2, 2) as marked, feet (tries, 2, 2), vanish: the point as marked.
    """
    rows = np.r_[lines[..., 1].ravel(), feet[0, :, 1]]
    top, bottom = rows.min() - 10, rows.max() + 0.15 * np.ptp(rows) + 10

    def through(x: float, ground: float) -> list[list[float]]:
        line = np.cross(vanish, [x, ground, 1])
        return [[round(float(-(line[1] * y + line[2]) / line[0]), 1), round(float(y), 1)]
                for y in (top, bottom)]

    spread = np.quantile(feet[..., 0], [0.025, 0.975], axis=0) - feet[0, :, 0]
    return {name: {"line": through(x, ground), "band": [through(x + s, ground) for s in spread[:, i]]}
            for i, (name, (x, ground)) in enumerate(zip(("defender", "attacker"), feet[0]))}


def judge(marks: Marks, sigma: list[float] | None = None) -> dict:
    """sigma: usual mistake of each line's marks in pixels, when better than a hand's."""
    refuse(marks)
    people = (marks.defender, marks.attacker)
    part, ground = np.array([p.part for p in people], float), np.array([p.ground for p in people])
    sigma = np.full(len(marks.lines), CLICK) if sigma is None else np.array(sigma, float)
    lines, feet = moved_marks(np.array([l.points for l in marks.lines], float), part, ground, sigma)
    vanish, miss = meeting_point(lines, sigma)
    known_x, x = crossings(lines, feet, vanish, ground.mean())

    toward = -1 if marks.goal == "left" else 1
    known = sorted((l.metres, i) for i, l in enumerate(marks.lines) if l.metres is not None)
    order = [known_x[0, i] * -toward for _, i in known]  # grows away from the goal
    if order != sorted(order):
        raise ValueError("ترتيب الخطوط مش راكب مع مكان المرمى. راجع نوع كل خط، والمرمى يمين ولا شمال")

    ahead = toward * (x[:, 1] - x[:, 0])  # pixels; above 0: the attacker is nearer to the goal
    share = float((ahead > 0).mean())
    gap, margin = gap_in_metres(marks, x, known_x)
    return {"verdict": "offside" if share >= SURE else "onside" if share <= 1 - SURE else "close",
            **leaning(share), "gap": gap, "margin": margin,
            "misfit": len(marks.lines) > 2 and bool(miss[0] > MISFIT), "vanish": vanish[0].tolist(),
            "lines": to_draw(lines[0], feet, vanish[0])}
