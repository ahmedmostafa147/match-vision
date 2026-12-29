"""One tap offside: the pitch, the two teams and the last defender come from the picture itself.

read()   once per picture: finds the camera (camera.py) and gives everybody a place and a team
answer() after a tap on the attacker: who is the second-last opponent, and who is nearer to the goal

What the program cannot see it says: a goalkeeper outside the picture is taken to be behind the
defenders, and the drawn pitch is shown to the user, who sees at once when it is in a wrong place.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from pydantic import BaseModel

from match_vision.offside.camera import Camera, locate
from match_vision.offside.marks import leaning
from match_vision.offside.referee import Picture
from match_vision.pitch import AREA, LENGTH, WIDTH, markings

# When a found pitch is believed, set with tools/evaluate_camera.py. SHOWN: metres of pitch line in
# view, because one corner alone fits many places (right ones had 39 or more, a wrong one 27).
MISS, LEAD, PLAY, SHOWN = .8, .03, 1.4, 35
GRASS = .26  # metres, what is left of a gap's mistake when the camera is known well; same tool
TRIES = 4000
SURE = .99
ARM = .25  # the first quarter of a person's box may be an arm, which does not count


@dataclass
class Scene:
    camera: Camera | None
    people: np.ndarray  # boxes, x1 y1 x2 y2
    place: np.ndarray  # metres, of the feet
    team: np.ndarray  # 0 or 1; -1: neither (referee, goalkeeper); -2: not on the pitch
    size: tuple[int, int]  # width and height of the picture

    @property
    def sure(self) -> bool:
        c = self.camera
        return c is not None and c.miss < MISS and c.lead > LEAD and c.shown > SHOWN and c.play(*self.size) < PLAY


def shirt(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The usual colour of the upper body, without the grass behind it (Lab)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    rows = slice(int(y1 + .18 * h), int(y1 + .48 * h) + 1)
    part = image[rows, int(x1 + .1 * w):int(x2 - .1 * w) + 1]
    colour = cv2.cvtColor(part.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    beside = np.concatenate([image[rows, max(0, int(x1 - .5 * w)):max(1, int(x1 - .1 * w))].reshape(-1, 3),
                             image[rows, int(x2 + .1 * w) + 1:int(x2 + .5 * w) + 2].reshape(-1, 3)])
    grass = np.zeros(part.shape[:2], bool)
    if len(beside) > 20:  # the shirt is what there is much less of beside the player
        near = cv2.cvtColor(beside[None].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[0]
        bins = [(q // [14, 8, 8]).astype(int) @ [10000, 100, 1] for q in (colour, near)]
        shades, here = np.unique(bins[0], return_inverse=True)
        inside = np.bincount(here.ravel()) / here.size
        outside = (bins[1][:, None] == shades).mean(0)
        grass = (outside > .5 * inside)[here.reshape(grass.shape)]
    middle = 1 - abs(np.linspace(-1, 1, part.shape[1]))  # and it is in the middle of the box
    weight = (np.broadcast_to(middle, grass.shape) + .05) * np.where(grass, .02, 1)
    colour, weight = colour.reshape(-1, 3), weight.ravel()
    order = colour.argsort(0)
    total = weight[order].cumsum(0)
    return np.array([colour[order[(total[:, i] >= total[-1, i] / 2).argmax(), i], i] for i in range(3)])


def teams(colours: np.ndarray) -> np.ndarray:
    """Two groups of alike shirts, 0 and 1. -1 for a shirt that is far from both."""
    n = len(colours)
    if n < 2:
        return np.zeros(n, int)
    c = colours * [.7, 1.4, 1.4]  # sun and shade change the lightness, not the colour
    away = np.linalg.norm(c[:, None] - c[None], axis=-1)
    best, pair = np.inf, (0, 1)
    for i in range(n):  # every two people as the examples; a few odd shirts must not decide
        for j in range(i):
            cost = np.minimum(np.minimum(away[i], away[j]), 25).sum()
            if away[i, j] > 12 and cost < best:
                best, pair = cost, (i, j)
    centre = c[list(pair)]
    for _ in range(5):
        far = np.linalg.norm(c[:, None] - centre[None], axis=-1)
        group = far.argmin(1)
        centre = np.stack([np.median(c[(group == k) & (far[:, k] < 30)], 0)
                           if ((group == k) & (far[:, k] < 30)).any() else centre[k] for k in (0, 1)])
    far = np.linalg.norm(c[:, None] - centre[None], axis=-1)
    near, other = far.min(1), far.max(1)
    return np.where((near < 32) | (near < 60) & (near < .5 * other), far.argmin(1), -1)


def read(image: np.ndarray, people: np.ndarray) -> Scene:
    people = np.asarray(people, float).reshape(-1, 4)
    camera = locate(image, people)
    team, place = np.full(len(people), -2), np.zeros((len(people), 2))
    if camera is not None and len(people):
        place = camera.metres(np.stack([people[:, [0, 2]].mean(1), people[:, 3]], 1))
        on = (place > [-1, -.5]).all(1) & (place < [LENGTH + 1, WIDTH - .3]).all(1)
        team[on] = teams(np.array([shirt(image, b) for b in people[on]]).reshape(-1, 3))
    return Scene(camera, people, place, team, image.shape[1::-1])


def drawing(camera: Camera, size: tuple[int, int]) -> list[list[list[float]]]:
    """The pitch as lines on the picture (width, height), only what is inside it."""
    middle, shapes = camera.h @ [*camera.metres([[size[0] / 2, size[1] * .7]])[0], 1], []
    for line in markings(1.):
        q = np.c_[line, np.ones(len(line))] @ camera.h.T
        front = q[:, 2] * np.sign(middle[2]) > 1e-6
        p = np.where(front[:, None], q[:, :2] / np.where(front, q[:, 2], 1)[:, None], -1e6)
        inside = front & (p > [-20, -20]).all(1) & (p < [size[0] + 20, size[1] + 20]).all(1)
        for part in np.split(np.arange(len(p)), np.flatnonzero(np.diff(inside.astype(int))) + 1):
            if inside[part[0]] and len(part) > 1:
                shapes.append(p[part].round(1).tolist())
    return shapes


def report(scene: Scene) -> dict:
    """What the page shows before the tap."""
    return {"sure": scene.sure, "lines": drawing(scene.camera, scene.size) if scene.camera else [],
            "people": [{"id": i, "box": b.round(1).tolist(), "team": int(t)}
                       for i, (b, t) in enumerate(zip(scene.people, scene.team)) if t > -2]}


# ---- the answer --------------------------------------------------------------------------

class Question(BaseModel):
    picture: str
    attacker: int
    defender: int | None = None  # chosen by the user in place of the program's choice


def reach(scene: Scene, goal: str, ids: list[int], rng: np.random.Generator) -> np.ndarray:
    """(ids, tries) metres to the goal line of the nearest part of each body that counts.

    Not known exactly: how much of the box is an arm, and the row of the grass below the body.
    A foot behind another player may be lower than the box says.
    """
    b, out = scene.people, []
    ways = np.linalg.inv(scene.camera.others)[np.arange(TRIES) % len(scene.camera.others)]
    for i in ids:
        x1, y1, x2, y2 = b[i]
        arm = rng.uniform(0, ARM, TRIES) * (x2 - x1)
        arm[0] = ARM / 2 * (x2 - x1)
        middle = (x1 + x2) / 2
        covered = any((o[0] < middle < o[2]) and o[1] < y2 < o[3] - 2 for j, o in enumerate(b) if j != i)
        row = y2 + rng.normal(0, .03, TRIES) * (y2 - y1) + covered * abs(rng.normal(0, .12, TRIES)) * (y2 - y1)
        row[0] = y2
        p = np.stack([x1 + arm if goal == "left" else x2 - arm, row, np.ones(TRIES)], 1)
        g = np.einsum("nij,nj->ni", ways, p)  # every try with another camera that fits the paint
        x = g[:, 0] / g[:, 2]
        out.append(x if goal == "left" else LENGTH - x)
    return np.array(out)


def last_defender(scene: Scene, near: np.ndarray, attacker: int, goal: str) -> tuple[int | None, str]:
    """The second-last opponent, and what is known about the goalkeeper: seen or away."""
    depth = near if goal == "left" else LENGTH - near
    theirs = 1 - scene.team[attacker] if scene.team[attacker] >= 0 else -9
    opponents = [int(i) for i in np.argsort(depth) if scene.team[i] == theirs and i != attacker]
    y = scene.place[:, 1]
    odd = [int(i) for i in np.argsort(depth) if scene.team[i] == -1 and i != attacker
           and depth[i] < AREA + 2 and abs(y[i] - WIDTH / 2) < 22]
    if odd:  # another shirt in the penalty area: the goalkeeper
        order = sorted([odd[0], *opponents], key=lambda i: depth[i])
        return (order[1] if len(order) > 1 else None), "seen"
    mouth = scene.camera.pixels([[x if goal == "left" else LENGTH - x, y] for x in (0, 5) for y in (28, 40)])
    if len(opponents) > 1 and ((mouth > 0) & (mouth < scene.size)).all() and depth[opponents[0]] < AREA:
        return opponents[1], "seen"  # the goal is in the picture, so the nearest one keeps it
    return (opponents[0] if opponents else None), "away"


def scene_of(picture: Picture) -> Scene:
    if picture.scene is None:
        picture.scene = read(picture.image, picture.people)
    return picture.scene


def answer(scene: Scene, attacker: int, defender: int | None = None) -> dict:
    if scene.camera is None or not all(0 <= i < len(scene.people) for i in (attacker, defender or 0)):
        raise ValueError("ما لقيناش الملعب في الصورة دي")
    place = scene.camera
    goal = "left" if scene.place[attacker, 0] < LENGTH / 2 else "right"  # offside needs the other half
    edge = scene.people[:, 0 if goal == "left" else 2]
    near = place.metres(np.stack([edge, scene.people[:, 3]], 1))[:, 0]
    keeper = "seen"
    if defender is None:
        defender, keeper = last_defender(scene, near, attacker, goal)
        if defender is None:
            return {"verdict": "ask", "goal": goal, "keeper": keeper}
    rng = np.random.default_rng(0)
    d, a = reach(scene, goal, [defender, attacker], rng)
    pitch_error = GRASS * rng.normal(0, 1, TRIES)
    pitch_error[0] = 0
    gap = d - a + pitch_error  # above 0: the attacker is nearer to the goal
    share = float((gap > 0).mean())
    low, high = np.quantile(gap, [.025, .975])
    to_x = (lambda m: m) if goal == "left" else (lambda m: LENGTH - m)
    lines = {who: place.pixels([[to_x(m[0]), y] for y in (0, WIDTH)]).round(1).tolist()
             for who, m in (("defender", d), ("attacker", a))}
    return {"verdict": "offside" if share >= SURE else "onside" if share <= 1 - SURE else "close",
            **leaning(share),
            "goal": goal, "keeper": keeper, "defender": int(defender), "attacker": int(attacker),
            "gap": round(float(np.median(gap)), 2), "margin": round(float(high - low) / 2, 2),
            "lines": lines}
