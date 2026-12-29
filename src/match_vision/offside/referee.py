"""Checks around the offside line, so that a wrong mark gives a question and not a wrong answer.

lines      each marked line is moved onto the white paint; three lines must meet in one point
defender   YOLO finds everybody nearer to the goal than the marked defender; exactly one of
           them may be an opponent (usually the goalkeeper), or the marked one is not second-last
moment     the marks are followed to the pictures just before and after; the answer must hold
ball       behind the ball nobody is offside
second     another person marks the same picture without seeing the first answer

A side is named only when no check objects. There is no server and no model in this file: the local
server (page.py) and the public page, where it runs inside the browser, both use it.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from pydantic import BaseModel

from match_vision.offside.marks import CLICK, Marks, Player, judge
from match_vision.offside.paint import snap

PAINT = 0.5  # pixels, usual mistake of a line that was moved onto the paint
ALIKE = 0.6  # correlation, 1 is the same: below it a player is not taken for the same one


@dataclass
class Picture:
    image: np.ndarray
    people: np.ndarray  # boxes, x1 y1 x2 y2
    scene: object = None  # what scene.py found in it, kept for the next question


# ---- lines -------------------------------------------------------------------------------

def on_paint(image: np.ndarray, marks: Marks) -> tuple[Marks, list[float], list[int], float]:
    """Marks moved onto the paint, the mistake left in each line, lines without paint, bend."""
    lines, sigma, missing, most = [], [], [], 0.0
    for i, line in enumerate(marks.lines):
        found = snap(image, np.array(line.points))
        if found is None:
            missing += [i] if line.metres is not None else []  # a stripe of grass has no paint
            lines.append(line)
            sigma.append(CLICK)
            continue
        points, bend = found
        lines.append(line.model_copy(update={"points": points.tolist()}))
        sigma.append(PAINT + bend)
        most = max(most, bend)
    return marks.model_copy(update={"lines": lines}), sigma, missing, most


# ---- defender ----------------------------------------------------------------------------

def box_of(people: np.ndarray, player: Player) -> int | None:
    """The person a mark belongs to: the box around the mark whose feet are nearest to it."""
    if not len(people):
        return None
    (x, y), wide = player.part, 0.25 * (people[:, 2] - people[:, 0]) + 3
    tall = 0.1 * (people[:, 3] - people[:, 1]) + 3
    inside = ((people[:, 0] - wide < x) & (x < people[:, 2] + wide)
              & (people[:, 1] - tall < y) & (y < people[:, 3] + tall))
    away = np.hypot((people[:, 0] + people[:, 2]) / 2 - x, people[:, 3] - player.ground)
    away[~inside] = np.inf
    return int(away.argmin()) if inside.any() else None


def ahead_of(point: tuple[float, float], goal: str, vanish: np.ndarray, x, y) -> np.ndarray:
    """How far places in the picture are past the offside line of a point, toward the goal."""
    line = np.cross(vanish, [*point, 1])
    return (-1 if goal == "left" else 1) * (x + (line[1] * y + line[2]) / line[0])


def edges(people: np.ndarray, goal: str) -> np.ndarray:
    """The side of each person's box that is nearest to the goal."""
    return people[:, 0 if goal == "left" else 2]


def nearer_to_goal(people: np.ndarray, marks: Marks, vanish: np.ndarray) -> list[int]:
    """Everybody who may be nearer to the goal than the marked defender, the nearest first."""
    if not len(people):
        return []
    defender = marks.defender.part[0], marks.defender.ground
    past = ahead_of(defender, marks.goal, vanish, edges(people, marks.goal), people[:, 3])
    near = past > 0
    for line in marks.lines:
        if line.metres == 0:  # behind the goal line: photographers and substitutes
            middle, wide = people[:, [0, 2]].mean(1), people[:, 2] - people[:, 0]
            near &= ahead_of(line.points[0], marks.goal, vanish, middle, people[:, 3]) < wide
    near[[i for i in (box_of(people, marks.defender), box_of(people, marks.attacker))
          if i is not None]] = False
    return [int(i) for i in np.argsort(-past) if near[i]]


def level(marks: Marks, sigma: list[float], box: np.ndarray) -> bool:
    """Is this opponent level with the marked defender, and is the answer the same with both?

    Two defenders often stand in one line. Then it does not matter which of them was marked.
    """
    foot = float(box[3])
    middle, edge = (Player(part=(float(x), foot), ground=foot)
                    for x in (box[[0, 2]].mean(), edges(box[None], marks.goal)[0]))
    return (judge(marks.model_copy(update={"attacker": middle}), sigma)["verdict"] == "close"
            and judge(marks.model_copy(update={"defender": edge}), sigma)["verdict"] == judge(marks, sigma)["verdict"])


# ---- moment ------------------------------------------------------------------------------

def flow(a: np.ndarray, b: np.ndarray, points: np.ndarray,
         guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where points of picture a are in picture b (optical flow), and which were really found."""
    how = {"winSize": (21, 21), "maxLevel": 4, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
    p = points.astype(np.float32).reshape(-1, 1, 2)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, guess.astype(np.float32).reshape(-1, 1, 2).copy(), **how)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, p.copy(), **how)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - p, axis=(1, 2)) < 0.7)
    return q[:, 0], good


def moved(a: np.ndarray, b: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """How far a person went between two pictures of a camera that stands still, in pixels.

    The upper body is looked for around its old place, no further than anybody can get in
    0.04 s: 10 m/s is 0.4 m, or 0.22 of a body's height; up and down in the picture less.
    """
    x1, y1, x2, y2 = box
    tall, wide = y2 - y1, x2 - x1
    left, top = round(x1 + 0.1 * wide), round(y1)
    right, bottom = round(x2 - 0.1 * wide), round(y1 + 0.6 * tall)
    dx, dy = max(3, round(0.3 * tall)), max(3, round(0.12 * tall))
    if left - dx < 0 or top - dy < 0 or right + dx > a.shape[1] or bottom + dy > a.shape[0] or right - left < 6:
        return None
    fit = cv2.matchTemplate(b[top - dy:bottom + dy, left - dx:right + dx], a[top:bottom, left:right],
                            cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(fit)
    if best < ALIKE or not (0 < x < 2 * dx and 0 < y < 2 * dy):
        return None

    def between(before: float, at: float, after: float) -> float:  # top of a parabola
        return (before - after) / (2 * (before - 2 * at + after)) if before - 2 * at + after else 0.0

    return np.array([x - dx + between(fit[y, x - 1], best, fit[y, x + 1]),
                     y - dy + between(fit[y - 1, x], best, fit[y + 1, x])])


def follow(a: Picture, b: np.ndarray, marks: Marks) -> Marks | None:
    """The same marks in a picture taken a moment earlier or later, or None if they are lost.

    The camera turns and zooms in between: most points of the picture tell how. A player's
    own movement is that of the upper body, because a planted foot is lost in the grass.
    """
    if a.image.shape != b.shape:
        return None
    one, two = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (a.image, b))
    still = np.full(one.shape, 255, np.uint8)
    for x1, y1, x2, y2 in a.people.astype(int):
        still[max(0, y1):y2, max(0, x1):x2] = 0
    corners = cv2.goodFeaturesToTrack(one, 1000, 0.005, 12, mask=still)
    if corners is None or len(corners) < 40:
        return None
    shift = cv2.phaseCorrelate(np.float32(one), np.float32(two))[0]  # a fast pan needs a first guess
    there, good = flow(one, two, corners[:, 0], corners[:, 0] + shift)
    if good.sum() < 40:
        return None
    camera, inliers = cv2.findHomography(corners[good, 0], there[good], cv2.RANSAC, 1.5)
    if camera is None or inliers.mean() < 0.5:
        return None

    def carried(points) -> np.ndarray:
        return cv2.perspectiveTransform(np.float64(points).reshape(1, -1, 2), camera)[0]

    steady = cv2.warpPerspective(b, camera, (b.shape[1], b.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    players = {}
    for who in ("defender", "attacker"):
        player = getattr(marks, who)
        box = box_of(a.people, player)
        step = None if box is None else moved(a.image, steady, a.people[box])
        if step is None:
            return None
        part, ground = carried(np.array([player.part, (player.part[0], player.ground)]) + step)
        players[who] = Player(part=tuple(part), ground=max(ground[1], part[1]))
    lines = [l.model_copy(update={"points": carried(l.points).tolist()}) for l in marks.lines]
    return marks.model_copy(update={"lines": lines, **players})


# ---- the answer --------------------------------------------------------------------------

class Case(BaseModel):
    marks: Marks
    picture: str
    before: str | None = None
    after: str | None = None
    ball: Player | None = None
    second: Marks | None = None  # marked by somebody else
    theirs: dict[int, bool] = {}  # person in the picture -> plays for the defending team
    hidden: bool = False  # an opponent nearer to the goal is outside the picture or covered


def cm(metres: float) -> str:
    return f"{metres:.1f} متر" if metres >= 1 else f"{metres * 100:.0f} سم"


def check(name: str, state: str, text: str) -> dict:
    """state: ok, bad (it objects), ask (a question to the user) or none (nothing to check with)."""
    return {"name": name, "state": state, "text": text}


def check_lines(marks: Marks, missing: list[int], bend: float, misfit: bool) -> dict:
    if missing:
        names = " و".join(str(i + 1) for i in missing)
        return check("lines", "bad", f"مفيش خط أبيض عند خط {names}. قرّب النقطتين من نص الخط.")
    if misfit:
        return check("lines", "bad", "الخطوط مش بتتقابل في نقطة واحدة. واحد منهم مش موازي لخط المرمى.")
    if bend > 1.5:
        return check("lines", "ok", f"الخطوط راكبة على الدهان، بس العدسة حانياها {bend:.0f} بكسل، فوسّعنا هامش الغلط.")
    if len(marks.lines) >= 3:
        return check("lines", "ok", "الخطوط راكبة على الدهان وبتتقابل في نقطة واحدة.")
    if any(l.metres is None for l in marks.lines):
        return check("lines", "none",
                     "فيه خط من علامات النجيلة، ومفيش خط تالت يأكد إنه موازي لخط المرمى. راجعه بنفسك.")
    return check("lines", "ok", "الخطين راكبين على الدهان. خط تالت يأكد إنهم متوازيين.")


def check_defender(case: Case, marks: Marks, sigma: list[float], people: np.ndarray, near: list[int]) -> dict:
    """near: everybody nearer to the goal than the marked defender."""
    ours = [i for i in near if case.theirs.get(i)]
    opponents = len(ours) + case.hidden
    if any(i not in case.theirs for i in near):
        return check("defender", "ask", "فيه ناس أقرب للمرمى من المدافع. مين فيهم من الدفاع أو الحارس؟")
    if opponents > 1 and level(marks, sigma, people[ours[1 - case.hidden]]):
        return check("defender", "ok", "فيه مدافع تاني على نفس الخط تقريبًا، والحكم واحد مع الاتنين.")
    if opponents > 1:
        return check("defender", "bad",
                     f"فيه {opponents} من الدفاع أقرب للمرمى منه، فهو مش آخر تاني لاعب. علّم اللي قبله.")
    if not opponents:
        return check("defender", "ask",
                     "ده آخر واحد من الدفاع في الصورة، والمطلوب آخر تاني واحد. الحارس مستخبي أو برا الصورة؟")
    return check("defender", "ok", "واحد بس من الدفاع أقرب منه للمرمى، فهو آخر تاني لاعب. اتأكد إن الحارس محسوب.")


def check_ball(ball: Player | None, marks: Marks, sigma: list[float], result: dict) -> tuple[dict, dict]:
    """The check, and what the ball makes of the answer: its verdict, side and agree."""
    answer = {k: result[k] for k in ("verdict", "side", "agree")}
    if ball is None:
        return check("ball", "none", "راجع بنفسك: الكورة ورا المهاجم، والمهاجم في نص ملعب الخصم."), answer
    behind = judge(marks.model_copy(update={"defender": ball}), sigma)
    if "onside" in (result["side"], behind["side"]):  # one of the two is enough for no offside
        answer["agree"] = max(r["agree"] for r in (result, behind) if r["side"] == "onside")
        answer["side"] = "onside"
    else:
        answer["agree"] = min(result["agree"], behind["agree"])  # both are needed for offside
    if behind["verdict"] == "onside" or (behind["verdict"] == "close" and result["verdict"] == "offside"):
        answer["verdict"] = behind["verdict"]
    text = {"offside": "الكورة ورا المهاجم.", "onside": "الكورة قدام المهاجم، فمفيش تسلل.",
            "close": "المهاجم والكورة قريبين أوي من نفس الخط."}[behind["verdict"]]
    return check("ball", "bad" if behind["verdict"] == "close" else "ok", text), answer


def judge_moment(picture: Picture, image: np.ndarray, marks: Marks, sigma: list[float]) -> dict | None:
    """The answer in a picture a moment earlier or later, or None if the marks cannot be followed."""
    there = follow(picture, image, marks)
    if there is None:
        return None
    there, sigma_there, missing, _ = on_paint(image, there)
    return None if missing else judge(there, [max(a, b) for a, b in zip(sigma, sigma_there)])


def check_moment(picture: Picture, moments: list[np.ndarray], marks: Marks, sigma: list[float], result: dict,
                 verdict: str) -> dict:
    """verdict: with the ball. Nobody is offside behind it, whatever the players do."""
    if not moments:
        return check("moment", "none", "صورة واحدة، فلحظة التمريرة مش متراجعة. حط الفيديو عشان نراجعها.")
    others = [judge_moment(picture, image, marks, sigma) for image in moments]
    if None in others or len(moments) < 2:
        return check("moment", "none",
                     "ما قدرناش نتابع اللاعبين في الصورة اللي قبل واللي بعد. راجع اللحظة بنفسك.")
    change = ""
    if result["gap"] is not None:
        change = f" الفرق بيتغيّر {cm(max(abs(o['gap'] - result['gap']) for o in others))} في الصورة الواحدة."
    if verdict == "onside" or all(o["verdict"] == result["verdict"] for o in others):
        return check("moment", "ok", "الحكم ثابت في الصورة اللي قبل واللي بعد." + change)
    return check("moment", "bad", "الحكم بيتغيّر لو اللحظة اتحركت صورة واحدة." + change)


def check_second(image: np.ndarray, marks: Marks, second: Marks | None, result: dict) -> dict:
    if second is None:
        return check("second", "none", "خلّي حد تاني يعلّم من غير ما يشوف نتيجتك.")
    second, sigma, missing, _ = on_paint(image, second)
    other = judge(second, sigma)
    if any(np.hypot(*np.subtract(getattr(marks, who).part, getattr(second, who).part)) > 0.02 * image.shape[1]
           for who in ("defender", "attacker")):
        return check("second", "bad", "التعليم التاني على لاعب تاني.")
    if missing or other["misfit"] or other["verdict"] != result["verdict"]:
        return check("second", "bad", "التعليم التاني طلّع نتيجة مختلفة.")
    return check("second", "ok", "التعليم التاني طلّع نفس الحكم.")


def final(verdict: str, checks: list[dict]) -> str:
    """The verdict that is left after all checks."""
    states = {c["name"]: c["state"] for c in checks}
    if "bad" in (states["lines"], states["defender"]):
        return "wrong"  # the marks are wrong: nothing to say about offside
    if states["defender"] == "ask":
        return "ask"
    return "close" if "bad" in (states["moment"], states["second"]) else verdict


def decide(case: Case, picture: Picture, before: np.ndarray | None = None,
           after: np.ndarray | None = None) -> dict:
    marks, sigma, missing, bend = on_paint(picture.image, case.marks)
    result = judge(marks, sigma)
    near = nearer_to_goal(picture.people, marks, np.array(result["vanish"]))
    ball, answer = check_ball(case.ball, marks, sigma, result)
    moments = [i for i in (before, after) if i is not None]
    checks = [check_lines(marks, missing, bend, result["misfit"]),
              check_defender(case, marks, sigma, picture.people, near),
              ball,
              check_moment(picture, moments, marks, sigma, result, answer["verdict"]),
              check_second(picture.image, marks, case.second, result)]
    return result | answer | {
        "verdict": final(answer["verdict"], checks), "checks": checks, "marked": [l.points for l in marks.lines],
        "people": [{"id": i, "box": picture.people[i].round(1).tolist()} for i in near]}
