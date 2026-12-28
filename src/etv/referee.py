"""Checks around the offside line, so that a wrong mark gives a question and not a wrong answer.

lines      each marked line is moved onto the white paint; three lines must meet in one point
defender   YOLO finds everybody nearer to the goal than the marked defender; exactly one of
           them may be an opponent (usually the goalkeeper), or the marked one is not second-last
moment     the marks are followed to the pictures just before and after; the answer must hold
ball       behind the ball nobody is offside
second     another person marks the same picture without seeing the first answer

A side is named only when no check objects. Pictures stay in the memory of this computer.
"""
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from etv.offside import CLICK, Marks, Player, judge
from etv.paint import snap

PAINT = 0.5  # pixels, usual mistake of a line that was moved onto the paint
ALIKE = 0.6  # correlation, 1 is the same: below it a player is not taken for the same one
KEEP = 12  # pictures in memory
MAX_BYTES = 40 * 1024 * 1024

router = APIRouter()
yolo_lock = threading.Lock()


@dataclass
class Picture:
    image: np.ndarray
    people: np.ndarray  # boxes, x1 y1 x2 y2


pictures: OrderedDict[str, Picture] = OrderedDict()


@cache
def yolo():
    from ultralytics import YOLO
    return YOLO("models/yolo11n.pt")


def find_people(image: np.ndarray) -> np.ndarray:
    """On the CPU, so that it also works while the graphics card is busy with a match."""
    with yolo_lock:
        found = yolo().predict(image, imgsz=1920, conf=0.15, classes=[0], device="cpu",
                               max_det=100, verbose=False)[0]
    return found.boxes.xyxy.cpu().numpy().astype(float)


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


def nearer_to_goal(people: np.ndarray, marks: Marks, vanish: np.ndarray) -> list[int]:
    """Everybody who may be nearer to the goal than the marked defender."""
    toward = -1 if marks.goal == "left" else 1

    def ahead_of(point: tuple[float, float], x: np.ndarray, y: np.ndarray) -> np.ndarray:
        line = np.cross(vanish, [*point, 1])
        return toward * (x + (line[1] * y + line[2]) / line[0])

    if not len(people):
        return []
    edge = people[:, 0 if toward < 0 else 2]  # the side of the box that is nearest to the goal
    near = ahead_of((marks.defender.part[0], marks.defender.ground), edge, people[:, 3]) > 0
    for line in marks.lines:
        if line.metres == 0:  # behind the goal line: photographers and substitutes
            middle, wide = people[:, [0, 2]].mean(1), people[:, 2] - people[:, 0]
            near &= ahead_of(line.points[0], middle, people[:, 3]) < wide
    near[[i for i in (box_of(people, marks.defender), box_of(people, marks.attacker))
          if i is not None]] = False
    return np.flatnonzero(near).tolist()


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


def combine(answers: list[str]) -> str:
    """One answer only if all are the same."""
    return answers[0] if len(set(answers)) == 1 else "close"


def cm(metres: float) -> str:
    return f"{metres:.1f} متر" if metres >= 1 else f"{metres * 100:.0f} سم"


def decide(case: Case, picture: Picture, before: np.ndarray | None = None,
           after: np.ndarray | None = None) -> dict:
    marks, sigma, missing, bend = on_paint(picture.image, case.marks)
    result = judge(marks, sigma)
    checks: list[dict] = []

    def check(name: str, state: str, text: str) -> None:
        checks.append({"name": name, "state": state, "text": text})

    # lines
    if missing:
        names = " و".join(str(i + 1) for i in missing)
        check("lines", "bad", f"مفيش خط أبيض عند خط {names}. قرّب النقطتين من نص الخط.")
    elif result["misfit"]:
        check("lines", "bad", "الخطوط مش بتتقابل في نقطة واحدة. واحد منهم مش موازي لخط المرمى.")
    elif bend > 1.5:
        check("lines", "ok", f"الخطوط راكبة على الدهان، بس العدسة حانياها {bend:.0f} بكسل، فوسّعنا هامش الغلط.")
    elif len(marks.lines) < 3:
        check("lines", "ok", "الخطين راكبين على الدهان. خط تالت يأكد إنهم متوازيين.")
    else:
        check("lines", "ok", "الخطوط راكبة على الدهان وبتتقابل في نقطة واحدة.")

    # defender
    near = nearer_to_goal(picture.people, marks, np.array(result["vanish"]))
    unknown = [i for i in near if i not in case.theirs]
    opponents = sum(case.theirs.get(i, False) for i in near) + case.hidden
    if opponents > 1:
        check("defender", "bad", f"فيه {opponents} من الدفاع أقرب للمرمى منه، فهو مش آخر تاني لاعب. علّم اللي قبله.")
    elif unknown:
        check("defender", "ask", "فيه ناس أقرب للمرمى من المدافع. مين فيهم من الدفاع أو الحارس؟")
    elif not opponents:
        check("defender", "ask", "ده آخر واحد من الدفاع في الصورة، والمطلوب آخر تاني واحد. الحارس مستخبي أو برا الصورة؟")
    else:
        check("defender", "ok", "واحد بس من الدفاع أقرب منه للمرمى، فهو آخر تاني لاعب. اتأكد إن الحارس محسوب.")

    answers = [result["verdict"]]

    # ball
    if case.ball:
        behind = judge(marks.model_copy(update={"defender": case.ball}), sigma)["verdict"]
        check("ball", "bad" if behind == "close" else "ok",
              {"offside": "الكورة ورا المهاجم.", "onside": "الكورة قدام المهاجم، فمفيش تسلل.",
               "close": "المهاجم والكورة قريبين أوي من نفس الخط."}[behind])
        if behind == "onside":
            answers = ["onside"]
        elif behind == "close" and answers == ["offside"]:
            answers = ["close"]
    else:
        check("ball", "none", "راجع بنفسك: الكورة ورا المهاجم، والمهاجم في نص ملعب الخصم.")

    # moment
    moments = [i for i in (before, after) if i is not None]
    if not moments:
        check("moment", "none", "صورة واحدة، فلحظة التمريرة مش متراجعة. حط الفيديو عشان نراجعها.")
    else:
        others = []
        for image in moments:
            there = follow(picture, image, marks)
            if there is not None:
                there, sigma_there, lost, _ = on_paint(image, there)
                others.append(judge(there, [max(a, b) for a, b in zip(sigma, sigma_there)]) if not lost else None)
            else:
                others.append(None)
        if None in others or len(moments) < 2:
            check("moment", "none", "ما قدرناش نتابع اللاعبين في الصورة اللي قبل واللي بعد. راجع اللحظة بنفسك.")
        else:
            change = ""
            if result["gap"] is not None:
                change = f" الفرق بيتغيّر {cm(max(abs(o['gap'] - result['gap']) for o in others))} في الصورة الواحدة."
            same = answers == ["onside"] or all(o["verdict"] == result["verdict"] for o in others)
            check("moment", "ok" if same else "bad",
                  ("الحكم ثابت في الصورة اللي قبل واللي بعد." if same
                   else "الحكم بيتغيّر لو اللحظة اتحركت صورة واحدة.") + change)
            if not same:
                answers.append("close")

    # second
    if case.second:
        second, sigma2, lost, _ = on_paint(picture.image, case.second)
        other = judge(second, sigma2)
        far = any(np.hypot(*np.subtract(getattr(marks, who).part, getattr(second, who).part))
                  > 0.02 * picture.image.shape[1] for who in ("defender", "attacker"))
        agree = not lost and not far and not other["misfit"] and other["verdict"] == result["verdict"]
        check("second", "ok" if agree else "bad",
              "التعليم التاني طلّع نفس الحكم." if agree else
              "التعليم التاني على لاعب تاني." if far else "التعليم التاني طلّع نتيجة مختلفة.")
        if not agree:
            answers.append("close")
    else:
        check("second", "none", "خلّي حد تاني يعلّم من غير ما يشوف نتيجتك.")

    states = {c["name"]: c["state"] for c in checks}
    if states["lines"] == "bad" or states["defender"] == "bad":
        verdict = "wrong"  # the marks are wrong: nothing to say about offside
    elif states["defender"] == "ask":
        verdict = "ask"
    else:
        verdict = combine(answers)
    return result | {"verdict": verdict, "checks": checks,
                     "marked": [l.points for l in marks.lines],
                     "people": [{"id": i, "box": picture.people[i].round(1).tolist()} for i in near]}


# ---- HTTP --------------------------------------------------------------------------------

@router.get("/offside", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("offside.html"))


@router.post("/api/offside/picture")
async def add_picture(request: Request, people: bool = True) -> dict:
    """Body: the image file itself. It is kept in memory only, and never leaves this computer."""
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "الصورة كبيرة أوي")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise HTTPException(422, "الملف ده مش صورة")
    boxes = await run_in_threadpool(find_people, image) if people else np.zeros((0, 4))
    key = uuid.uuid4().hex
    pictures[key] = Picture(image, boxes)
    while len(pictures) > KEEP:
        pictures.popitem(last=False)
    return {"id": key, "people": len(boxes)}


@router.post("/api/offside")
def offside(case: Case) -> dict:
    found = [pictures.get(i) if i else None for i in (case.picture, case.before, case.after)]
    if found[0] is None:
        raise HTTPException(404, "الصورة مش موجودة. حطها تاني")
    try:
        return decide(case, found[0], *(p.image if p else None for p in found[1:]))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
