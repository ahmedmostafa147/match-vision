"""The offside page and its API on this computer. The checks themselves are in referee.py."""
import threading
import uuid
from collections import OrderedDict
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from etv.paint import find_line
from etv.referee import Case, Picture, decide
from etv.scene import Question, answer, report, scene_of

KEEP = 12  # pictures in memory
MAX_BYTES = 40 * 1024 * 1024

router = APIRouter()
yolo_lock = threading.Lock()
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


class Shot(BaseModel):
    picture: str


@router.post("/api/offside/scene")
def scene(shot: Shot) -> dict:
    """The pitch, the players and their teams, found without any mark."""
    if shot.picture not in pictures:
        raise HTTPException(404, "الصورة مش موجودة. حطها تاني")
    return report(scene_of(pictures[shot.picture]))


@router.post("/api/offside/answer")
def one_tap(question: Question) -> dict:
    if question.picture not in pictures:
        raise HTTPException(404, "الصورة مش موجودة. حطها تاني")
    try:
        return answer(scene_of(pictures[question.picture]), question.attacker, question.defender)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


class Tap(BaseModel):
    picture: str
    point: tuple[float, float]
    near: float = Field(10, ge=3, le=40)  # pixels


@router.post("/api/offside/line")
def line(tap: Tap) -> list | None:
    """The painted line under one tap, or null."""
    if tap.picture not in pictures:
        raise HTTPException(404, "الصورة مش موجودة. حطها تاني")
    found = find_line(pictures[tap.picture].image, tap.point, tap.near)
    return None if found is None else found.tolist()
