"""New match page: upload a video, mark the pitch on one picture, and let the clips be made.

A match that is not finished is a folder data/matches/<id>/ with the video and upload.json.
Everything the user did is on disk, so a restart loses only the analysis that was running.
It is finished when runs/clips/<id>/clips.json exists; the review page takes over from there.
"""
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from match_vision import config
from match_vision.clips import review
from match_vision.clips.matches import Match
from match_vision.clips.panorama import Panorama
from match_vision.pitch import AREA, LANDMARKS, LENGTH, WIDTH, markings

ROOT = Path("data/matches")
EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SPARE = 2 * 1024 ** 3  # disk space to leave for the clips and for Windows
PIECE = 4 * 1024 ** 2
# With 6 points the pitch could be 9 m wrong without any sign of it; with 8, 2 m at worst.
MIN_POINTS = 8
WRONG = 0.01  # of the image width, from the marked point to where the others put it

log = logging.getLogger(__name__)
router = APIRouter()
one_match = threading.Lock()  # one analysis at a time
# Held from asking whether a match may change until it has changed. Without it two quick clicks on
# start both got a yes, and the second analysis deleted the clips of the first.
changing = threading.Lock()


class Cancelled(Exception):
    pass


@dataclass
class Job:
    step: str = "queued"  # queued, detect, cut
    done: int = 0
    total: int = 0
    began: float = 0.0  # when this step started
    cancel: bool = False
    error: str | None = None


jobs: dict[str, Job] = {}  # running, or failed since the server started


class Points(BaseModel):
    points: dict[str, tuple[float, float]]


def read(match_id: str) -> dict:
    path = ROOT / match_id / "upload.json"
    if not re.fullmatch("m[0-9a-f]{8}", match_id) or not path.is_file():
        raise HTTPException(404, "الماتش مش موجود")
    return json.loads(path.read_text(encoding="utf8"))


def write(match_id: str, info: dict) -> None:
    part = ROOT / match_id / "upload.json.part"
    part.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf8")
    os.replace(part, ROOT / match_id / "upload.json")


def running(match_id: str) -> bool:
    return match_id in jobs and jobs[match_id].error is None


def finished(match_id: str) -> bool:
    return (review.MATCHES / match_id / "clips.json").is_file()


def editable(match_id: str) -> dict:
    info = read(match_id)
    if running(match_id) or finished(match_id):
        raise HTTPException(409, "الماتش ده بيتحلل أو خلص خلاص")
    return info


def public(match_id: str) -> dict:
    info, job = read(match_id), jobs.get(match_id)
    state = "done" if finished(match_id) else "running" if running(match_id) else "points"
    d = info | {"id": match_id, "state": state, "error": job.error if job else None}
    if state == "running":
        passed = time.time() - job.began
        d |= {"step": job.step, "done": job.done, "total": job.total,
              "left_s": passed / job.done * (job.total - job.done) if job.done > 10 else None}
    return d


def look_at(video: Path) -> dict:
    """Size and length, or ValueError when it is not a video we can work with."""
    try:
        with av.open(str(video)) as v:
            s = v.streams.video[0]
            length = s.duration * s.time_base if s.duration else (v.duration or 0) / av.time_base
            info = {"width": s.cctx.width, "height": s.cctx.height, "length": float(length)}
            next(v.decode(s))
            if not s.average_rate or info["length"] < 1:
                raise ValueError("no length")
    except (av.FFmpegError, IndexError, StopIteration, ValueError) as exc:
        raise ValueError("الملف ده مش فيديو سليم") from exc
    return info


def check(info: dict, points: dict[str, tuple[float, float]]) -> dict:
    """How well the marked points agree, and the pitch lines they give, to draw on the picture."""
    result = {"errors": {}, "lines": [], "ready": False, "suspect": None, "problem": None}
    if len(points) < MIN_POINTS:
        return result
    names = list(points)
    metres = np.array([LANDMARKS[k][1] for k in names], float)
    if not (metres[:, 0].min() <= AREA and metres[:, 0].max() >= LENGTH - AREA
            and metres[:, 1].min() < WIDTH / 2 < metres[:, 1].max()):
        return result | {"problem": "علّم نقط من الناحيتين: الشمال واليمين، والقريب والبعيد."}
    pixels, size = np.array([points[k] for k in names], float), (info["width"], info["height"])

    def miss(use: np.ndarray, refine: bool = False) -> tuple[Panorama, np.ndarray]:
        pitch = Panorama(pixels[use], metres[use], size, refine)
        return pitch, np.linalg.norm(pitch.pixels(metres[use]) - pixels[use], axis=1)

    every = np.arange(len(names))
    pitch, errors = miss(every, refine=True)
    result["errors"] = {k: round(float(e), 1) for k, e in zip(names, errors)}
    result["ready"] = bool(errors.max() <= WRONG * info["width"])
    if not result["ready"]:  # the wrong point is the one without which the others agree best
        result["suspect"] = names[min(every, key=lambda i: miss(np.delete(every, i))[1].max())]
    for line in markings(.25):
        p = pitch.pixels(line)
        if np.isfinite(p).all() and abs(p).max() < 5 * info["width"]:
            result["lines"].append(p.round(1).tolist())
    return result


@router.get("/new", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("new.html"))


@router.get("/api/landmarks")
def landmarks() -> dict:
    return {"min": MIN_POINTS, "lines": [line.round(2).tolist() for line in markings(.25)],
            "points": [{"key": k, "name": n, "x": x, "y": y} for k, (n, (x, y)) in LANDMARKS.items()]}


@router.get("/api/uploads")
def list_uploads() -> list[dict]:
    """The matches that still need something: points, or time to be analysed."""
    found = (public(p.parent.name) for p in sorted(ROOT.glob("m*/upload.json"),
                                                   key=lambda p: p.stat().st_ctime))
    return [m for m in found if m["state"] != "done"]


@router.put("/api/uploads", status_code=201)
async def upload(request: Request, name: str) -> dict:
    """The body is the video itself, written straight to its place.

    A form upload would first be stored whole in the temp folder, on another disk.
    """
    name = Path(name).name
    ext = Path(name).suffix.lower()
    if ext not in EXTENSIONS:
        raise HTTPException(415, f"نوع الملف لازم يكون واحد من: {' '.join(sorted(EXTENSIONS))}")
    length = request.headers.get("content-length", "0")  # not sent when the size is not known yet
    if not (length.isascii() and length.isdigit()):
        raise HTTPException(400, "حجم الملف المكتوب في الطلب مش رقم صحيح")
    ROOT.mkdir(parents=True, exist_ok=True)
    room = shutil.disk_usage(ROOT).free - SPARE
    full = HTTPException(507, "مفيش مساحة كفاية على الهارد للفيديو ده")
    if int(length) > room:
        raise full
    match_id = f"m{uuid.uuid4().hex[:8]}"
    folder = ROOT / match_id
    folder.mkdir()
    video = folder / f"{match_id}{ext}"
    try:
        with video.open("wb") as f:
            piece = bytearray()
            async for chunk in request.stream():
                piece += chunk
                room -= len(chunk)
                if room < 0:
                    raise full
                if len(piece) >= PIECE:
                    await run_in_threadpool(f.write, piece)
                    piece = bytearray()
            f.write(piece)
        info = await run_in_threadpool(look_at, video)
        write(match_id, {"title": Path(name).stem[:80], "video": video.name, "points": {}} | info)
    except BaseException as exc:  # also when the browser goes away half way
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(exc, ValueError):
            raise HTTPException(422, str(exc)) from None
        raise
    return public(match_id)


@router.get("/api/uploads/{match_id}")
def get_upload(match_id: str) -> dict:
    return public(match_id)


@router.get("/api/uploads/{match_id}/frame.jpg")
def frame(match_id: str, t: float = 0) -> Response:
    info = read(match_id)
    with av.open(str(ROOT / match_id / info["video"])) as v:
        s = v.streams.video[0]
        v.seek(int(min(max(t, 0), info["length"] - 1) / s.time_base) + (s.start_time or 0), stream=s)
        picture = next(v.decode(s)).to_ndarray(format="bgr24")
    return Response(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(),
                    media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@router.put("/api/uploads/{match_id}/points")
def set_points(match_id: str, body: Points) -> dict:
    """Save the points marked so far and say how they fit."""
    with changing:
        info = editable(match_id)
        for key, (x, y) in body.points.items():
            if key not in LANDMARKS or not (0 <= x <= info["width"] and 0 <= y <= info["height"]):
                raise HTTPException(422, "نقطة مش صحيحة")
        info["points"] = body.points
        write(match_id, info)
    return check(info, body.points)


@router.post("/api/uploads/{match_id}/start", status_code=202)
def start(match_id: str) -> dict:
    with changing:
        info = editable(match_id)
        if not check(info, info["points"])["ready"]:
            raise HTTPException(409, "نقط الملعب لسه مش مظبوطة")
        keypoints = {f"({x},{y})": info["points"][k]
                     for k, (_, (x, y)) in LANDMARKS.items() if k in info["points"]}
        (ROOT / match_id / "keypoints.json").write_text(json.dumps(keypoints), encoding="utf8")
        job = jobs[match_id] = Job()
    threading.Thread(target=run, args=(match_id, info, job), daemon=True).start()
    return public(match_id)


def run(match_id: str, info: dict, job: Job) -> None:
    source, out = ROOT / match_id, review.MATCHES / match_id

    def step(name: str):
        def progress(done: int, total: int) -> None:
            if job.cancel:
                raise Cancelled
            if job.step != name:
                job.step, job.began = name, time.time()
            job.done, job.total = done, total
        return progress

    try:
        with one_match:
            if job.cancel:
                raise Cancelled
            log.info("match %s started", match_id)
            step("detect")(0, 0)  # loading the model takes a while too
            if out.exists():  # clips of an earlier try that was stopped
                shutil.rmtree(out)
            out.mkdir(parents=True)
            match = Match.analyse(out, source / info["video"], source / "keypoints.json",
                                  info["title"], step("detect"), config.current())
            step("cut")(0, len(match.clips))
            match.cut_all(step("cut"))
            match.save()
    except Exception as exc:  # the page shows the message, the log also says where it happened
        shutil.rmtree(out, ignore_errors=True)
        if isinstance(exc, Cancelled):
            log.info("match %s stopped by the user", match_id)
            del jobs[match_id]
        else:
            log.exception("match %s failed while: %s", match_id, job.step)
            job.error = str(exc) or type(exc).__name__
    else:
        log.info("match %s done: %d clips", match_id, len(match.clips))
        del jobs[match_id]


@router.post("/api/uploads/{match_id}/cancel")
def cancel(match_id: str) -> dict:
    """Stop the analysis at the next image. The video and the points stay."""
    if running(match_id):
        jobs[match_id].cancel = True
    return public(match_id)


@router.delete("/api/uploads/{match_id}", status_code=204)
def delete(match_id: str) -> None:
    with changing:
        editable(match_id)
        try:
            (ROOT / match_id / "upload.json").unlink()  # first: without it the match is gone
            shutil.rmtree(ROOT / match_id)
        except OSError:
            raise HTTPException(409, "الفيديو مفتوح دلوقتي، جرّب تاني") from None
        jobs.pop(match_id, None)
