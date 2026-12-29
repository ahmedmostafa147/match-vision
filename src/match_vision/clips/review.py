"""Review page: watch the clips, keep or drop them, move their start and end, download."""
import contextlib
import csv
import io
import logging
import os
import tempfile
import threading
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from match_vision.clips.matches import Clip, Match

MATCHES = Path("runs/clips")
MIN_S, MAX_S = 2, 180  # length of a clip

log = logging.getLogger(__name__)
router = APIRouter()
state = threading.Lock()  # held while clips.json is read, changed and written back
cutter = threading.Lock()  # one clip at a time: decoding already uses every core
cutting: dict[tuple[str, int], str | None] = {}  # clips being cut; a text is an error


class Change(BaseModel):
    status: Literal["new", "keep", "drop"] | None = None
    start: float | None = None
    end: float | None = None


def names() -> list[str]:
    return sorted(p.parent.name for p in MATCHES.glob("*/clips.json"))


def load(name: str) -> Match:
    if name not in names():  # also keeps "../" out of the path
        raise HTTPException(404, "الماتش مش موجود")
    return Match.load(MATCHES / name)


def find(match: Match, clip_id: int) -> Clip:
    try:
        return match.clip(clip_id)
    except StopIteration:
        raise HTTPException(404, "المقطع مش موجود") from None


def public(name: str, clip: Clip) -> dict:
    key = (name, clip.id)
    return asdict(clip) | {"cutting": key in cutting and cutting[key] is None,
                           "error": cutting.get(key)}


def recut(name: str, clip_id: int, start: float, end: float) -> None:
    key = (name, clip_id)
    try:
        with cutter:
            match = load(name)
            file = match.cut(match.clip(clip_id), start, end)
        with state:
            match = load(name)  # again: other clips may have changed while this one was cut
            clip = match.clip(clip_id)
            old, clip.file, clip.start, clip.end = clip.file, file, start, end
            match.save()
            del cutting[key]
        with contextlib.suppress(OSError):  # still being played; a leftover file is harmless
            (match.folder / old).unlink(missing_ok=True)
    except Exception as exc:  # the page shows the message, the log also says where it happened
        log.exception("cutting clip %d of %s again failed", clip_id, name)
        cutting[key] = str(exc) or type(exc).__name__


@router.get("/review", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("review.html"))


@router.get("/api/matches")
def list_matches() -> list[dict]:
    return [{"name": n, "title": load(n).title or n} for n in names()]


@router.get("/api/matches/{name}")
def get_match(name: str) -> dict:
    with state:
        match = load(name)
        return {"name": name, "title": match.title or name, "length": match.length, "min_s": MIN_S, "max_s": MAX_S,
                "clips": [public(name, c) for c in match.clips]}


@router.patch("/api/matches/{name}/clips/{clip_id}")
def change_clip(name: str, clip_id: int, change: Change) -> dict:
    with state:
        match = load(name)
        clip = find(match, clip_id)
        start = round(clip.start if change.start is None else change.start, 1)
        end = round(clip.end if change.end is None else change.end, 1)
        moved = (start, end) != (clip.start, clip.end)
        if moved:
            if public(name, clip)["cutting"]:
                raise HTTPException(409, "المقطع بيتقص دلوقتي")
            if not (0 <= start and end <= match.length and MIN_S <= end - start <= MAX_S):
                raise HTTPException(422, "وقت المقطع بره الماتش، أو طوله مش مناسب")
        if change.status:
            clip.status = change.status
            match.save()
        if moved:
            cutting[name, clip_id] = None
            threading.Thread(target=recut, args=(name, clip_id, start, end), daemon=True).start()
        return public(name, clip)


@router.get("/api/matches/{name}/clips/{clip_id}/video")
def video(name: str, clip_id: int) -> FileResponse:
    with state:
        match = load(name)
        path = match.folder / find(match, clip_id).file
    if not path.is_file():
        raise HTTPException(404, "ملف المقطع مش موجود")
    return FileResponse(path, media_type="video/mp4")


@router.get("/api/matches/{name}/export")
def export(name: str) -> FileResponse:
    """The kept clips and a list of their times, as one ZIP."""
    with state:
        match = load(name)
        kept = [c for c in match.clips if c.status == "keep"]
        if not kept:
            raise HTTPException(409, "مفيش مقاطع مقبولة لسه")
        if any(public(name, c)["cutting"] for c in kept):
            raise HTTPException(409, "استنى لحد ما القص يخلص")
        fd, path = tempfile.mkstemp(suffix=".zip")
        try:
            table = io.StringIO()
            csv.writer(table).writerows([("file", "start_s", "end_s", "goal"),
                                         *((c.file, c.start, c.end, c.side) for c in kept)])
            with os.fdopen(fd, "wb") as f, zipfile.ZipFile(f, "w") as z:  # MP4 does not shrink
                for c in kept:
                    z.write(match.folder / c.file, c.file)
                z.writestr("clips.csv", table.getvalue())
        except BaseException:
            os.unlink(path)
            raise
    return FileResponse(path, media_type="application/zip", filename=f"{match.title or name}_clips.zip",
                        background=BackgroundTask(os.unlink, path))
