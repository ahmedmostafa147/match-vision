"""HTTP API and dashboard.

    python -m uvicorn etv.api:app --app-dir src
Then open http://127.0.0.1:8000 (traffic) or http://127.0.0.1:8000/review (match clips,
with links to /new for another match and /offside for the offside line).
The variable ETV_CONFIG may name a YAML file with settings, see config.py.
"""
import contextlib
import csv
import io
import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from etv import config, offside_api, pipeline, review, uploads
from etv import log as logs
from etv.guard import HOSTS, SameOrigin
from etv.players import gpu

UPLOADS = Path("data/uploads")
EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_BYTES = 500 * 1024 * 1024
MAX_JOBS = 20  # finished jobs kept in memory

log = logging.getLogger(__name__)


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    logs.setup()
    config.current()  # a mistake in the file stops the start, not the first job
    yield


app = FastAPI(title="match-vision", lifespan=lifespan)
LINE = config.USUAL.counting.line
app.add_middleware(SameOrigin)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)
app.include_router(review.router)
app.include_router(uploads.router)
app.include_router(offside_api.router)


@dataclass
class Job:
    id: str
    name: str
    status: str = "queued"  # queued, running, done, failed, cancelled
    error: str | None = None
    frame: int = 0
    total: int = 0
    fps: float = 0.0
    events: list[pipeline.Event] = field(default_factory=list)
    jpeg: bytes | None = None
    cancel: bool = False

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "status": self.status,
                "error": self.error, "frame": self.frame, "total": self.total,
                "fps": self.fps, "events": [asdict(e) for e in list(self.events)]}


jobs: OrderedDict[str, Job] = OrderedDict()


def run(job: Job, path: Path, line: tuple[float, float, float, float]) -> None:
    try:
        with gpu:
            if job.cancel:
                job.status = "cancelled"
                return
            job.status = "running"
            log.info("counting %s started", job.id)
            t0 = time.perf_counter()
            frames = pipeline.process(str(path), config.current().counting.model_copy(update={"line": line}))
            try:
                for fr in frames:
                    job.events.extend(fr.events)
                    job.frame, job.total = fr.index + 1, fr.total
                    job.fps = round(job.frame / (time.perf_counter() - t0), 1)
                    ok, buf = cv2.imencode(".jpg", fr.image, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok:
                        job.jpeg = buf.tobytes()
                    if job.cancel:
                        break
            finally:
                frames.close()
            if not job.frame:
                raise ValueError("Video has no readable frames")
            job.status = "cancelled" if job.cancel else "done"
            log.info("counting %s %s: %d frames, %d vehicles, %.1f FPS",
                     job.id, job.status, job.frame, len(job.events), job.fps)
    except Exception as exc:  # the dashboard shows the message, the log also says where it happened
        log.exception("counting %s failed", job.id)
        job.error, job.status = str(exc), "failed"
    finally:
        path.unlink(missing_ok=True)


def find(job_id: str) -> Job:
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id]


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(Path(__file__).with_name("dashboard.html"))


@app.post("/api/jobs", status_code=201)
def create_job(file: UploadFile = File(), x1: float = Form(LINE[0], ge=0, le=1),
               y1: float = Form(LINE[1], ge=0, le=1), x2: float = Form(LINE[2], ge=0, le=1),
               y2: float = Form(LINE[3], ge=0, le=1)) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in EXTENSIONS:
        raise HTTPException(415, f"Use one of: {', '.join(sorted(EXTENSIONS))}")
    if (x1, y1) == (x2, y2):
        raise HTTPException(422, "The line needs two different points")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    job = Job(uuid.uuid4().hex, Path(file.filename).name)
    path = UPLOADS / f"{job.id}{ext}"  # never use the client's file name on disk
    size = 0
    try:
        with path.open("wb") as f:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Video is larger than 500 MB")
                f.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    for old in [j for j in jobs.values() if not j.active][:max(0, len(jobs) - MAX_JOBS + 1)]:
        jobs.pop(old.id, None)
    jobs[job.id] = job
    threading.Thread(target=run, args=(job, path, (x1, y1, x2, y2)), daemon=True).start()
    return job.public()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return find(job_id).public()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = find(job_id)
    job.cancel = True
    return job.public()


@app.get("/api/jobs/{job_id}/stream")
def stream(job_id: str) -> StreamingResponse:
    """Live annotated video as MJPEG; an <img> tag can play it."""
    job = find(job_id)

    def parts() -> Iterator[bytes]:
        last = None
        while True:
            active, jpeg = job.active, job.jpeg
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            if not active:
                return
            time.sleep(0.03)

    return StreamingResponse(parts(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/jobs/{job_id}/frame.jpg")
def last_frame(job_id: str) -> Response:
    job = find(job_id)
    if job.jpeg is None:
        raise HTTPException(404, "No frame yet")
    return Response(job.jpeg, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/events.csv")
def events_csv(job_id: str) -> Response:
    job = find(job_id)
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["time_s", "track_id", "class", "direction"])
    writer.writerows([e.time_s, e.track_id, e.cls, e.direction] for e in list(job.events))
    return Response(text.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="events.csv"'})
