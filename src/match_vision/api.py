"""The server: it puts the pages of the three programs together.

    python -m uvicorn match_vision.api:app
Then open http://127.0.0.1:8000 (traffic) or http://127.0.0.1:8000/review (match clips,
with links to /new for another match and /offside for the offside line).
The variable MATCH_VISION_CONFIG may name a YAML file with settings, see config.py.
"""
import contextlib
from collections.abc import AsyncIterator

from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware

from match_vision import config, log
from match_vision.clips import review, uploads
from match_vision.counting import page as counting
from match_vision.guard import HOSTS, SameOrigin
from match_vision.offside import page as offside


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    log.setup()
    config.current()  # a mistake in the file stops the start, not the first job
    yield


app = FastAPI(title="match-vision", lifespan=lifespan)
app.add_middleware(SameOrigin)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)
for part in (counting, review, uploads, offside):
    app.include_router(part.router)
