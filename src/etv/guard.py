"""Keep other web sites away from this server.

It has no login and trusts whoever can reach it, which is only this computer. But every web page
the user opens runs on this computer too, and may send requests here.
"""
import logging
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

log = logging.getLogger(__name__)

# A site can point its own name at 127.0.0.1; the browser then takes this server for that site.
# TrustedHostMiddleware refuses any name that is not in this list.
HOSTS = ["127.0.0.1", "localhost"]


class SameOrigin:
    """Refuse a request that changes something when the page that sent it is not ours.

    Browsers name the page in the Origin header and a page cannot change that. Programs like curl
    send no Origin and pass. It runs before the body is read, so a large upload is not taken first.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            headers = Headers(scope=scope)
            origin = headers.get("origin")
            if origin is not None and urlsplit(origin).netloc != headers.get("host"):
                log.warning("refused %s %r: it came from %r", scope["method"], scope["path"], origin)
                refused = JSONResponse({"detail": "This request came from another site"}, 403)
                return await refused(scope, receive, send)
        await self.app(scope, receive, send)
