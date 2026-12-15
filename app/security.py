"""Production middleware: access tokens, rate limiting, security headers, request logs."""

import hmac
import logging
import time
import uuid
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import Settings

log = logging.getLogger("caselens")

# Paths anyone may open: the web app shell, health check and API docs.
PUBLIC_PATHS = {"/", "/health", "/sample.pdf", "/docs", "/openapi.json", "/redoc", "/favicon.ico"}
# Paths that call the language model or do heavy work, so they are rate limited.
LIMITED_PREFIXES = ("/ask", "/analyze", "/extract-tasks", "/upload-document", "/sample")


class RateLimiter:
    """Sliding one-minute window per client. In-memory: use one per process."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic() if now is None else now
        window = self.hits[key]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.per_minute:
            return False
        window.append(now)
        return True


def _token_ok(header: str | None, tokens: tuple[str, ...]) -> bool:
    if not header or not header.lower().startswith("bearer "):
        return False
    given = header[7:].strip().encode()
    return any(hmac.compare_digest(given, t.encode()) for t in tokens)


def install(app: FastAPI, settings: Settings) -> None:
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        path = request.url.path

        if request.method != "OPTIONS":
            public = path in PUBLIC_PATHS or path.startswith("/static/")
            if settings.access_tokens and not public:
                if not _token_ok(request.headers.get("authorization"), settings.access_tokens):
                    return JSONResponse(
                        {"detail": "Sign in required: missing or invalid access token."},
                        status_code=401,
                        headers={"WWW-Authenticate": "Bearer", "X-Request-ID": request_id},
                    )
            if path.startswith(LIMITED_PREFIXES):
                client = request.headers.get("authorization") or (
                    request.client.host if request.client else "anon"
                )
                if not limiter.allow(client):
                    return JSONResponse(
                        {"detail": "Too many requests. Please wait a minute and try again."},
                        status_code=429,
                        headers={"Retry-After": "60", "X-Request-ID": request_id},
                    )

        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        log.info(
            "%s %s %s %.0fms id=%s", request.method, path, response.status_code, elapsed, request_id
        )
        return response
