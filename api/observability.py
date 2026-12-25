"""API observability — Prometheus `/metrics` endpoint + W3C `traceparent` middleware."""
from __future__ import annotations

import re
import secrets
import time

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

router = APIRouter(tags=["Observability"])

_TRACEPARENT_RE = re.compile(
    r"^00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$", re.IGNORECASE
)

HTTP_REQUESTS_TOTAL = Counter(
    "sentinel_http_requests_total",
    "Total FastAPI HTTP requests",
    ["method", "path", "status"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "sentinel_http_request_duration_seconds",
    "FastAPI HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)


def _extract_or_create_traceparent(incoming: str | None) -> tuple[str, str]:
    if incoming:
        match = _TRACEPARENT_RE.match(incoming.strip())
        if match and match.group(1).lower() != "0" * 32:
            tid = match.group(1).lower()
            return f"00-{tid}-{secrets.token_hex(8)}-01", tid
    tid = secrets.token_hex(16)
    return f"00-{tid}-{secrets.token_hex(8)}-01", tid


async def observability_middleware(request: Request, call_next):
    """Attach W3C traceparent/x-trace-id headers and record Prometheus HTTP metrics."""
    traceparent, trace_id = _extract_or_create_traceparent(request.headers.get("traceparent"))
    request.state.trace_id = trace_id
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start

    route = request.scope.get("route")
    path_label = getattr(route, "path", request.url.path)
    if path_label != "/metrics":
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            path=path_label,
            status=str(response.status_code),
        ).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(
            method=request.method,
            path=path_label,
        ).observe(duration)

    response.headers["traceparent"] = traceparent
    response.headers["x-trace-id"] = trace_id
    return response


@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    """Expose Prometheus scrape endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
