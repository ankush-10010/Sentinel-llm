"""
Pipeline observability helpers — Prometheus metrics + W3C `traceparent` propagation.

Uses `prometheus_client` when installed (production Docker / CI) with safe no-op
fallbacks so unit tests run cleanly in minimal environments.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
from typing import Any

logger = logging.getLogger(__name__)

_TRACEPARENT_RE = re.compile(
    r"^00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$", re.IGNORECASE
)


class _NoOpMetric:
    def labels(self, *args: Any, **kwargs: Any) -> _NoOpMetric:
        return self

    def inc(self, amount: float = 1.0) -> None:
        return None

    def observe(self, value: float) -> None:
        return None


try:
    from prometheus_client import Counter, Histogram, start_http_server

    EVENTS_PROCESSED: Any = Counter(
        "sentinel_kafka_events_processed_total",
        "Total Kafka events processed by pipeline consumer",
        ["consumer", "topic"],
    )
    ONNX_INFERENCE_SECONDS: Any = Histogram(
        "sentinel_onnx_inference_seconds",
        "ONNX model inference latency in seconds",
        ["model_version"],
        buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
    )
    GUARDRAIL_FLAGS: Any = Counter(
        "sentinel_guardrail_flags_total",
        "Total guardrail alerts emitted by label and cascade stage",
        ["label", "stage"],
    )
    INCIDENTS_TOTAL: Any = Counter(
        "sentinel_incidents_total",
        "Total incidents created or escalated",
        ["severity", "incident_kind"],
    )
    INCIDENT_TTD_SECONDS: Any = Histogram(
        "sentinel_incident_ttd_seconds",
        "Time-to-detect from first contributing event to incident emission",
        buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    )
    HEALING_ACTIONS_TOTAL: Any = Counter(
        "sentinel_healing_actions_total",
        "Total self-healing decisions by action, mode, and status",
        ["action", "mode", "status"],
    )
    _HAS_PROM = True
except ImportError:
    start_http_server = None  # type: ignore[assignment]
    EVENTS_PROCESSED = _NoOpMetric()
    ONNX_INFERENCE_SECONDS = _NoOpMetric()
    GUARDRAIL_FLAGS = _NoOpMetric()
    INCIDENTS_TOTAL = _NoOpMetric()
    INCIDENT_TTD_SECONDS = _NoOpMetric()
    HEALING_ACTIONS_TOTAL = _NoOpMetric()
    _HAS_PROM = False


def start_metrics_server(default_port: int | None = None) -> int | None:
    """Expose Prometheus `/metrics` endpoint on `METRICS_PORT` (or `default_port`)."""
    raw_port = os.getenv("METRICS_PORT")
    port = int(raw_port) if raw_port else default_port
    if not port or not _HAS_PROM or start_http_server is None:
        return None
    try:
        start_http_server(port)
        logger.info(f"Prometheus /metrics server listening on :{port}")
        return port
    except OSError as exc:
        logger.warning(f"Could not start Prometheus metrics server on :{port}: {exc}")
        return None


def normalize_trace_id(trace_id: str | None) -> str:
    """Convert any trace identifier into a valid 32-hex W3C trace ID."""
    if trace_id:
        cleaned = trace_id.strip().lower()
        if re.fullmatch(r"[0-9a-f]{32}", cleaned) and cleaned != "0" * 32:
            return cleaned
        return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:32]
    return secrets.token_hex(16)


def build_traceparent(trace_id: str | None = None) -> str:
    """Build a valid W3C `traceparent` header (`00-<32hex>-<16hex>-01`)."""
    tid = normalize_trace_id(trace_id)
    span_id = secrets.token_hex(8)
    return f"00-{tid}-{span_id}-01"


def parse_traceparent(header_value: str | bytes | None) -> str | None:
    """Extract the 32-hex trace ID from a W3C `traceparent` header if valid."""
    if header_value is None:
        return None
    text = header_value.decode("utf-8", errors="ignore") if isinstance(header_value, bytes) else header_value
    match = _TRACEPARENT_RE.match(text.strip())
    if not match:
        return None
    tid = match.group(1).lower()
    return None if tid == "0" * 32 else tid


def extract_trace_id_from_kafka_headers(headers: list[tuple[str, bytes]] | None) -> str | None:
    """Extract `trace_id` from Kafka `traceparent` or `x-trace-id` headers."""
    if not headers:
        return None
    fallback: str | None = None
    for key, raw_val in headers:
        key_l = key.lower()
        if key_l == "traceparent":
            parsed = parse_traceparent(raw_val)
            if parsed:
                return parsed
        elif key_l == "x-trace-id" and raw_val:
            fallback = raw_val.decode("utf-8", errors="ignore").strip() or fallback
    return fallback


def kafka_headers_for_trace(trace_id: str | None) -> list[tuple[str, bytes]]:
    """Build Kafka producer headers carrying W3C `traceparent` and readable `x-trace-id`."""
    if not trace_id:
        return []
    traceparent = build_traceparent(trace_id)
    return [
        ("traceparent", traceparent.encode("utf-8")),
        ("x-trace-id", str(trace_id).encode("utf-8")),
    ]
