"""Shared Kafka payload decoding, shape validation, and DLQ routing helpers."""
from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from typing import Any

from confluent_kafka import KafkaException, Producer

logger = logging.getLogger(__name__)

DLQ_TOPIC = "dead-letter-queue"
METRICS_NUMERIC_FIELDS = (
    "cpu_percent",
    "memory_percent",
    "memory_mb",
    "host_cpu_percent",
    "host_memory_percent",
    "num_threads",
)
LLM_NUMERIC_FIELDS = (
    "ttft_ms",
    "tpot_ms",
    "tokens_in",
    "tokens_out",
    "context_fill_pct",
    "cost_usd",
    "tool_calls",
    "loop_depth",
)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def emit_to_dlq(
    producer: Producer | None,
    *,
    source_topic: str,
    raw_value: bytes | None,
    error: str,
) -> None:
    """Route malformed or invalid-shape Kafka records to `dead-letter-queue`."""
    if producer is None:
        return
    raw_text = (
        raw_value.decode("utf-8", errors="replace")[:2048]
        if isinstance(raw_value, (bytes, bytearray))
        else ""
    )
    envelope = {
        "source_topic": source_topic,
        "error": error,
        "raw_payload": raw_text,
        "timestamp": datetime.now(tz=UTC).isoformat(),
    }
    try:
        producer.produce(topic=DLQ_TOPIC, key=source_topic, value=json.dumps(envelope))
        producer.poll(0)
    except (KafkaException, BufferError) as exc:
        logger.warning(f"Failed emitting malformed record to DLQ: {exc}")


def decode_json_object(raw_value: bytes | None) -> tuple[dict[str, Any] | None, str | None]:
    """Decode Kafka message bytes into a JSON object (`dict`) or return an error string."""
    if not raw_value:
        return None, "empty payload"
    try:
        parsed = json.loads(raw_value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, str(exc)
    if not isinstance(parsed, dict):
        return None, f"expected JSON object, got {type(parsed).__name__}"
    return parsed, None


def validate_record(
    record: dict[str, Any],
    *,
    require_service_id: bool = True,
    require_timestamp: bool = True,
    allow_iso_timestamp: bool = False,
    numeric_fields: tuple[str, ...] = (),
) -> str | None:
    """Validate required keys and numeric field types on a decoded Kafka JSON object."""
    if require_service_id:
        svc = record.get("service_id")
        if not isinstance(svc, str) or not svc.strip():
            return "missing or invalid service_id"

    ts = record.get("timestamp")
    if require_timestamp:
        if allow_iso_timestamp and isinstance(ts, str):
            try:
                datetime.fromisoformat(ts)
            except ValueError:
                return "missing or invalid timestamp"
        elif not _is_finite_number(ts):
            return "missing or invalid timestamp"
    elif ts is not None:
        if allow_iso_timestamp and isinstance(ts, str):
            try:
                datetime.fromisoformat(ts)
            except ValueError:
                return "invalid timestamp"
        elif not _is_finite_number(ts):
            return "invalid timestamp"

    for field in numeric_fields:
        val = record.get(field)
        if val is not None and not _is_finite_number(val):
            return f"invalid numeric field: {field}"

    return None
