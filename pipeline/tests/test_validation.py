"""Unit tests for shared Kafka payload decoding, shape validation, and DLQ routing."""
import json
from unittest.mock import MagicMock

from pipeline.validation import (
    DLQ_TOPIC,
    LLM_NUMERIC_FIELDS,
    METRICS_NUMERIC_FIELDS,
    decode_json_object,
    emit_to_dlq,
    validate_record,
)


def test_decode_json_object_rejects_bad_encoding_syntax_and_non_dicts():
    assert decode_json_object(b"")[0] is None
    assert decode_json_object(None)[0] is None
    assert decode_json_object(b"\xff\xfe")[1] is not None
    assert decode_json_object(b"{bad json")[1] is not None
    for raw in (b"[]", b'"hello"', b"123", b"null", b"true"):
        obj, err = decode_json_object(raw)
        assert obj is None
        assert err is not None and "expected JSON object" in err

    obj, err = decode_json_object(b'{"service_id":"svc-1","timestamp":1700000000}')
    assert err is None
    assert obj == {"service_id": "svc-1", "timestamp": 1700000000}


def test_validate_record_catches_missing_and_bad_field_types():
    assert validate_record({"timestamp": 1.0}) == "missing or invalid service_id"
    assert validate_record({"service_id": "   ", "timestamp": 1.0}) == "missing or invalid service_id"
    assert validate_record({"service_id": "svc-1"}) == "missing or invalid timestamp"
    assert validate_record({"service_id": "svc-1", "timestamp": "bad"}) == (
        "missing or invalid timestamp"
    )
    assert validate_record({"service_id": "svc-1", "timestamp": True}) == (
        "missing or invalid timestamp"
    )
    assert validate_record({"service_id": "svc-1", "timestamp": float("nan")}) == (
        "missing or invalid timestamp"
    )
    assert validate_record(
        {"service_id": "svc-1", "timestamp": 1.0, "cpu_percent": "hot"},
        numeric_fields=METRICS_NUMERIC_FIELDS,
    ) == "invalid numeric field: cpu_percent"
    assert validate_record(
        {"service_id": "svc-1", "timestamp": 1.0, "ttft_ms": False},
        numeric_fields=LLM_NUMERIC_FIELDS,
    ) == "invalid numeric field: ttft_ms"

    assert (
        validate_record(
            {"service_id": "svc-1", "timestamp": 1700000000.0, "cpu_percent": 42.5},
            numeric_fields=METRICS_NUMERIC_FIELDS,
        )
        is None
    )
    assert (
        validate_record(
            {"service_id": "svc-1", "timestamp": "2026-12-30T00:00:00+00:00"},
            allow_iso_timestamp=True,
        )
        is None
    )
    assert validate_record({"service_id": "svc-1"}, require_timestamp=False) is None
    assert (
        validate_record(
            {"service_id": "svc-1", "timestamp": "not-iso"},
            require_timestamp=False,
            allow_iso_timestamp=True,
        )
        == "invalid timestamp"
    )


def test_emit_to_dlq_handles_none_and_bytes():
    producer = MagicMock()
    emit_to_dlq(producer, source_topic="raw-metrics", raw_value=None, error="empty payload")
    payload = json.loads(producer.produce.call_args.kwargs["value"])
    assert producer.produce.call_args.kwargs["topic"] == DLQ_TOPIC
    assert payload["raw_payload"] == ""
    assert payload["error"] == "empty payload"
