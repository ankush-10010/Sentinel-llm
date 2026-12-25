"""Unit tests for W3C traceparent propagation and Prometheus helper fallbacks."""
from pipeline.observability import (
    EVENTS_PROCESSED,
    GUARDRAIL_FLAGS,
    HEALING_ACTIONS_TOTAL,
    INCIDENT_TTD_SECONDS,
    INCIDENTS_TOTAL,
    ONNX_INFERENCE_SECONDS,
    build_traceparent,
    extract_trace_id_from_kafka_headers,
    kafka_headers_for_trace,
    normalize_trace_id,
    parse_traceparent,
)


def test_traceparent_round_trip_and_validation():
    raw_id = "tr-9288a45e52c2"
    norm = normalize_trace_id(raw_id)
    assert len(norm) == 32

    header = build_traceparent(raw_id)
    assert parse_traceparent(header) == norm
    assert parse_traceparent(header.encode("utf-8")) == norm
    assert parse_traceparent("invalid-header") is None
    assert parse_traceparent("00-00000000000000000000000000000000-1111111111111111-01") is None


def test_kafka_headers_round_trip_and_metrics_noop_or_live():
    headers = kafka_headers_for_trace("tr-abc123")
    assert len(headers) == 2
    extracted = extract_trace_id_from_kafka_headers(headers)
    assert extracted == normalize_trace_id("tr-abc123")
    assert extract_trace_id_from_kafka_headers([("x-trace-id", b"tr-only")]) == "tr-only"
    assert extract_trace_id_from_kafka_headers(None) is None
    assert kafka_headers_for_trace(None) == []

    EVENTS_PROCESSED.labels(consumer="test", topic="raw-logs").inc()
    ONNX_INFERENCE_SECONDS.labels(model_version="lstm_v1").observe(0.002)
    GUARDRAIL_FLAGS.labels(label="pii_leak", stage="prefilter").inc()
    INCIDENTS_TOTAL.labels(severity="P1", incident_kind="agent_loop_resource_exhaustion").inc()
    INCIDENT_TTD_SECONDS.observe(0.4)
    HEALING_ACTIONS_TOTAL.labels(action="break_agent_loop", mode="shadow", status="proposed").inc()
