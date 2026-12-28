"""Unit tests for the Month 7 Time-Window Metric + Log Incident Correlator."""
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

from pipeline.consumers.incident_correlator import (
    CorrelationBuffer,
    ensure_tables,
    handle_event,
    parse_event_timestamp,
)


def _make_mock_pool(returned_id: int = 101):
    conn = AsyncMock()
    conn.fetchval.return_value = returned_id
    acquire_ctx = MagicMock()
    acquire_ctx.__aenter__ = AsyncMock(return_value=conn)
    acquire_ctx.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire.return_value = acquire_ctx
    return pool, conn


def test_parse_event_timestamp_supports_iso_and_epoch():
    assert parse_event_timestamp(1_700_000_000.5) == 1_700_000_000.5
    parsed = parse_event_timestamp("2026-12-25T16:00:00Z")
    assert parsed > 1_700_000_000.0


def test_isolated_signal_does_not_create_incident():
    buf = CorrelationBuffer(window_seconds=30.0, burst_min_events=3)
    res = buf.ingest(
        "anomaly-events",
        {
            "service_id": "svc-a",
            "timestamp": 1_700_000_000.0,
            "event_type": "metric",
            "anomaly_score": 0.72,
            "model_version": "isolation_forest_v1",
        },
    )
    assert res is None


def test_trace_id_cross_stream_correlation_emits_p1_incident():
    buf = CorrelationBuffer(window_seconds=30.0, dedup_ttl_seconds=60.0)
    pool, conn = _make_mock_pool(returned_id=99)
    redis = AsyncMock()
    producer = MagicMock()

    metric_evt = {
        "service_id": "svc-agent",
        "tenant_id": "tenant-acme",
        "trace_id": "tr-xyz",
        "timestamp": "2026-12-25T16:00:00+00:00",
        "event_type": "metric",
        "anomaly_score": 0.88,
        "model_version": "isolation_forest_v1",
    }
    guardrail_evt = {
        "service_id": "svc-agent",
        "tenant_id": "tenant-acme",
        "trace_id": "tr-xyz",
        "timestamp": "2026-12-25T16:00:08+00:00",
        "event_type": "guardrail",
        "label": "agent_loop_error",
        "confidence": 0.96,
        "model_version": "distilbert_guardrail_int8",
        "details": {"excerpt": "Runaway agent recursion depth=18"},
    }

    async def _run():
        await ensure_tables(pool)
        conn.execute.assert_awaited_once()
        first = await handle_event(
            "anomaly-events", metric_evt, correlator=buf, pool=pool, redis=redis, producer=producer
        )
        assert first is None
        return await handle_event(
            "guardrail-events", guardrail_evt, correlator=buf, pool=pool, redis=redis, producer=producer
        )

    incident = asyncio.run(_run())
    assert incident is not None
    assert incident["id"] == 99
    assert incident["action"] == "create"
    assert incident["severity"] == "P1"
    assert incident["incident_kind"] == "agent_loop_resource_exhaustion"
    assert "tr-xyz" in incident["summary"]
    producer.produce.assert_called_once()
    redis.publish.assert_awaited_once()


def test_events_outside_window_do_not_correlate():
    buf = CorrelationBuffer(window_seconds=30.0, burst_min_events=3)
    assert (
        buf.ingest(
            "anomaly-events",
            {"service_id": "svc-b", "timestamp": 100.0, "anomaly_score": 0.9, "model_version": "lstm_v1"},
        )
        is None
    )
    assert (
        buf.ingest(
            "guardrail-events",
            {
                "service_id": "svc-b",
                "timestamp": 145.0,
                "event_type": "guardrail",
                "label": "provider_timeout",
                "confidence": 0.95,
            },
        )
        is None
    )


def test_metric_burst_creates_then_deduplicates_in_place():
    buf = CorrelationBuffer(window_seconds=30.0, dedup_ttl_seconds=60.0, burst_min_events=3)
    pool, conn = _make_mock_pool(returned_id=77)
    redis = AsyncMock()
    producer = MagicMock()

    async def _run():
        outs = []
        for idx, (model, score) in enumerate(
            [
                ("isolation_forest_v1", 0.91),
                ("threshold_v1", 0.94),
                ("threshold_v1", 1.0),
                ("threshold_v1", 0.98),
            ]
        ):
            outs.append(
                await handle_event(
                    "anomaly-events",
                    {
                        "service_id": "svc-burst",
                        "timestamp": 1_700_000_000.0 + idx,
                        "event_type": "metric",
                        "anomaly_score": score,
                        "model_version": model,
                    },
                    correlator=buf,
                    pool=pool,
                    redis=redis,
                    producer=producer,
                )
            )
        return outs

    outs = asyncio.run(_run())
    assert outs[0] is None
    assert outs[1] is None
    assert outs[2] is not None and outs[2]["action"] == "create"
    assert outs[2]["incident_kind"] == "metric_anomaly_burst"
    assert outs[2]["severity"] == "P1"
    assert outs[3] is not None and outs[3]["action"] == "update"
    assert outs[3]["id"] == 77
    assert outs[3]["event_count"] == 4
    assert conn.fetchval.await_count == 2


def test_correlation_buffer_evicts_lru_and_expired_services():
    buf = CorrelationBuffer(max_services=2, ttl_seconds=0.2)
    now = time.time()
    buf.ingest("anomaly-events", {"service_id": "s1", "timestamp": now, "anomaly_score": 0.7})
    buf.ingest("anomaly-events", {"service_id": "s2", "timestamp": now + 0.01, "anomaly_score": 0.7})
    buf.ingest("anomaly-events", {"service_id": "s3", "timestamp": now + 0.02, "anomaly_score": 0.7})
    assert buf.active_service_count() == 2

    buf.ingest("anomaly-events", {"service_id": "s4", "timestamp": now + 1.0, "anomaly_score": 0.7})
    assert buf.active_service_count() == 1


def test_late_out_of_order_event_does_not_evict_newer_alerts():
    buf = CorrelationBuffer(window_seconds=30.0, dedup_ttl_seconds=60.0, burst_min_events=3)
    assert (
        buf.ingest(
            "anomaly-events",
            {"service_id": "svc-ooo", "timestamp": 1000.0, "anomaly_score": 0.9, "model_version": "if_v1"},
        )
        is None
    )
    # Very late event (>30s behind newest) must be ignored and keep t=1000.0 intact
    assert (
        buf.ingest(
            "anomaly-events",
            {"service_id": "svc-ooo", "timestamp": 900.0, "anomaly_score": 0.9, "model_version": "if_v1"},
        )
        is None
    )
    correlated = buf.ingest(
        "guardrail-events",
        {
            "service_id": "svc-ooo",
            "timestamp": 1005.0,
            "event_type": "guardrail",
            "label": "agent_loop_error",
            "confidence": 0.95,
        },
    )
    assert correlated is not None
    action, candidate = correlated
    assert action == "create"
    assert candidate["incident_kind"] == "agent_loop_resource_exhaustion"

    # Moderately late event (within 30s) still correlates with the newer event
    assert (
        buf.ingest(
            "anomaly-events",
            {"service_id": "svc-mid", "timestamp": 1000.0, "anomaly_score": 0.85, "model_version": "if_v1"},
        )
        is None
    )
    mid_correlated = buf.ingest(
        "guardrail-events",
        {
            "service_id": "svc-mid",
            "timestamp": 985.0,
            "event_type": "guardrail",
            "label": "provider_timeout",
            "confidence": 0.92,
        },
    )
    assert mid_correlated is not None
    assert mid_correlated[0] == "create"
    assert mid_correlated[1]["incident_kind"] == "provider_timeout_latency"


def test_untraced_background_toxicity_does_not_contaminate_traced_incident():
    buf = CorrelationBuffer(window_seconds=30.0, dedup_ttl_seconds=60.0)
    buf.ingest(
        "guardrail-events",
        {
            "service_id": "svc-mix",
            "timestamp": 1000.0,
            "event_type": "guardrail",
            "label": "toxicity",
            "confidence": 0.99,
            "model_version": "distilbert_guardrail_int8",
        },
    )
    buf.ingest(
        "guardrail-events",
        {
            "service_id": "svc-mix",
            "trace_id": "tr-inj-42",
            "timestamp": 1002.0,
            "event_type": "guardrail",
            "label": "prompt_injection",
            "confidence": 0.92,
            "model_version": "distilbert_guardrail_int8",
        },
    )
    correlated = buf.ingest(
        "anomaly-events",
        {
            "service_id": "svc-mix",
            "trace_id": "tr-inj-42",
            "timestamp": 1004.0,
            "event_type": "metric",
            "anomaly_score": 0.91,
            "model_version": "isolation_forest_v1",
        },
    )
    assert correlated is not None
    _, candidate = correlated
    assert candidate["incident_kind"] == "prompt_injection_attack"
    assert candidate["evidence"]["shared_trace_id"] is True
    assert candidate["evidence"]["unmatched_background_excluded"] >= 1
    assert candidate["event_count"] == 2
