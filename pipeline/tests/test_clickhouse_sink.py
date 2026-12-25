"""Unit tests for the optional ClickHouse HTTP sink and archiver DLQ helper."""
import asyncio
import json
from unittest.mock import MagicMock, patch

from pipeline.consumers.archiver_consumer import DLQ_TOPIC, emit_to_dlq
from pipeline.sinks.clickhouse_sink import ClickHouseSink, format_json_each_row


def test_format_json_each_row_for_all_tables():
    m_bytes = format_json_each_row(
        "metrics_history",
        [{"service_id": "svc-1", "timestamp": 1_700_000_000.0, "cpu_percent": 42.5}],
    )
    m_obj = json.loads(m_bytes.decode("utf-8").strip())
    assert m_obj["service_id"] == "svc-1"
    assert m_obj["cpu_percent"] == 42.5

    l_bytes = format_json_each_row(
        "logs_history",
        [{"service_id": "svc-1", "timestamp": 1_700_000_001.0, "level": "WARN", "log_line": "hi"}],
    )
    assert json.loads(l_bytes.decode("utf-8").strip())["level"] == "WARN"

    t_bytes = format_json_each_row(
        "llm_telemetry",
        [{"service_id": "svc-1", "timestamp": 1_700_000_002.0, "ttft_ms": 210.0, "tokens_in": 90}],
    )
    assert json.loads(t_bytes.decode("utf-8").strip())["tokens_in"] == 90


def test_clickhouse_sink_noop_when_disabled_and_posts_when_enabled():
    disabled = ClickHouseSink("")
    assert not disabled.enabled
    asyncio.run(disabled.write_batches([{"service_id": "s"}], [], []))

    enabled = ClickHouseSink("http://clickhouse:8123", database="sentinelai")
    assert enabled.enabled

    fake_resp = MagicMock()
    fake_resp.status = 200
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False

    with patch("pipeline.sinks.clickhouse_sink.urllib.request.urlopen", return_value=fake_resp) as m:
        asyncio.run(
            enabled.write_batches(
                [{"service_id": "svc-1", "timestamp": 1_700_000_000.0, "cpu_percent": 10.0}],
                [{"service_id": "svc-1", "timestamp": 1_700_000_001.0, "log_line": "ok"}],
                [],
            )
        )
        assert m.call_count == 2


def test_emit_to_dlq_produces_envelope():
    producer = MagicMock()
    emit_to_dlq(
        producer,
        source_topic="raw-metrics",
        raw_value=b"{not-valid-json",
        error="Expecting property name",
    )
    producer.produce.assert_called_once()
    kwargs = producer.produce.call_args.kwargs
    assert kwargs["topic"] == DLQ_TOPIC
    payload = json.loads(kwargs["value"])
    assert payload["source_topic"] == "raw-metrics"
    assert "{not-valid-json" in payload["raw_payload"]
