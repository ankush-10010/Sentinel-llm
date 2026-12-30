"""Unit tests for Month 1 & Month 2 consumer helpers (routing, DB flush, ONNX scoring)."""
import asyncio
from collections import deque
from unittest.mock import AsyncMock, MagicMock

import numpy as np

from pipeline.consumers.archiver_consumer import (
    ensure_tables,
    flush_to_postgres,
    route_record,
)
from pipeline.consumers.ml_inference_consumer import (
    _get_seq_buffer,
    ab_route,
    compute_anomaly_score,
    prepare_model_input,
    resolve_model_version,
    run_inference,
)
from pipeline.consumers.threshold_alerter import save_alert, should_emit_alert


def _make_mock_pool():
    conn = AsyncMock()
    acquire_ctx = MagicMock()
    acquire_ctx.__aenter__ = AsyncMock(return_value=conn)
    acquire_ctx.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire.return_value = acquire_ctx
    return pool, conn


class TestArchiverRouting:
    def test_routes_metrics_logs_and_llm_telemetry_to_separate_batches(self):
        metrics, logs, llm_rows = [], [], []
        route_record(
            "raw-metrics",
            {"service_id": "svc-1", "cpu_percent": 12.0},
            metrics,
            logs,
            llm_rows,
        )
        route_record(
            "raw-logs",
            {"service_id": "svc-1", "log_line": "GET /health 200"},
            metrics,
            logs,
            llm_rows,
        )
        route_record(
            "llm-telemetry",
            {"service_id": "svc-1", "ttft_ms": 140.0, "tokens_in": 200},
            metrics,
            logs,
            llm_rows,
        )

        assert len(metrics) == 1
        assert len(logs) == 1
        assert len(llm_rows) == 1
        assert metrics[0]["cpu_percent"] == 12.0
        assert logs[0]["log_line"] == "GET /health 200"
        assert llm_rows[0]["ttft_ms"] == 140.0

    def test_routes_log_shape_even_without_topic_match(self):
        metrics, logs, llm_rows = [], [], []
        route_record("unknown", {"service_id": "svc-1", "log_line": "ERR"}, metrics, logs, llm_rows)
        assert len(metrics) == 0
        assert len(logs) == 1
        assert len(llm_rows) == 0

    def test_ensure_tables_and_flush_to_postgres(self):
        pool, conn = _make_mock_pool()

        async def _run():
            await ensure_tables(pool)
            await flush_to_postgres(pool, [], [], [])
            assert conn.executemany.await_count == 0

            metrics = [{"service_id": "svc-1", "timestamp": 1_700_000_000.0, "cpu_percent": 20.0}]
            logs = [
                {
                    "service_id": "svc-1",
                    "timestamp": 1_700_000_001.0,
                    "level": "ERROR",
                    "log_line": "DB timeout",
                    "true_label": "anomaly",
                    "trace_id": "tr-1",
                    "tenant_id": "tenant-acme",
                }
            ]
            llm_rows = [
                {
                    "service_id": "svc-1",
                    "tenant_id": "tenant-acme",
                    "trace_id": "tr-1",
                    "timestamp": 1_700_000_001.5,
                    "model_name": "gpt-4o-mini",
                    "endpoint": "/v1/agent/run",
                    "ttft_ms": 420.0,
                    "tpot_ms": 22.0,
                    "tokens_in": 1200,
                    "tokens_out": 300,
                    "context_fill_pct": 1.17,
                    "cost_usd": 0.00036,
                    "tool_calls": 4,
                    "loop_depth": 4,
                    "status": "ok",
                    "true_label": "normal",
                }
            ]
            await flush_to_postgres(pool, metrics, logs, llm_rows)
            assert conn.execute.await_count == 1
            assert conn.executemany.await_count == 4

        asyncio.run(_run())


class TestThresholdAlerter:
    def test_save_alert_inserts_into_anomaly_events_and_publishes(self):
        pool, conn = _make_mock_pool()
        conn.fetchval.return_value = 7
        redis = AsyncMock()
        producer = MagicMock()
        metric = {"service_id": "svc-1", "timestamp": 1_700_000_000.0, "cpu_percent": 95.0}

        payload = asyncio.run(
            save_alert(pool, metric, "cpu_percent > 85.0", 0.67, redis=redis, producer=producer)
        )
        conn.fetchval.assert_awaited_once()
        producer.produce.assert_called_once()
        redis.publish.assert_awaited_once()
        assert payload["id"] == 7
        assert payload["event_type"] == "metric"

    def test_should_emit_alert_enforces_per_service_metric_cooldown(self):
        store: dict[str, str] = {}
        redis = AsyncMock()

        async def _set(key, val, ex=None, nx=False):
            if nx and key in store:
                return False
            store[key] = val
            return True

        redis.set.side_effect = _set

        async def _run():
            first_cpu = await should_emit_alert(redis, "svc-1", "cpu", cooldown_sec=10)
            dup_cpu = await should_emit_alert(redis, "svc-1", "cpu", cooldown_sec=10)
            first_mem = await should_emit_alert(redis, "svc-1", "memory", cooldown_sec=10)
            other_svc = await should_emit_alert(redis, "svc-2", "cpu", cooldown_sec=10)
            no_redis = await should_emit_alert(None, "svc-1", "cpu", cooldown_sec=10)
            return first_cpu, dup_cpu, first_mem, other_svc, no_redis

        assert asyncio.run(_run()) == (True, False, True, True, True)


class TestMLInferenceHelpers:
    def test_ab_route_is_deterministic(self):
        first = ab_route("mock-service-abc123", split_percent=50)
        second = ab_route("mock-service-abc123", split_percent=50)
        assert first == second
        assert ab_route("any", split_percent=100) == "model_a"
        assert ab_route("any", split_percent=0) == "model_b"

    def test_resolve_model_version_avoids_mislabeling_v1_as_ewma(self):
        assert (
            resolve_model_version(
                "model_a",
                model_a_version="isolation_forest_v1",
                model_b_version="ewma_mad_v1",
                feature_version="v1",
            )
            == "isolation_forest_v1"
        )
        assert (
            resolve_model_version(
                "model_b",
                model_a_version="isolation_forest_v1",
                model_b_version="ewma_mad_v1",
                feature_version="v1",
            )
            == "lstm_v1"
        )
        assert (
            resolve_model_version(
                "model_b",
                model_a_version="isolation_forest_v1",
                model_b_version="ewma_mad_v1",
                feature_version="v2",
            )
            == "ewma_mad_v1"
        )

    def test_prepare_model_input_2d_and_3d_warmup(self):
        buf: deque[np.ndarray] = deque(maxlen=10)
        vec = np.ones((1, 11), dtype=np.float32)

        out_2d = prepare_model_input(2, vec, deque(maxlen=10))
        assert out_2d is not None
        assert out_2d.shape == (1, 11)

        for i in range(9):
            assert prepare_model_input(3, vec * (i + 1), buf, seq_len=10) is None

        seq = prepare_model_input(3, vec * 10, buf, seq_len=10)
        assert seq is not None
        assert seq.shape == (1, 10, 11)
        assert float(seq[0, 0, 0]) == 1.0
        assert float(seq[0, 9, 0]) == 10.0

        shifted = prepare_model_input(3, vec * 11, buf, seq_len=10)
        assert shifted is not None
        assert float(shifted[0, 0, 0]) == 2.0
        assert float(shifted[0, 9, 0]) == 11.0

    def test_compute_anomaly_score_lstm_mse(self):
        seq = np.zeros((1, 10, 11), dtype=np.float32)
        assert compute_anomaly_score(seq, [seq.copy()], mse_scale=1.0) == 0.0

        noisy_recon = np.ones((1, 10, 11), dtype=np.float32) * 2.0
        score = compute_anomaly_score(seq, [noisy_recon], mse_scale=1.0)
        assert score > 0.9

    def test_compute_anomaly_score_isolation_forest(self):
        feat = np.zeros((1, 11), dtype=np.float32)
        normal_score = compute_anomaly_score(feat, [np.array([1]), np.array([[0.25]])])
        anomaly_score = compute_anomaly_score(feat, [np.array([-1]), np.array([[-0.25]])])
        assert normal_score < 0.2
        assert anomaly_score > 0.8

        # Calibrated offset/scale/bias maps decision == if_offset exactly to 0.65
        bias = float(np.log(0.65 / 0.35))
        boundary = compute_anomaly_score(
            feat,
            [np.array([-1]), np.array([[-0.12]])],
            if_offset=-0.12,
            if_scale=20.0,
            if_bias=bias,
        )
        assert abs(boundary - 0.65) < 1e-4
        mild_normal = compute_anomaly_score(
            feat,
            [np.array([-1]), np.array([[-0.05]])],
            if_offset=-0.12,
            if_scale=20.0,
            if_bias=bias,
        )
        assert mild_normal < 0.4

    def test_compute_anomaly_score_integer_and_float_fallback(self):
        feat = np.zeros((1, 11), dtype=np.float32)
        assert compute_anomaly_score(feat, [np.array([1], dtype=np.int64)]) == 0.1
        assert compute_anomaly_score(feat, [np.array([-1], dtype=np.int64)]) == 0.9
        assert abs(compute_anomaly_score(feat, [np.array([[0.77]], dtype=np.float32)]) - 0.77) < 1e-6

    def test_run_inference_and_sequence_buffer_eviction(self):
        input_meta = MagicMock()
        input_meta.name = "float_input"
        input_meta.shape = [None, 11]
        session = MagicMock()
        session.get_inputs.return_value = [input_meta]
        session.run.return_value = [np.array([-1]), np.array([[-0.25]])]

        buf = deque(maxlen=10)
        result = run_inference(session, np.zeros((1, 11), dtype=np.float32), buf)
        assert result is not None
        score, latency_ms = result
        assert score > 0.8
        assert latency_ms >= 0.0

        buffers: dict[str, deque[np.ndarray]] = {}
        for i in range(5005):
            _get_seq_buffer(buffers, f"svc-{i}")
        assert len(buffers) == 5000
