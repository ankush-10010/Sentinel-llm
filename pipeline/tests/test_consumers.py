"""Unit tests for Month 1 consumer fixes (routing, CRC32 A/B split, sequence buffer, ONNX scoring)."""
from collections import deque

import numpy as np

from pipeline.consumers.archiver_consumer import route_record
from pipeline.consumers.ml_inference_consumer import (
    ab_route,
    compute_anomaly_score,
    prepare_model_input,
)


class TestArchiverRouting:
    def test_routes_metrics_and_logs_to_separate_batches(self):
        metrics, logs = [], []
        route_record("raw-metrics", {"service_id": "svc-1", "cpu_percent": 12.0}, metrics, logs)
        route_record("raw-logs", {"service_id": "svc-1", "log_line": "GET /health 200"}, metrics, logs)

        assert len(metrics) == 1
        assert len(logs) == 1
        assert metrics[0]["cpu_percent"] == 12.0
        assert logs[0]["log_line"] == "GET /health 200"

    def test_routes_log_shape_even_without_topic_match(self):
        metrics, logs = [], []
        route_record("unknown", {"service_id": "svc-1", "log_line": "ERR"}, metrics, logs)
        assert len(metrics) == 0
        assert len(logs) == 1


class TestMLInferenceHelpers:
    def test_ab_route_is_deterministic(self):
        first = ab_route("mock-service-abc123", split_percent=50)
        second = ab_route("mock-service-abc123", split_percent=50)
        assert first == second
        assert ab_route("any", split_percent=100) == "model_a"
        assert ab_route("any", split_percent=0) == "model_b"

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

    def test_compute_anomaly_score_integer_label_fallback(self):
        feat = np.zeros((1, 11), dtype=np.float32)
        assert compute_anomaly_score(feat, [np.array([1], dtype=np.int64)]) == 0.1
        assert compute_anomaly_score(feat, [np.array([-1], dtype=np.int64)]) == 0.9
