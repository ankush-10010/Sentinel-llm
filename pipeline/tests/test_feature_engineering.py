"""Tests for feature engineering — pure unit tests, no I/O."""
import numpy as np
import pytest

from pipeline.feature_engineering import FeatureEngineer, FeatureVector


def make_metric(service_id: str = "svc-01", cpu: float = 20.0, mem: float = 40.0) -> dict:
    return {
        "service_id": service_id,
        "timestamp": 1_700_000_000.0,
        "cpu_percent": cpu,
        "memory_percent": mem,
        "memory_mb": mem * 10,
    }


class TestFeatureEngineer:

    def test_returns_feature_vector(self):
        eng = FeatureEngineer()
        fv = eng.update(make_metric())
        assert isinstance(fv, FeatureVector)
        assert fv.service_id == "svc-01"

    def test_rolling_mean_converges(self):
        eng = FeatureEngineer()
        for _ in range(10):
            fv = eng.update(make_metric(cpu=50.0))
        assert abs(fv.cpu_mean_1m - 50.0) < 1.0

    def test_z_score_zero_on_constant_signal(self):
        eng = FeatureEngineer()
        for _ in range(5):
            fv = eng.update(make_metric(cpu=30.0))
        # Constant signal → std=0 → z-score=0
        assert fv.cpu_z_score == 0.0

    def test_memory_trend_slope_positive_on_growth(self):
        eng = FeatureEngineer()
        for i in range(10):
            fv = eng.update(make_metric(mem=40.0 + i * 2))
        # Memory growing → slope should be positive
        assert fv.memory_trend_slope > 0

    def test_to_numpy_shape(self):
        eng = FeatureEngineer()
        fv = eng.update(make_metric())
        arr = fv.to_numpy()
        assert arr.shape == (1, len(FeatureVector.feature_names()))
        assert arr.dtype == np.float32

    def test_independent_per_service(self):
        eng = FeatureEngineer()
        for _ in range(5):
            eng.update(make_metric("svc-A", cpu=80.0))
        for _ in range(5):
            eng.update(make_metric("svc-B", cpu=10.0))
        fv_a = eng.update(make_metric("svc-A", cpu=80.0))
        fv_b = eng.update(make_metric("svc-B", cpu=10.0))
        # Each service has independent rolling statistics
        assert fv_a.cpu_mean_1m > fv_b.cpu_mean_1m
