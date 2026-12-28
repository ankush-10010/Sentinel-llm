"""Tests for feature engineering — pure unit tests, no I/O."""
import numpy as np

from pipeline.feature_engineering import (
    FeatureEngineer,
    FeatureVector,
    ScaleInvariantFeatureEngineer,
    ScaleInvariantFeatureVector,
    ewma_mad_score,
)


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
        assert fv.cpu_z_score == 0.0

    def test_memory_trend_slope_positive_on_growth(self):
        eng = FeatureEngineer()
        for i in range(10):
            fv = eng.update(make_metric(mem=40.0 + i * 2))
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
        assert fv_a.cpu_mean_1m > fv_b.cpu_mean_1m

    def test_o1_math_matches_numpy_reference_across_sliding_evictions(self):
        window = 20
        eng = FeatureEngineer(window_seconds=window)
        rng = np.random.default_rng(42)
        cpus = rng.uniform(5.0, 95.0, size=150)
        mems = np.linspace(30.0, 75.0, 150) + rng.normal(0, 1.5, size=150)

        fv = None
        for cpu, mem in zip(cpus, mems, strict=True):
            fv = eng.update(make_metric(cpu=float(cpu), mem=float(mem)))

        assert fv is not None
        cpu_win = cpus[-window:]
        mem_win = mems[-window:]
        mem_mb_win = mem_win * 10.0

        assert abs(fv.cpu_mean_1m - float(np.mean(cpu_win))) < 1e-6
        assert abs(fv.cpu_std_1m - float(np.std(cpu_win, ddof=0))) < 1e-6
        expected_cpu_z = (cpu_win[-1] - np.mean(cpu_win)) / np.std(cpu_win, ddof=0)
        assert abs(fv.cpu_z_score - float(expected_cpu_z)) < 1e-6
        assert abs(fv.cpu_delta - float(cpu_win[-1] - cpu_win[-2])) < 1e-6

        assert abs(fv.memory_mean_1m - float(np.mean(mem_win))) < 1e-6
        assert abs(fv.memory_std_1m - float(np.std(mem_win, ddof=0))) < 1e-6
        expected_slope = float(np.polyfit(np.arange(window), mem_mb_win, 1)[0])
        assert abs(fv.memory_trend_slope - expected_slope) < 1e-6

    def test_periodic_resync_prevents_drift_over_long_stream(self):
        eng = FeatureEngineer(window_seconds=15)
        vals = [10.0 + (i % 7) * 3.5 for i in range(1100)]
        fv = None
        for val in vals:
            fv = eng.update(make_metric(cpu=val, mem=val))
        assert fv is not None
        tail = np.array(vals[-15:])
        assert abs(fv.cpu_mean_1m - float(np.mean(tail))) < 1e-9
        assert abs(fv.cpu_std_1m - float(np.std(tail, ddof=0))) < 1e-9

    def test_lru_capacity_evicts_oldest_services(self):
        eng = FeatureEngineer(max_services=3, ttl_seconds=900.0)
        for i in range(5):
            eng.update(make_metric(f"svc-{i}"))
        assert eng.active_service_count() == 3

    def test_ttl_eviction_removes_stale_services(self):
        now = [100.0]
        eng = FeatureEngineer(max_services=10, ttl_seconds=60.0, clock=lambda: now[0])
        eng.update(make_metric("svc-stale"))
        assert eng.active_service_count() == 1

        now[0] = 161.0
        eng.update(make_metric("svc-fresh"))
        assert eng.active_service_count() == 1


class TestScaleInvariantFeatureEngineer:
    def test_identical_jump_matches_across_low_and_high_cpu_hosts(self):
        low = ScaleInvariantFeatureEngineer(window_seconds=30)
        high = ScaleInvariantFeatureEngineer(window_seconds=30)

        for i in range(25):
            low.update(make_metric("low-ctr", cpu=10.0, mem=50.0))
            high.update(make_metric("high-ec2", cpu=60.0, mem=50.0))

        fv_low = low.update(make_metric("low-ctr", cpu=25.0, mem=50.0))
        fv_high = high.update(make_metric("high-ec2", cpu=75.0, mem=50.0))

        assert fv_low.to_numpy().shape == (1, len(ScaleInvariantFeatureVector.feature_names()))
        # Exact +15 CPU point jump above flat baseline gives identical robust z & EWMA residual
        assert abs(fv_low.cpu_robust_z - fv_high.cpu_robust_z) < 1e-4
        assert abs(fv_low.cpu_ewma_residual - fv_high.cpu_ewma_residual) < 1e-4
        assert ewma_mad_score(fv_low) > 0.9
        assert ewma_mad_score(fv_high) > 0.9

        # Steady baseline stays low-risk on both hosts
        steady_low = low.update(make_metric("low-ctr", cpu=10.0, mem=50.0))
        steady_high = high.update(make_metric("high-ec2", cpu=60.0, mem=50.0))
        assert abs(steady_low.cpu_robust_z) < 1e-4
        assert abs(steady_high.cpu_robust_z) < 1e-4

    def test_lru_and_ttl_eviction(self):
        now = [10.0]
        eng = ScaleInvariantFeatureEngineer(max_services=2, ttl_seconds=30.0, clock=lambda: now[0])
        eng.update(make_metric("a"))
        eng.update(make_metric("b"))
        eng.update(make_metric("c"))
        assert eng.active_service_count() == 2

        now[0] = 50.0
        eng.update(make_metric("fresh"))
        assert eng.active_service_count() == 1
