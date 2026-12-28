"""
Feature Engineering — transforms raw metric dicts into ML-ready feature vectors.

Maintains bounded per-service sliding windows using O(1) ring buffers with
LRU capacity caps and TTL eviction so memory remains flat under long soak loads.
"""
from __future__ import annotations

import logging
import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_RESYNC_INTERVAL = 1024


@dataclass
class FeatureVector:
    """All features fed into the anomaly detection models."""

    service_id: str
    timestamp: float

    # Raw readings
    cpu_percent: float
    memory_percent: float
    memory_mb: float

    # Rolling 1-minute statistics (60 samples @ 1/sec)
    cpu_mean_1m: float = 0.0
    cpu_std_1m: float = 0.0
    cpu_z_score: float = 0.0
    memory_mean_1m: float = 0.0
    memory_std_1m: float = 0.0
    memory_z_score: float = 0.0

    # Rate of change (key for detecting slow drifts)
    cpu_delta: float = 0.0
    memory_delta_mb: float = 0.0

    # Trend slope (OLS linear regression over window)
    memory_trend_slope: float = 0.0

    def to_numpy(self) -> np.ndarray:
        """Flat array for sklearn / ONNX inference."""
        return np.array(
            [[
                self.cpu_percent,
                self.memory_percent,
                self.cpu_mean_1m,
                self.cpu_std_1m,
                self.cpu_z_score,
                self.memory_mean_1m,
                self.memory_std_1m,
                self.memory_z_score,
                self.cpu_delta,
                self.memory_delta_mb,
                self.memory_trend_slope,
            ]],
            dtype=np.float32,
        )

    @classmethod
    def feature_names(cls) -> list[str]:
        return [
            "cpu_percent",
            "memory_percent",
            "cpu_mean_1m",
            "cpu_std_1m",
            "cpu_z_score",
            "memory_mean_1m",
            "memory_std_1m",
            "memory_z_score",
            "cpu_delta",
            "memory_delta_mb",
            "memory_trend_slope",
        ]


class _RollingSeries:
    """O(1) fixed-width sliding window supporting mean, std, z-score, delta, and OLS slope."""

    __slots__ = ("_maxlen", "_ops", "_sum", "_sum_sq", "_sum_xy", "_values")

    def __init__(self, maxlen: int) -> None:
        self._maxlen = maxlen
        self._values: deque[float] = deque(maxlen=maxlen)
        self._sum = 0.0
        self._sum_sq = 0.0
        self._sum_xy = 0.0
        self._ops = 0

    def append(self, value: float) -> None:
        n = len(self._values)
        if n == self._maxlen:
            old = self._values[0]
            # Shifting remaining elements left by 1 decreases sum(i * y_i) by sum(y_1..y_{n-1})
            self._sum_xy = self._sum_xy - (self._sum - old) + (n - 1) * value
            self._sum = self._sum - old + value
            self._sum_sq = self._sum_sq - (old * old) + (value * value)
        else:
            self._sum_xy += n * value
            self._sum += value
            self._sum_sq += value * value

        self._values.append(value)
        self._ops += 1
        if self._ops % _RESYNC_INTERVAL == 0:
            self._resync()

    def _resync(self) -> None:
        self._sum = math.fsum(self._values)
        self._sum_sq = math.fsum(v * v for v in self._values)
        self._sum_xy = math.fsum(i * v for i, v in enumerate(self._values))

    def mean(self) -> float:
        n = len(self._values)
        return self._sum / n if n else 0.0

    def std(self) -> float:
        n = len(self._values)
        if n <= 1:
            return 0.0
        mean = self._sum / n
        variance = max(0.0, (self._sum_sq / n) - (mean * mean))
        return math.sqrt(variance)

    def z_score(self) -> float:
        if len(self._values) < 2:
            return 0.0
        std = self.std()
        if std == 0.0:
            return 0.0
        return (self._values[-1] - self.mean()) / std

    def delta(self) -> float:
        if len(self._values) < 2:
            return 0.0
        return self._values[-1] - self._values[-2]

    def slope(self) -> float:
        """Exact closed-form OLS slope over x = [0, 1, ..., n-1]."""
        n = len(self._values)
        if n < 3:
            return 0.0
        denom = n * (n * n - 1) / 12.0
        x_mean = (n - 1) / 2.0
        return (self._sum_xy - x_mean * self._sum) / denom


class _ServiceWindow:
    """Per-service rolling buffers for CPU, memory %, and memory MB."""

    __slots__ = ("cpu", "last_seen", "memory_mb", "memory_pct")

    def __init__(self, window_seconds: int, now: float) -> None:
        self.cpu = _RollingSeries(window_seconds)
        self.memory_pct = _RollingSeries(window_seconds)
        self.memory_mb = _RollingSeries(window_seconds)
        self.last_seen = now


class FeatureEngineer:
    """
    Bounded stateful feature engineer — maintains O(1) rolling buffers per service
    with LRU capacity eviction and TTL expiration.
    """

    def __init__(
        self,
        window_seconds: int = 60,
        max_services: int = 5000,
        ttl_seconds: float = 900.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.window_seconds = window_seconds
        self.max_services = max_services
        self.ttl_seconds = ttl_seconds
        self._clock = clock or time.monotonic
        self._history: OrderedDict[str, _ServiceWindow] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        while self._history:
            _, oldest = next(iter(self._history.items()))
            if oldest.last_seen >= cutoff:
                break
            self._history.popitem(last=False)

    def _get_or_create_window(self, service_id: str, now: float) -> _ServiceWindow:
        self._evict_expired(now)
        window = self._history.get(service_id)
        if window is not None:
            window.last_seen = now
            self._history.move_to_end(service_id)
            return window

        if len(self._history) >= self.max_services:
            self._history.popitem(last=False)

        window = _ServiceWindow(self.window_seconds, now)
        self._history[service_id] = window
        return window

    def active_service_count(self) -> int:
        """Return number of tracked services after purging expired entries."""
        self._evict_expired(self._clock())
        return len(self._history)

    def update(self, metric: dict[str, Any]) -> FeatureVector:
        service_id = metric["service_id"]
        now = self._clock()
        window = self._get_or_create_window(service_id, now)

        cpu_val = float(metric.get("cpu_percent", 0.0))
        mem_pct_val = float(metric.get("memory_percent", 0.0))
        mem_mb_val = float(metric.get("memory_mb", 0.0))

        window.cpu.append(cpu_val)
        window.memory_pct.append(mem_pct_val)
        window.memory_mb.append(mem_mb_val)

        return FeatureVector(
            service_id=service_id,
            timestamp=metric["timestamp"],
            cpu_percent=cpu_val,
            memory_percent=mem_pct_val,
            memory_mb=mem_mb_val,
            cpu_mean_1m=window.cpu.mean(),
            cpu_std_1m=window.cpu.std(),
            cpu_z_score=window.cpu.z_score(),
            memory_mean_1m=window.memory_pct.mean(),
            memory_std_1m=window.memory_pct.std(),
            memory_z_score=window.memory_pct.z_score(),
            cpu_delta=window.cpu.delta(),
            memory_delta_mb=window.memory_mb.delta(),
            memory_trend_slope=window.memory_mb.slope(),
        )


@dataclass
class ScaleInvariantFeatureVector:
    """Scale-invariant v2 features comparing each service strictly to its own baseline."""

    service_id: str
    timestamp: float

    cpu_robust_z: float = 0.0
    cpu_ewma_residual: float = 0.0
    cpu_pct_delta: float = 0.0
    cpu_ratio_to_baseline: float = 1.0
    mem_robust_z: float = 0.0
    mem_ewma_residual: float = 0.0
    mem_rel_slope: float = 0.0

    def to_numpy(self) -> np.ndarray:
        """Flat array for sklearn / ONNX v2 inference."""
        return np.array(
            [[
                self.cpu_robust_z,
                self.cpu_ewma_residual,
                self.cpu_pct_delta,
                self.cpu_ratio_to_baseline,
                self.mem_robust_z,
                self.mem_ewma_residual,
                self.mem_rel_slope,
            ]],
            dtype=np.float32,
        )

    @classmethod
    def feature_names(cls) -> list[str]:
        return [
            "cpu_robust_z",
            "cpu_ewma_residual",
            "cpu_pct_delta",
            "cpu_ratio_to_baseline",
            "mem_robust_z",
            "mem_ewma_residual",
            "mem_rel_slope",
        ]


def ewma_mad_score(
    fv: ScaleInvariantFeatureVector,
    scale: float = 4.0,
) -> float:
    """Statistical non-ML anomaly score mapping peak robust deviation into [0.0, 1.0]."""
    peak = max(
        abs(fv.cpu_robust_z),
        abs(fv.cpu_ewma_residual),
        abs(fv.mem_robust_z),
        abs(fv.mem_ewma_residual),
        abs(fv.mem_rel_slope) * 40.0,
    )
    return float(np.clip(1.0 - math.exp(-max(0.0, peak) / max(scale, 1e-3)), 0.0, 1.0))


class _RobustSeries:
    """Bounded rolling window tracking prior median/MAD, EWMA baseline, and slope."""

    __slots__ = (
        "_alpha",
        "_ewma",
        "_ewma_dev",
        "_initialized",
        "_prev",
        "_series",
        "_values",
    )

    def __init__(self, maxlen: int, alpha: float = 0.05) -> None:
        self._values: deque[float] = deque(maxlen=maxlen)
        self._series = _RollingSeries(maxlen)
        self._alpha = alpha
        self._initialized = False
        self._ewma = 0.0
        self._ewma_dev = 1.0
        self._prev: float | None = None

    def update(self, value: float, *, floor: float, ratio_floor: float) -> tuple[float, float, float, float, float]:
        """Return (robust_z, ewma_residual, pct_delta, ratio_to_baseline, rel_slope)."""
        if not self._initialized:
            self._values.append(value)
            self._series.append(value)
            self._ewma = value
            self._ewma_dev = floor
            self._prev = value
            self._initialized = True
            return 0.0, 0.0, 0.0, 1.0, 0.0

        # Compare incoming value strictly against the PRIOR baseline so spikes stand out
        if len(self._values) >= 4:
            arr = np.fromiter(self._values, dtype=np.float64, count=len(self._values))
            median = float(np.median(arr))
            mad = float(np.median(np.abs(arr - median)))
            robust_scale = max(1.4826 * mad, floor)
            robust_z = float(np.clip((value - median) / robust_scale, -20.0, 20.0))
        else:
            median = self._ewma
            robust_z = 0.0

        ewma_scale = max(self._ewma_dev, floor)
        ewma_res = float(np.clip((value - self._ewma) / ewma_scale, -20.0, 20.0))

        prev = self._prev if self._prev is not None else value
        base_floor = max(abs(median), ratio_floor)
        pct_delta = float(np.clip((value - prev) / base_floor, -10.0, 10.0))
        ratio = float(np.clip(value / base_floor, 0.0, 20.0))

        # Clamp extreme outliers before updating EWMA so long spikes adapt slowly
        clamped_val = median + float(np.clip(value - median, -4.0 * ewma_scale, 4.0 * ewma_scale))
        diff = abs(clamped_val - self._ewma)
        self._ewma = (1.0 - self._alpha) * self._ewma + self._alpha * clamped_val
        self._ewma_dev = max(floor, (1.0 - self._alpha) * self._ewma_dev + self._alpha * diff)

        self._values.append(value)
        self._series.append(value)
        self._prev = value

        rel_slope = float(np.clip(self._series.slope() / max(abs(median), ratio_floor), -5.0, 5.0))
        return robust_z, ewma_res, pct_delta, ratio, rel_slope


class _ScaleInvariantWindow:
    __slots__ = ("cpu", "last_seen", "memory_mb")

    def __init__(self, window_seconds: int, now: float, alpha: float = 0.05) -> None:
        self.cpu = _RobustSeries(window_seconds, alpha=alpha)
        self.memory_mb = _RobustSeries(window_seconds, alpha=alpha)
        self.last_seen = now


class ScaleInvariantFeatureEngineer:
    """Bounded LRU+TTL feature engineer emitting relative v2 features per service."""

    def __init__(
        self,
        window_seconds: int = 120,
        max_services: int = 5000,
        ttl_seconds: float = 900.0,
        ewma_alpha: float = 0.05,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.window_seconds = window_seconds
        self.max_services = max_services
        self.ttl_seconds = ttl_seconds
        self.ewma_alpha = ewma_alpha
        self._clock = clock or time.monotonic
        self._history: OrderedDict[str, _ScaleInvariantWindow] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        while self._history:
            _, oldest = next(iter(self._history.items()))
            if oldest.last_seen >= cutoff:
                break
            self._history.popitem(last=False)

    def _get_or_create_window(self, service_id: str, now: float) -> _ScaleInvariantWindow:
        self._evict_expired(now)
        window = self._history.get(service_id)
        if window is not None:
            window.last_seen = now
            self._history.move_to_end(service_id)
            return window

        if len(self._history) >= self.max_services:
            self._history.popitem(last=False)

        window = _ScaleInvariantWindow(self.window_seconds, now, alpha=self.ewma_alpha)
        self._history[service_id] = window
        return window

    def active_service_count(self) -> int:
        self._evict_expired(self._clock())
        return len(self._history)

    def update(self, metric: dict[str, Any]) -> ScaleInvariantFeatureVector:
        service_id = metric["service_id"]
        now = self._clock()
        window = self._get_or_create_window(service_id, now)

        cpu_val = float(metric.get("cpu_percent", 0.0))
        mem_mb_val = float(metric.get("memory_mb", 0.0))

        cpu_rz, cpu_ewma, cpu_pd, cpu_ratio, _ = window.cpu.update(
            cpu_val, floor=1.0, ratio_floor=5.0
        )
        mem_rz, mem_ewma, _, _, mem_rel_slope = window.memory_mb.update(
            mem_mb_val, floor=1.0, ratio_floor=10.0
        )

        return ScaleInvariantFeatureVector(
            service_id=service_id,
            timestamp=metric["timestamp"],
            cpu_robust_z=cpu_rz,
            cpu_ewma_residual=cpu_ewma,
            cpu_pct_delta=cpu_pd,
            cpu_ratio_to_baseline=cpu_ratio,
            mem_robust_z=mem_rz,
            mem_ewma_residual=mem_ewma,
            mem_rel_slope=mem_rel_slope,
        )
