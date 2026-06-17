"""
Feature Engineering — transforms raw metric dicts into ML-ready feature vectors.

This module is the Pandas/NumPy core of the ML pipeline.
It maintains a per-service rolling window and computes:
  - Rolling statistics (mean, std)
  - Z-scores (how many std devs from the mean?)
  - Delta / rate-of-change (memory growing? → leak signal)
  - Linear trend slope (upward drift over 5 min → OOM prediction)

Used by: ml_inference_consumer.py
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Feature vector schema ─────────────────────────────────────────────────────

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
    cpu_z_score: float = 0.0          # how unusual is this CPU reading?
    memory_mean_1m: float = 0.0
    memory_std_1m: float = 0.0
    memory_z_score: float = 0.0

    # Rate of change (key for detecting slow drifts)
    cpu_delta: float = 0.0            # CPU change since last tick
    memory_delta_mb: float = 0.0      # Memory change in MB since last tick

    # Trend slopes (linear regression over window)
    memory_trend_slope: float = 0.0   # positive → growing → potential leak

    def to_numpy(self) -> np.ndarray:
        """Flat array for sklearn / ONNX inference."""
        return np.array([[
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
        ]], dtype=np.float32)

    @classmethod
    def feature_names(cls) -> list[str]:
        return [
            "cpu_percent", "memory_percent",
            "cpu_mean_1m", "cpu_std_1m", "cpu_z_score",
            "memory_mean_1m", "memory_std_1m", "memory_z_score",
            "cpu_delta", "memory_delta_mb", "memory_trend_slope",
        ]


# ── Engineer ──────────────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Stateful feature engineer — maintains rolling history per service.
    Call .update(metric_dict) to get a FeatureVector back.
    """

    def __init__(self, window_seconds: int = 60):
        self.window_seconds = window_seconds
        # Per-service rolling DataFrame
        self._history: Dict[str, pd.DataFrame] = {}

    def update(self, metric: Dict[str, Any]) -> FeatureVector:
        service_id = metric["service_id"]

        # Init history for new services
        if service_id not in self._history:
            self._history[service_id] = pd.DataFrame(
                columns=["timestamp", "cpu_percent", "memory_percent", "memory_mb"]
            )

        # Append new row
        new_row = pd.DataFrame([{
            "timestamp": metric["timestamp"],
            "cpu_percent": float(metric.get("cpu_percent", 0.0)),
            "memory_percent": float(metric.get("memory_percent", 0.0)),
            "memory_mb": float(metric.get("memory_mb", 0.0)),
        }])

        df = pd.concat(
            [self._history[service_id], new_row], ignore_index=True
        ).tail(self.window_seconds)

        self._history[service_id] = df

        return FeatureVector(
            service_id=service_id,
            timestamp=metric["timestamp"],
            cpu_percent=new_row["cpu_percent"].iloc[0],
            memory_percent=new_row["memory_percent"].iloc[0],
            memory_mb=new_row["memory_mb"].iloc[0],

            # Rolling stats
            cpu_mean_1m=float(df["cpu_percent"].mean()),
            cpu_std_1m=float(df["cpu_percent"].std(ddof=0)) if len(df) > 1 else 0.0,
            cpu_z_score=self._z_score(df["cpu_percent"]),
            memory_mean_1m=float(df["memory_percent"].mean()),
            memory_std_1m=float(df["memory_percent"].std(ddof=0)) if len(df) > 1 else 0.0,
            memory_z_score=self._z_score(df["memory_percent"]),

            # Deltas
            cpu_delta=self._delta(df["cpu_percent"]),
            memory_delta_mb=self._delta(df["memory_mb"]),

            # Trend slope (memory growth rate → OOM early warning)
            memory_trend_slope=self._trend_slope(df["memory_mb"]),
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _z_score(series: pd.Series) -> float:
        """Standard score of the most recent value."""
        if len(series) < 2:
            return 0.0
        std = series.std(ddof=0)
        if std == 0:
            return 0.0
        return float((series.iloc[-1] - series.mean()) / std)

    @staticmethod
    def _delta(series: pd.Series) -> float:
        """Change between last two readings."""
        if len(series) < 2:
            return 0.0
        return float(series.iloc[-1] - series.iloc[-2])

    @staticmethod
    def _trend_slope(series: pd.Series) -> float:
        """
        Linear regression slope over the full window.
        Positive → upward trend → potential memory leak.
        """
        if len(series) < 3:
            return 0.0
        x = np.arange(len(series), dtype=np.float32)
        slope = float(np.polyfit(x, series.values.astype(np.float32), 1)[0])
        return slope
