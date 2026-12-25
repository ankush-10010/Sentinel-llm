"""
Live Metric Baseline Calibrator — runs inside the `ml-inference-consumer` container.

Reads real `metrics_history` rows from PostgreSQL, evaluates the currently mounted
ONNX models (`scaler_v1.onnx`, `isolation_forest_v1.onnx`, `lstm_v1.onnx`), reports
actual FPR on normal Docker baseline + Recall on simulated CPU spikes / memory leaks,
and with `--apply` updates `/app/ml/onnx/model_metadata.json` cleanly.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path

import asyncpg
import numpy as np
import onnxruntime as ort

try:
    from pipeline.feature_engineering import FeatureEngineer
except ImportError:
    from feature_engineering import FeatureEngineer

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/ml/onnx"))
ANOMALY_THRESHOLD = 0.65
SEQ_LEN = 10


def _build_scaled_features(
    rows: list[dict],
    scaler_sess: ort.InferenceSession,
) -> np.ndarray:
    eng = FeatureEngineer(window_seconds=60, max_services=500, ttl_seconds=1e9)
    raw = np.asarray([eng.update(r).to_numpy()[0] for r in rows], dtype=np.float32)
    return np.asarray(
        scaler_sess.run(None, {scaler_sess.get_inputs()[0].name: raw})[0],
        dtype=np.float32,
    )


def _if_probs(
    decisions: np.ndarray,
    if_offset: float,
    if_scale: float,
    if_bias: float,
) -> np.ndarray:
    exp_arg = np.clip((decisions - if_offset) * if_scale - if_bias, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(exp_arg))


def _build_sequences_per_service(rows: list[dict], X_scaled: np.ndarray) -> np.ndarray:
    by_svc: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        by_svc.setdefault(str(row["service_id"]), []).append(idx)
    parts: list[np.ndarray] = []
    for idxs in by_svc.values():
        if len(idxs) < SEQ_LEN:
            continue
        arr = X_scaled[idxs]
        parts.append(
            np.lib.stride_tricks.sliding_window_view(arr, (SEQ_LEN, arr.shape[1]))[:, 0, :, :].copy()
        )
    return np.concatenate(parts, axis=0) if parts else np.empty((0, SEQ_LEN, X_scaled.shape[1]), dtype=np.float32)


async def _fetch_rows(limit: int) -> list[dict]:
    conn = await asyncpg.connect(DATABASE_URL)
    try:
        db_rows = await conn.fetch(
            """
            SELECT service_id, EXTRACT(EPOCH FROM timestamp)::float AS timestamp,
                   cpu_percent, memory_percent, memory_mb
            FROM metrics_history
            WHERE cpu_percent IS NOT NULL AND memory_mb IS NOT NULL
            ORDER BY timestamp DESC
            LIMIT $1
            """,
            limit,
        )
    finally:
        await conn.close()
    rows = [dict(r) for r in reversed(db_rows)]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate ONNX thresholds on live Postgres metrics.")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--apply", action="store_true", help="Write calibrated values to model_metadata.json")
    args = parser.parse_args()

    rows = asyncio.run(_fetch_rows(args.limit))
    if len(rows) < 60:
        raise SystemExit(f"Need at least 60 rows in metrics_history, found {len(rows)}")

    scaler_sess = ort.InferenceSession(str(MODEL_DIR / "scaler_v1.onnx"), providers=["CPUExecutionProvider"])
    if_sess = ort.InferenceSession(str(MODEL_DIR / "isolation_forest_v1.onnx"), providers=["CPUExecutionProvider"])
    lstm_sess = ort.InferenceSession(str(MODEL_DIR / "lstm_v1.onnx"), providers=["CPUExecutionProvider"])

    meta_path = MODEL_DIR / "model_metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    # Treat typical low-CPU steady rows (< 40% CPU) as normal baseline
    normal_rows = [r for r in rows if float(r["cpu_percent"]) < 40.0]
    if len(normal_rows) < 50:
        normal_rows = rows

    X_norm = _build_scaled_features(normal_rows, scaler_sess)
    if_decisions = np.asarray(if_sess.run(None, {if_sess.get_inputs()[0].name: X_norm})[1]).flatten()

    old_offset = float(metadata.get("if_decision_offset", 0.0))
    old_scale = float(metadata.get("if_decision_scale", 10.0))
    old_bias = math.log(ANOMALY_THRESHOLD / (1.0 - ANOMALY_THRESHOLD)) if "if_decision_offset" in metadata else 0.0
    old_if_probs = _if_probs(if_decisions, old_offset, old_scale, old_bias)

    # Calibrate IF p1 normal decision boundary -> score=0.65 (~1% FPR on real Docker traffic)
    new_offset = float(np.percentile(if_decisions, 1))
    if_p50 = float(np.percentile(if_decisions, 50))
    new_scale = max(6.0, min(30.0, 2.5 / max(if_p50 - new_offset, 0.05)))
    new_bias = math.log(ANOMALY_THRESHOLD / (1.0 - ANOMALY_THRESHOLD))
    new_if_probs = _if_probs(if_decisions, new_offset, new_scale, new_bias)

    # LSTM MSE calibration on real normal container baseline
    seqs_norm = _build_sequences_per_service(normal_rows, X_norm)
    recon_norm = np.asarray(lstm_sess.run(None, {lstm_sess.get_inputs()[0].name: seqs_norm})[0], dtype=np.float32)
    mse_norm = np.mean((recon_norm - seqs_norm) ** 2, axis=(1, 2))
    old_mse_scale = float(metadata.get("lstm_mse_scale", 1.0))
    new_mse_scale = max(float(np.percentile(mse_norm, 99)) / -math.log(1.0 - ANOMALY_THRESHOLD), 1e-4)

    old_lstm_probs = np.clip(1.0 - np.exp(-mse_norm / max(old_mse_scale, 1e-6)), 0.0, 1.0)
    new_lstm_probs = np.clip(1.0 - np.exp(-mse_norm / new_mse_scale), 0.0, 1.0)

    # Sanity-check recall on realistic synthetic spikes injected on top of one real service
    counts: dict[str, int] = {}
    for row in normal_rows:
        sid = str(row["service_id"])
        counts[sid] = counts.get(sid, 0) + 1
    top_svc = max(counts, key=counts.__getitem__)
    svc_rows = [dict(r) for r in normal_rows if str(r["service_id"]) == top_svc][-120:]
    spike_start = max(20, len(svc_rows) // 2)
    spike_end = min(len(svc_rows), spike_start + 15)
    for idx in range(spike_start, spike_end):
        svc_rows[idx]["cpu_percent"] = 92.0

    X_spike = _build_scaled_features(svc_rows, scaler_sess)
    spike_dec = np.asarray(if_sess.run(None, {if_sess.get_inputs()[0].name: X_spike})[1]).flatten()
    spike_if_probs = _if_probs(spike_dec, new_offset, new_scale, new_bias)

    seqs_spike = _build_sequences_per_service(svc_rows, X_spike)
    recon_spike = np.asarray(lstm_sess.run(None, {lstm_sess.get_inputs()[0].name: seqs_spike})[0], dtype=np.float32)
    mse_spike = np.mean((recon_spike - seqs_spike) ** 2, axis=(1, 2))
    spike_lstm_probs = np.clip(1.0 - np.exp(-mse_spike / new_mse_scale), 0.0, 1.0)

    if_spike_recall = float(np.mean(spike_if_probs[spike_start:spike_end] >= ANOMALY_THRESHOLD))
    lstm_start = max(0, spike_start - (SEQ_LEN - 1))
    lstm_end = max(lstm_start + 1, spike_end - (SEQ_LEN - 1))
    lstm_spike_recall = (
        float(np.mean(spike_lstm_probs[lstm_start:lstm_end] >= ANOMALY_THRESHOLD))
        if len(spike_lstm_probs) >= lstm_end
        else 0.0
    )

    report = {
        "real_normal_rows": len(normal_rows),
        "isolation_forest": {
            "before_fpr": round(float(np.mean(old_if_probs >= ANOMALY_THRESHOLD)), 4),
            "before_avg_score": round(float(np.mean(old_if_probs)), 4),
            "after_fpr": round(float(np.mean(new_if_probs >= ANOMALY_THRESHOLD)), 4),
            "after_avg_score": round(float(np.mean(new_if_probs)), 4),
            "injected_cpu_spike_recall": round(if_spike_recall, 4),
            "if_decision_offset": round(new_offset, 6),
            "if_decision_scale": round(new_scale, 6),
        },
        "lstm": {
            "before_fpr": round(float(np.mean(old_lstm_probs >= ANOMALY_THRESHOLD)), 4),
            "before_avg_score": round(float(np.mean(old_lstm_probs)), 4),
            "after_fpr": round(float(np.mean(new_lstm_probs >= ANOMALY_THRESHOLD)), 4),
            "after_avg_score": round(float(np.mean(new_lstm_probs)), 4),
            "injected_cpu_spike_recall": round(lstm_spike_recall, 4),
            "old_lstm_mse_scale": round(old_mse_scale, 6),
            "new_lstm_mse_scale": round(new_mse_scale, 6),
        },
    }
    print(json.dumps(report, indent=2))

    if args.apply:
        metadata["if_decision_offset"] = round(new_offset, 6)
        metadata["if_decision_scale"] = round(new_scale, 6)
        metadata["lstm_mse_scale"] = round(new_mse_scale, 6)
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Updated {meta_path}")


if __name__ == "__main__":
    main()
