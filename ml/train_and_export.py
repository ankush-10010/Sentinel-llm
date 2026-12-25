"""
Unified Training & ONNX Export Pipeline (runs identically on Google Colab & local CPU/GPU).

Eliminates training-serving skew by generating features with the exact same
`FeatureEngineer` used in `pipeline/consumers/ml_inference_consumer.py`,
exporting `StandardScaler` -> `scaler_v1.onnx` alongside `isolation_forest_v1.onnx`
and `lstm_v1.onnx`, and calibrating `lstm_mse_scale` in `model_metadata.json`.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.feature_engineering import FeatureEngineer, FeatureVector  # noqa: E402

NAB_CPU_URL = (
    "https://raw.githubusercontent.com/numenta/NAB/master/"
    "data/realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv"
)
NAB_LABELS_URL = (
    "https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_windows.json"
)
NAB_KEY = "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv"
SEQ_LEN = 10
ANOMALY_THRESHOLD = 0.65


def resolve_default_output_dir() -> Path:
    """Use Google Drive on Colab when available, otherwise local ml/onnx/."""
    try:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount("/content/drive")
        drive_dir = Path("/content/drive/MyDrive/SentinalAI_models")
        drive_dir.mkdir(parents=True, exist_ok=True)
        return drive_dir
    except ImportError:
        local_dir = REPO_ROOT / "ml" / "onnx"
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir


def generate_synthetic_telemetry(
    n_points: int = 2400,
    seed: int = 42,
    *,
    service_id: str = "train-svc-01",
    base_cpu: float = 8.0,
    base_mem_mb: float = 48.0,
    mem_percent_ratio: float = 0.04,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Generate realistic multi-metric telemetry with labeled CPU spikes and memory leaks."""
    rng = np.random.default_rng(seed)
    base_ts = 1_700_000_000.0
    records: list[dict[str, Any]] = []
    labels = np.zeros(n_points, dtype=np.int64)

    cpu_baseline = base_cpu + 3.0 * np.sin(np.linspace(0, 12 * np.pi, n_points))
    cpu = np.clip(cpu_baseline + rng.normal(0, 1.8, n_points), 0.5, 99.0)
    mem_mb = np.clip(base_mem_mb + rng.normal(0, 0.8, n_points), 10.0, 8192.0)

    # Inject realistic CPU spikes (including 35-95% relative jumps)
    for frac in (0.17, 0.40, 0.62, 0.85):
        start = int(n_points * frac)
        end = min(start + max(3, n_points // 200), n_points)
        if end > start:
            cpu[start:end] = rng.uniform(45.0, 96.0, size=end - start)
            labels[start:end] = 1

    # Inject gradual memory leak drifts
    for frac in (0.27, 0.73):
        start = int(n_points * frac)
        end = min(start + max(6, n_points // 60), n_points)
        if end > start + 2:
            ramp = np.linspace(0.0, 95.0, end - start)
            mem_mb[start:end] += ramp
            labels[start + 2 : end] = 1

    for i in range(n_points):
        records.append(
            {
                "service_id": service_id,
                "timestamp": base_ts + float(i),
                "cpu_percent": float(cpu[i]),
                "memory_percent": float(np.clip(mem_mb[i] * mem_percent_ratio, 0.05, 99.0)),
                "memory_mb": float(mem_mb[i]),
            }
        )
    return records, labels


def _split_chronological(
    records: list[dict[str, Any]],
    labels: np.ndarray,
    train_frac: float = 0.7,
) -> tuple[list[dict[str, Any]], np.ndarray, list[dict[str, Any]], np.ndarray]:
    split = int(len(records) * train_frac)
    return records[:split], labels[:split], records[split:], labels[split:]


def load_split_telemetry(
    use_remote: bool = True,
) -> tuple[list[dict[str, Any]], np.ndarray, list[dict[str, Any]], np.ndarray]:
    """
    Build leakage-free, distribution-matched train/val splits across varied
    simulated service baselines + optional real NAB AWS CloudWatch CPU traces.

    Splits EACH source 70/30 independently so train and val share identical
    memory/CPU resting distributions (avoiding cross-source scaler explosions).
    """
    train_records: list[dict[str, Any]] = []
    train_labels_parts: list[np.ndarray] = []
    val_records: list[dict[str, Any]] = []
    val_labels_parts: list[np.ndarray] = []

    # Multiple service profiles mirroring real Docker/psutil container footprints
    profiles = (
        ("train-svc-01", 6.0, 42.0, 0.025, 42),
        ("train-svc-02", 12.0, 78.0, 0.015, 43),
        ("train-svc-03", 4.0, 120.0, 0.012, 44),
        ("train-svc-04", 18.0, 62.0, 0.035, 45),
    )
    for svc_id, base_cpu, base_mem, mem_ratio, svc_seed in profiles:
        recs, lbls = generate_synthetic_telemetry(
            n_points=1200,
            seed=svc_seed,
            service_id=svc_id,
            base_cpu=base_cpu,
            base_mem_mb=base_mem,
            mem_percent_ratio=mem_ratio,
        )
        tr_r, tr_y, va_r, va_y = _split_chronological(recs, lbls, train_frac=0.7)
        train_records.extend(tr_r)
        train_labels_parts.append(tr_y)
        val_records.extend(va_r)
        val_labels_parts.append(va_y)

    if use_remote:
        try:
            df = pd.read_csv(NAB_CPU_URL)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            with urllib.request.urlopen(NAB_LABELS_URL, timeout=10) as resp:
                windows = json.loads(resp.read().decode("utf-8")).get(NAB_KEY, [])

            ts_epochs = df["timestamp"].astype("int64").to_numpy() / 1e9
            nab_labels = np.zeros(len(df), dtype=np.int64)
            for win_start, win_end in windows:
                t0 = pd.Timestamp(win_start, tz="UTC").timestamp()
                t1 = pd.Timestamp(win_end, tz="UTC").timestamp()
                nab_labels[(ts_epochs >= t0) & (ts_epochs <= t1)] = 1

            vals = df["value"].to_numpy(dtype=np.float64)
            cpu_scaled = np.clip(
                (vals / max(float(np.percentile(vals, 99)), 1.0)) * 55.0, 0.5, 99.0
            )
            rng = np.random.default_rng(7)
            mem_mb = np.clip(72.0 + rng.normal(0, 4.0, len(df)), 15.0, 8192.0)

            nab_records = [
                {
                    "service_id": "nab-ec2-cpu",
                    "timestamp": float(ts_epochs[i]),
                    "cpu_percent": float(cpu_scaled[i]),
                    "memory_percent": float(np.clip(mem_mb[i] * 0.02, 0.05, 99.0)),
                    "memory_mb": float(mem_mb[i]),
                }
                for i in range(len(df))
            ]
            tr_r, tr_y, va_r, va_y = _split_chronological(nab_records, nab_labels, train_frac=0.7)
            train_records.extend(tr_r)
            train_labels_parts.append(tr_y)
            val_records.extend(va_r)
            val_labels_parts.append(va_y)
        except (OSError, ValueError) as exc:
            print(f"NAB download unavailable ({exc}); using synthetic telemetry only.")

    return (
        train_records,
        np.concatenate(train_labels_parts),
        val_records,
        np.concatenate(val_labels_parts),
    )


def load_nab_telemetry(
    use_remote: bool = True,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Backward-compatible wrapper returning combined telemetry records and labels."""
    tr_r, tr_y, va_r, va_y = load_split_telemetry(use_remote=use_remote)
    return tr_r + va_r, np.concatenate([tr_y, va_y])


def build_feature_matrix(
    records: list[dict[str, Any]],
    window_seconds: int = 60,
) -> np.ndarray:
    """Compute exact production FeatureVector rows using shared FeatureEngineer."""
    eng = FeatureEngineer(window_seconds=window_seconds, max_services=100, ttl_seconds=1e9)
    rows = [eng.update(rec).to_numpy()[0] for rec in records]
    return np.asarray(rows, dtype=np.float32)


def create_sequences(data: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Build sliding (N, seq_len, F) sequences matching ml_inference_consumer."""
    if len(data) < seq_len:
        raise ValueError(f"Need at least {seq_len} samples to build sequences, got {len(data)}")
    return np.lib.stride_tricks.sliding_window_view(data, (seq_len, data.shape[1]))[:, 0, :, :].copy()


def _build_per_service_sequences(
    records: list[dict[str, Any]],
    X_scaled: np.ndarray,
    labels: np.ndarray,
    seq_len: int = SEQ_LEN,
    normal_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding sequences independently per service_id (no cross-service windows)."""
    by_svc: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        if normal_only and labels[idx] != 0:
            continue
        by_svc.setdefault(str(rec["service_id"]), []).append(idx)

    seq_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    for indices in by_svc.values():
        if len(indices) < seq_len:
            continue
        arr = X_scaled[indices]
        lbl = labels[indices]
        seq_parts.append(create_sequences(arr, seq_len))
        label_parts.append(lbl[seq_len - 1 :])

    if not seq_parts:
        raise ValueError(f"No service had at least {seq_len} samples for sequence creation")
    return np.concatenate(seq_parts, axis=0), np.concatenate(label_parts, axis=0)


def _build_lstm_class():
    import torch
    import torch.nn as nn

    class LSTMAutoencoder(nn.Module):
        def __init__(self, input_dim: int = 11, hidden_dim: int = 32) -> None:
            super().__init__()
            self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
            self.decoder = nn.LSTM(hidden_dim, input_dim, batch_first=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, (hidden, _) = self.encoder(x)
            hidden_rep = hidden.squeeze(0).unsqueeze(1).repeat(1, x.size(1), 1)
            out, _ = self.decoder(hidden_rep)
            return out

    return LSTMAutoencoder


def train_and_export(
    output_dir: Path,
    use_remote: bool = True,
    n_trials: int = 15,
    epochs: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Train StandardScaler, IsolationForest (Optuna), and PyTorch LSTM; export all to ONNX."""
    import optuna
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score, f1_score
    from sklearn.preprocessing import StandardScaler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_records, y_train, val_records, y_val = load_split_telemetry(use_remote=use_remote)
    # Build features continuously per service to mirror live streaming, then split cleanly
    X_train_raw = build_feature_matrix(train_records)
    X_val_raw = build_feature_matrix(val_records)

    # Fit scaler strictly on normal training rows when available
    normal_train = X_train_raw[y_train == 0]
    scaler = StandardScaler()
    scaler.fit(normal_train if len(normal_train) >= 50 else X_train_raw)

    X_train_normal = scaler.transform(
        normal_train if len(normal_train) >= 50 else X_train_raw
    ).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)

    # ── 1. Isolation Forest + Optuna HPO (PR-AUC, trained on normal baseline) ─
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 220),
            "max_samples": trial.suggest_float("max_samples", 0.3, 1.0),
            "contamination": trial.suggest_float("contamination", 0.005, 0.02),
            "random_state": seed,
        }
        clf = IsolationForest(**params).fit(X_train_normal)
        if y_val.sum() > 0:
            scores = -clf.decision_function(X_val)
            return float(average_precision_score(y_val, scores))
        return 0.0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best_if = IsolationForest(**study.best_params, random_state=seed).fit(X_train_normal)

    if_val_decision = best_if.decision_function(X_val)
    if_val_normal = if_val_decision[y_val == 0]
    if_p01 = float(np.percentile(if_val_normal if len(if_val_normal) else if_val_decision, 1))
    if_p50 = float(np.percentile(if_val_normal if len(if_val_normal) else if_val_decision, 50))
    if_decision_offset = if_p01
    if_decision_scale = max(6.0, min(30.0, 2.5 / max(if_p50 - if_p01, 0.05)))
    threshold_logit = math.log(ANOMALY_THRESHOLD / (1.0 - ANOMALY_THRESHOLD))
    if_probs = 1.0 / (
        1.0 + np.exp(np.clip((if_val_decision - if_decision_offset) * if_decision_scale - threshold_logit, -50.0, 50.0))
    )
    if_preds = (if_probs >= ANOMALY_THRESHOLD).astype(int)
    if_f1 = float(f1_score(y_val, if_preds, zero_division=0)) if y_val.sum() else 0.0
    if_ap = float(average_precision_score(y_val, -if_val_decision)) if y_val.sum() else 0.0
    if_fpr = float(np.mean(if_preds[y_val == 0])) if (y_val == 0).sum() else 0.0
    if_recall = float(np.mean(if_preds[y_val == 1])) if y_val.sum() else 0.0

    # ── 2. PyTorch LSTM Autoencoder ──────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train_scaled = scaler.transform(X_train_raw).astype(np.float32)
    train_seqs, _ = _build_per_service_sequences(
        train_records, X_train_scaled, y_train, seq_len=SEQ_LEN, normal_only=True
    )
    val_seqs, val_seq_labels = _build_per_service_sequences(
        val_records, X_val, y_val, seq_len=SEQ_LEN, normal_only=False
    )

    LSTMAutoencoder = _build_lstm_class()
    lstm_model = LSTMAutoencoder(input_dim=X_train_normal.shape[1], hidden_dim=32).to(device)
    optimizer = optim.Adam(lstm_model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(train_seqs)),
        batch_size=64,
        shuffle=True,
    )
    lstm_model.train()
    for _ in range(epochs):
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            loss = criterion(lstm_model(batch_x), batch_x)
            loss.backward()
            optimizer.step()

    lstm_model.eval()
    with torch.no_grad():
        val_t = torch.from_numpy(val_seqs).to(device)
        recon = lstm_model(val_t).cpu().numpy()
    val_mse = np.mean((recon - val_seqs) ** 2, axis=(1, 2))
    normal_val_mse = val_mse[val_seq_labels == 0]
    p99_normal = float(np.percentile(normal_val_mse if len(normal_val_mse) else val_mse, 99))
    # Calibrate so p99 normal MSE maps to ANOMALY_THRESHOLD (0.65) -> ~1% FPR
    lstm_mse_scale = max(p99_normal / -math.log(1.0 - ANOMALY_THRESHOLD), 1e-4)
    lstm_probs = np.clip(1.0 - np.exp(-val_mse / lstm_mse_scale), 0.0, 1.0)
    lstm_preds = (lstm_probs >= ANOMALY_THRESHOLD).astype(int)
    lstm_ap = (
        float(average_precision_score(val_seq_labels, val_mse))
        if val_seq_labels.sum()
        else 0.0
    )
    lstm_fpr = float(np.mean(lstm_preds[val_seq_labels == 0])) if (val_seq_labels == 0).sum() else 0.0
    lstm_recall = float(np.mean(lstm_preds[val_seq_labels == 1])) if val_seq_labels.sum() else 0.0

    # ── 3. Export to ONNX ────────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    initial_type = [("float_input", FloatTensorType([None, X_train_normal.shape[1]]))]
    opset = {"": 15, "ai.onnx.ml": 3}

    scaler_onnx = convert_sklearn(scaler, initial_types=initial_type, target_opset=opset)
    (output_dir / "scaler_v1.onnx").write_bytes(scaler_onnx.SerializeToString())

    if_onnx = convert_sklearn(best_if, initial_types=initial_type, target_opset=opset)
    (output_dir / "isolation_forest_v1.onnx").write_bytes(if_onnx.SerializeToString())

    lstm_cpu = lstm_model.cpu().eval()
    dummy_input = torch.randn(1, SEQ_LEN, X_train_normal.shape[1], dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        "opset_version": 15,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(lstm_cpu, dummy_input, str(output_dir / "lstm_v1.onnx"), **export_kwargs)

    metadata = {
        "feature_names": FeatureVector.feature_names(),
        "seq_len": SEQ_LEN,
        "anomaly_threshold": ANOMALY_THRESHOLD,
        "lstm_mse_scale": round(lstm_mse_scale, 6),
        "if_decision_offset": round(if_decision_offset, 6),
        "if_decision_scale": round(if_decision_scale, 6),
        "isolation_forest_params": study.best_params,
        "metrics": {
            "isolation_forest_val_f1": round(if_f1, 4),
            "isolation_forest_val_pr_auc": round(if_ap, 4),
            "isolation_forest_val_fpr": round(if_fpr, 4),
            "isolation_forest_val_recall": round(if_recall, 4),
            "lstm_val_pr_auc": round(lstm_ap, 4),
            "lstm_val_fpr": round(lstm_fpr, 4),
            "lstm_val_recall": round(lstm_recall, 4),
        },
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SentinelAI models and export to ONNX.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-trials", type=int, default=15)
    parser.add_argument("--offline", action="store_true", help="Skip NAB download and use synthetic data")
    args = parser.parse_args()

    out_dir = args.output_dir or resolve_default_output_dir()
    meta = train_and_export(
        output_dir=out_dir,
        use_remote=not args.offline,
        n_trials=args.n_trials,
        epochs=args.epochs,
    )
    print(f"Exported ONNX artifacts to {out_dir}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
