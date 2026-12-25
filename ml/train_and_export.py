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


def resolve_default_output_dir() -> Path:
    """Use Google Drive on Colab when available, otherwise local ml/onnx/."""
    try:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount("/content/drive")
        drive_dir = Path("/content/drive/MyDrive/SentinalAI/onnx")
        drive_dir.mkdir(parents=True, exist_ok=True)
        return drive_dir
    except ImportError:
        local_dir = REPO_ROOT / "ml" / "onnx"
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir


def generate_synthetic_telemetry(
    n_points: int = 2400,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Generate realistic multi-metric telemetry with labeled CPU spikes and memory leaks."""
    rng = np.random.default_rng(seed)
    base_ts = 1_700_000_000.0
    records: list[dict[str, Any]] = []
    labels = np.zeros(n_points, dtype=np.int64)

    cpu_baseline = 6.0 + 3.0 * np.sin(np.linspace(0, 12 * np.pi, n_points))
    cpu = np.clip(cpu_baseline + rng.normal(0, 1.5, n_points), 0.5, 99.0)
    mem_mb = 40.0 + rng.normal(0, 0.3, n_points)

    # Inject realistic CPU spikes (including 35-95% relative jumps)
    for frac in (0.17, 0.40, 0.62, 0.85):
        start = int(n_points * frac)
        end = min(start + max(3, n_points // 200), n_points)
        if end > start:
            cpu[start:end] = rng.uniform(42.0, 96.0, size=end - start)
            labels[start:end] = 1

    # Inject gradual memory leak drifts
    for frac in (0.27, 0.73):
        start = int(n_points * frac)
        end = min(start + max(6, n_points // 60), n_points)
        if end > start + 2:
            ramp = np.linspace(0.0, 85.0, end - start)
            mem_mb[start:end] += ramp
            labels[start + 2 : end] = 1

    for i in range(n_points):
        records.append(
            {
                "service_id": "train-svc-01",
                "timestamp": base_ts + float(i),
                "cpu_percent": float(cpu[i]),
                "memory_percent": float(np.clip(mem_mb[i] / 160.0, 0.05, 99.0)),
                "memory_mb": float(mem_mb[i]),
            }
        )
    return records, labels


def load_nab_telemetry(
    use_remote: bool = True,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """
    Load real NAB CloudWatch CPU data + labels when reachable, combined with
    multi-metric telemetry matching `mock-service` memory & CPU ranges.
    """
    syn_records, syn_labels = generate_synthetic_telemetry(n_points=2400, seed=42)
    if not use_remote:
        return syn_records, syn_labels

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

        # Scale NAB CPU values into [0, 100] % range and pair with steady baseline memory
        vals = df["value"].to_numpy(dtype=np.float64)
        cpu_scaled = np.clip((vals / max(float(np.percentile(vals, 99)), 1.0)) * 55.0, 0.5, 99.0)
        rng = np.random.default_rng(7)
        mem_mb = 28.0 + rng.normal(0, 0.25, len(df))

        nab_records = [
            {
                "service_id": "nab-ec2-cpu",
                "timestamp": float(ts_epochs[i]),
                "cpu_percent": float(cpu_scaled[i]),
                "memory_percent": float(mem_mb[i] / 160.0),
                "memory_mb": float(mem_mb[i]),
            }
            for i in range(len(df))
        ]
        return nab_records + syn_records, np.concatenate([nab_labels, syn_labels])
    except (OSError, ValueError) as exc:
        print(f"NAB download unavailable ({exc}); using synthetic telemetry only.")
        return syn_records, syn_labels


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

    records, labels = load_nab_telemetry(use_remote=use_remote)
    X_raw = build_feature_matrix(records)

    split = int(len(X_raw) * 0.7)
    X_train_raw, X_val_raw = X_raw[:split], X_raw[split:]
    y_train, y_val = labels[:split], labels[split:]

    # Fit scaler strictly on normal training rows when available
    normal_train = X_train_raw[y_train == 0]
    scaler = StandardScaler()
    scaler.fit(normal_train if len(normal_train) >= 50 else X_train_raw)

    X_train = scaler.transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)

    # ── 1. Isolation Forest + Optuna HPO ─────────────────────────────────────
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "max_samples": trial.suggest_float("max_samples", 0.2, 1.0),
            "contamination": trial.suggest_float("contamination", 0.01, 0.08),
            "random_state": seed,
        }
        clf = IsolationForest(**params).fit(X_train)
        if y_val.sum() > 0:
            preds = (clf.predict(X_val) == -1).astype(int)
            return float(f1_score(y_val, preds, zero_division=0))
        return 0.0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best_if = IsolationForest(**study.best_params, random_state=seed).fit(X_train)

    if_val_scores = -best_if.decision_function(X_val)
    if_val_preds = (best_if.predict(X_val) == -1).astype(int)
    if_f1 = float(f1_score(y_val, if_val_preds, zero_division=0)) if y_val.sum() else 0.0
    if_ap = float(average_precision_score(y_val, if_val_scores)) if y_val.sum() else 0.0

    # ── 2. PyTorch LSTM Autoencoder ──────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train_normal = scaler.transform(normal_train if len(normal_train) >= 50 else X_train_raw).astype(
        np.float32
    )
    train_seqs = create_sequences(X_train_normal, SEQ_LEN)
    val_seqs = create_sequences(X_val, SEQ_LEN)
    val_seq_labels = y_val[SEQ_LEN - 1 :]

    LSTMAutoencoder = _build_lstm_class()
    lstm_model = LSTMAutoencoder(input_dim=X_train.shape[1], hidden_dim=32).to(device)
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
    p95_normal = float(np.percentile(normal_val_mse if len(normal_val_mse) else val_mse, 95))
    # Calibrate so p95 normal MSE maps to ANOMALY_THRESHOLD (0.65)
    lstm_mse_scale = max(p95_normal / -math.log(1.0 - 0.65), 1e-4)
    lstm_ap = (
        float(average_precision_score(val_seq_labels, val_mse))
        if val_seq_labels.sum()
        else 0.0
    )

    # ── 3. Export to ONNX ────────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    initial_type = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
    opset = {"": 15, "ai.onnx.ml": 3}

    scaler_onnx = convert_sklearn(scaler, initial_types=initial_type, target_opset=opset)
    (output_dir / "scaler_v1.onnx").write_bytes(scaler_onnx.SerializeToString())

    if_onnx = convert_sklearn(best_if, initial_types=initial_type, target_opset=opset)
    (output_dir / "isolation_forest_v1.onnx").write_bytes(if_onnx.SerializeToString())

    lstm_cpu = lstm_model.cpu().eval()
    dummy_input = torch.randn(1, SEQ_LEN, X_train.shape[1], dtype=torch.float32)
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
        "lstm_mse_scale": round(lstm_mse_scale, 6),
        "isolation_forest_params": study.best_params,
        "metrics": {
            "isolation_forest_val_f1": round(if_f1, 4),
            "isolation_forest_val_pr_auc": round(if_ap, 4),
            "lstm_val_pr_auc": round(lstm_ap, 4),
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
