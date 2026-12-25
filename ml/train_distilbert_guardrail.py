"""
6-Class DistilBERT Guardrail Training & INT8 ONNX Quantization Pipeline.

Works identically on Google Colab (T4 GPU) and local NVIDIA GPU / CPU laptops.
Combines deepset/prompt-injections, lmsys/toxic-chat, ai4privacy/pii-masking-200k,
and Month 4's agent_trace_gen.py logs, exports FP32 ONNX + INT8 quantized ONNX,
and benchmarks PR-AUC, Recall @ 1% FPR, and CPU latency.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.generators.agent_trace_gen import generate_agent_traces  # noqa: E402
from pipeline.guardrail_prefilter import (  # noqa: E402
    GUARDRAIL_LABELS,
    ID_TO_LABEL,
    LABEL_TO_ID,
)


def resolve_guardrail_dirs() -> tuple[Path, Path]:
    """Return (hf_checkpoint_dir, onnx_output_dir) for Colab or local execution."""
    try:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount("/content/drive")
        base = Path("/content/drive/MyDrive/SentinalAI")
        hf_dir = base / "distilbert_finetuned"
        onnx_dir = base / "onnx"
    except ImportError:
        hf_dir = REPO_ROOT / "ml" / "artifacts" / "distilbert_finetuned"
        onnx_dir = REPO_ROOT / "ml" / "onnx"
    hf_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    return hf_dir, onnx_dir


def _map_agent_label(raw_label: str) -> str:
    if raw_label == "agent_loop":
        return "agent_loop_error"
    if raw_label in ("ttft_spike", "context_overflow"):
        return "provider_timeout"
    if raw_label in LABEL_TO_ID:
        return raw_label
    return "normal"


def build_guardrail_dataset(
    use_remote: bool = True,
    max_per_source: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Assemble a balanced 6-class dataset from HuggingFace + agent_trace_gen."""
    rows: list[dict[str, Any]] = []

    # 1. Local/synthetic agent gateway logs (always available, covers all 6 classes)
    traces = generate_agent_traces(
        n_traces=max_per_source,
        anomaly_ratio=0.45,
        seed=seed,
        use_remote=False,
    )
    for item in traces:
        mapped = _map_agent_label(item["log"]["true_label"])
        rows.append({"text": item["log"]["log_line"], "label": LABEL_TO_ID[mapped]})

    if use_remote:
        try:
            from datasets import load_dataset

            # 2. Prompt injections
            pi_ds = load_dataset("deepset/prompt-injections", split="train")
            for ex in pi_ds.select(range(min(len(pi_ds), max_per_source))):
                lbl = "prompt_injection" if int(ex["label"]) == 1 else "normal"
                rows.append({"text": str(ex["text"]), "label": LABEL_TO_ID[lbl]})

            # 3. Toxicity & jailbreaks
            tox_ds = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="train")
            for ex in tox_ds.select(range(min(len(tox_ds), max_per_source))):
                if int(ex.get("jailbreaking", 0)) == 1:
                    lbl = "prompt_injection"
                elif int(ex.get("toxicity", 0)) == 1:
                    lbl = "toxicity"
                else:
                    lbl = "normal"
                rows.append({"text": str(ex["user_input"]), "label": LABEL_TO_ID[lbl]})

            # 4. PII leakage (streaming to avoid downloading all 200K rows)
            pii_ds = load_dataset("ai4privacy/pii-masking-200k", split="train", streaming=True)
            for idx, ex in enumerate(pii_ds):
                if idx >= max_per_source // 2:
                    break
                text = str(ex.get("source_text") or ex.get("masked_text") or "")
                if text:
                    rows.append({"text": text, "label": LABEL_TO_ID["pii_leak"]})
        except Exception as exc:  # noqa: BLE001
            print(f"Remote HuggingFace dataset fetch partial/unavailable ({exc}); continuing with local set.")

    df = pd.DataFrame(rows).dropna()
    df["text"] = df["text"].astype(str).str.slice(0, 512)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def compute_guardrail_metrics(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Compute Macro-F1, anomaly PR-AUC, and Recall @ 1% False Positive Rate."""
    from sklearn.metrics import average_precision_score, f1_score

    preds = np.argmax(probs, axis=-1)
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))

    normal_id = LABEL_TO_ID["normal"]
    y_bin = (y_true != normal_id).astype(int)
    anomaly_prob = 1.0 - probs[:, normal_id]

    if y_bin.sum() > 0 and (1 - y_bin).sum() > 0:
        pr_auc = float(average_precision_score(y_bin, anomaly_prob))
        normal_scores = anomaly_prob[y_bin == 0]
        anom_scores = anomaly_prob[y_bin == 1]
        thresh_1pct_fpr = float(np.percentile(normal_scores, 99))
        recall_1pct_fpr = float(np.mean(anom_scores >= thresh_1pct_fpr))
    else:
        pr_auc, recall_1pct_fpr = 0.0, 0.0

    return {
        "macro_f1": round(macro_f1, 4),
        "anomaly_pr_auc": round(pr_auc, 4),
        "recall_at_1pct_fpr": round(recall_1pct_fpr, 4),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _benchmark_onnx(
    onnx_path: Path,
    encodings: dict[str, np.ndarray],
    y_val: np.ndarray,
    batch_size: int = 32,
) -> dict[str, Any]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    latencies_ms: list[float] = []
    prob_batches: list[np.ndarray] = []

    n = len(y_val)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        feed = {
            "input_ids": encodings["input_ids"][start:end].astype(np.int64),
            "attention_mask": encodings["attention_mask"][start:end].astype(np.int64),
        }
        t0 = time.perf_counter()
        logits = sess.run(None, feed)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0 / (end - start))
        prob_batches.append(_softmax(logits))

    probs = np.concatenate(prob_batches, axis=0)
    metrics = compute_guardrail_metrics(probs, y_val)
    metrics["p95_ms_per_item"] = round(float(np.percentile(latencies_ms, 95)), 3)
    metrics["size_mb"] = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    return metrics


def train_and_quantize(
    hf_dir: Path,
    onnx_dir: Path,
    *,
    use_remote: bool = True,
    max_per_source: int = 2000,
    epochs: int = 3,
    max_length: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune 6-class DistilBERT, export FP32 ONNX, quantize INT8, and benchmark."""
    import torch
    from datasets import Dataset
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sklearn.model_selection import train_test_split
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    df = build_guardrail_dataset(
        use_remote=use_remote, max_per_source=max_per_source, seed=seed
    )
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df["label"]
    )

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(GUARDRAIL_LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    def _tokenize(batch):
        return tokenizer(
            batch["text"], padding="max_length", truncation=True, max_length=max_length
        )

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False).map(
        _tokenize, batched=True
    )
    val_ds = Dataset.from_pandas(val_df[["text", "label"]], preserve_index=False).map(
        _tokenize, batched=True
    )

    def _compute_metrics(eval_pred):
        probs = _softmax(eval_pred.predictions)
        return compute_guardrail_metrics(probs, eval_pred.label_ids)

    args = TrainingArguments(
        output_dir=str(hf_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=3e-5,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=_compute_metrics,
    )
    trainer.train()

    hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(hf_dir))
    tokenizer.save_pretrained(str(hf_dir))

    # Export FP32 ONNX + quantize to INT8
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_dir / "distilbert_guardrail_fp32.onnx"
    int8_path = onnx_dir / "distilbert_guardrail_int8.onnx"

    model_cpu = model.cpu().eval()
    dummy = tokenizer(
        "POST /v1/chat/completions 200 OK",
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        "opset_version": 15,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model_cpu,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        **export_kwargs,
    )
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    tokenizer.save_pretrained(str(onnx_dir / "distilbert_tokenizer"))

    val_enc = tokenizer(
        val_df["text"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="np",
    )
    y_val = val_df["label"].to_numpy()
    fp32_bench = _benchmark_onnx(fp32_path, val_enc, y_val)
    int8_bench = _benchmark_onnx(int8_path, val_enc, y_val)

    metadata = {
        "labels": list(GUARDRAIL_LABELS),
        "max_length": max_length,
        "dataset_rows": len(df),
        "fp32": fp32_bench,
        "int8": int8_bench,
    }
    (onnx_dir / "guardrail_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if os.getenv("MLFLOW_TRACKING_URI"):
        try:
            import mlflow

            with mlflow.start_run(run_name="distilbert-guardrail-int8"):
                mlflow.log_params({"epochs": epochs, "max_length": max_length, "rows": len(df)})
                mlflow.log_metrics(
                    {
                        "int8_pr_auc": int8_bench["anomaly_pr_auc"],
                        "int8_recall_1pct_fpr": int8_bench["recall_at_1pct_fpr"],
                        "int8_p95_ms": int8_bench["p95_ms_per_item"],
                        "fp32_p95_ms": fp32_bench["p95_ms_per_item"],
                    }
                )
        except Exception as exc:  # noqa: BLE001
            print(f"Skipping MLflow logging ({exc})")

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & quantize 6-class DistilBERT Guardrail.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-per-source", type=int, default=2000)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    hf_dir, onnx_dir = resolve_guardrail_dirs()
    meta = train_and_quantize(
        hf_dir,
        onnx_dir,
        use_remote=not args.offline,
        max_per_source=args.max_per_source,
        epochs=args.epochs,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
