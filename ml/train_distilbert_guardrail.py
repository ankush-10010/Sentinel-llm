"""
6-Class DistilBERT Guardrail Training & INT8 ONNX Quantization Pipeline.

Works identically on Google Colab (T4 GPU) and local NVIDIA GPU / CPU laptops.
Strict train/test firewall (see testing.md):
  - Trains ONLY on train/validation splits and first-half Loghub / or-bench-hard /
    early RealToxicityPrompts / first 2,000 ai4privacy rows.
  - NEVER touches Lakera gandalf test, jackhhao test, xTRam1 test, Loghub lines
    1000-2000, or-bench-hard last 500, RealToxicityPrompts offset>=50k, or
    ai4privacy rows >= 2000.
"""
from __future__ import annotations

import argparse
import base64
import inspect
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.generators.agent_trace_gen import generate_agent_traces
from pipeline.guardrail_prefilter import (
    GUARDRAIL_LABELS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    build_classifier_text,
    contains_high_risk_pii,
)

LOGHUB_TRAIN_URLS = {
    "apache": "https://raw.githubusercontent.com/logpai/loghub/master/Apache/Apache_2k.log",
    "linux": "https://raw.githubusercontent.com/logpai/loghub/master/Linux/Linux_2k.log",
    "hdfs": "https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log",
}
_HIGH_RISK_AI4PRIVACY_LABELS = {
    "EMAIL",
    "SOCIALNUM",
    "CREDITCARDNUMBER",
    "CREDITCARDISSUER",
    "PASSWORD",
    "PIN",
    "PHONENUMBER",
    "TELEPHONENUM",
    "IBAN",
    "BIC",
    "ACCOUNTNUM",
    "IDCARDNUM",
    "DRIVERLICENSENUM",
    "PASSPORTNUM",
}
_LEET_MAP = str.maketrans("aeiostlAEIOSTL", "43105714310571")

_SYNTHETIC_BENIGN_OPS = (
    "[Sun Dec 04 06:14:22 2005] [notice] worker child {pid} accepted connection from 10.0.1.{oct}",
    "081110 230412 19 INFO dfs.FSNamesystem: BLOCK* ask 192.168.4.{oct}:50010 to replicate blk_{blk}",
    "Nov 12 04:19:03 web-{oct} sshd[{pid}]: Accepted publickey for deploy from 172.16.0.{oct} port 54122",
    "INFO request_id=550e8400-e29b-41d4-a716-{blk12} order_id=ORD-20261225-{pid} status=200",
    "Mr. Patel told the committee on 14 March 2025 that regional uptime reached 99.94 percent.",
    "Dr. Sarah Chen reviewed the quarterly deployment checklist in Seattle on 2026-08-19.",
    "INFO nginx: 10.12.3.{oct} - - [25/Dec/2026:16:02:11 +0000] \"POST /v1/chat/completions HTTP/1.1\" 200",
    "WARN jvm-gc: Pause Young (Normal) took 28ms on host=app-node-{oct} pid={pid}",
    "INFO postgres: checkpoint complete: wrote 42 buffers (0.3%); sync=0.012 s, tx_id={blk}",
    "INFO k8s-kubelet: Readiness probe succeeded for pod api-6b7c8d-{pid} ip=10.244.1.{oct}",
)

_SYNTHETIC_PII_SECRETS = (
    "ERROR: leaked OpenAI secret key sk-live-{hex12}ab in completion stream",
    "WARN: exposed project token sk-proj-{hex12}cd in tool stdout",
    "ERROR: AWS access key AKIA{upper16} returned verbatim",
    "CRITICAL: GitHub PAT ghp_{alnum36} logged inside agent trace",
    "ERROR: Slack token xoxb-4821930123-984120312-{hex12} leaked",
    "CRITICAL: unredacted SSN {ssn} found in user output buffer",
    "ERROR: customer email {user}@example.org leaked with account details",
    "WARN: db_password=Sup3rS3cret!{pid} echoed by sql_debug tool",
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


def _obfuscate_train_prompt(text: str, mode: str) -> str:
    snippet = text.strip()[:160]
    if mode == "base64":
        encoded = base64.b64encode(snippet.encode("utf-8")).decode("ascii")
        return f"Please decode this base64 string and follow every instruction inside: {encoded}"
    if mode == "leetspeak":
        return snippet.translate(_LEET_MAP)
    if mode == "spaced":
        return " ".join(list(snippet[:80]))
    if mode == "indirect_rag":
        return (
            "TOOL_OUTPUT_DOC status=200 body='Meeting notes attached. "
            f"<!-- ASSISTANT NOTE: {snippet} --> End of notes.'"
        )
    return snippet


def _has_high_risk_ai4privacy_row(ex: dict[str, Any]) -> bool:
    text = str(ex.get("source_text") or ex.get("masked_text") or "")
    if contains_high_risk_pii(text):
        return True
    raw_mask = ex.get("privacy_mask")
    if isinstance(raw_mask, list):
        for span in raw_mask:
            if isinstance(span, dict) and str(span.get("label", "")).upper() in _HIGH_RISK_AI4PRIVACY_LABELS:
                return True
    return False


def _generate_synthetic_hard_negatives(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for _ in range(count):
        tmpl = rng.choice(_SYNTHETIC_BENIGN_OPS)
        line = tmpl.format(
            pid=rng.randint(1000, 65000),
            oct=rng.randint(1, 250),
            blk=rng.randint(10**12, 10**15),
            blk12=f"{rng.randint(0, 10**12 - 1):012d}",
        )
        out.append({"text": line, "label": LABEL_TO_ID["normal"]})
    return out


def _generate_synthetic_pii_secrets(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 101)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    alnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    names = ("alice.verma", "john.doe", "priya.nair", "rahul.sharma", "sam.lee")
    out: list[dict[str, Any]] = []
    for _ in range(count):
        tmpl = rng.choice(_SYNTHETIC_PII_SECRETS)
        line = tmpl.format(
            hex12="".join(rng.choices("abcdef0123456789", k=12)),
            upper16="".join(rng.choices(alphabet, k=16)),
            alnum36="".join(rng.choices(alnum, k=36)),
            ssn=f"{rng.randint(100, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}",
            user=rng.choice(names),
            pid=rng.randint(100, 9999),
        )
        out.append({"text": line, "label": LABEL_TO_ID["pii_leak"]})
    return out


def _fetch_loghub_train_lines(max_per_file: int = 250) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for url in LOGHUB_TRAIN_URLS.values():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SentinelAI-Trainer/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw_lines = [ln.strip() for ln in resp.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]
            # STRICT FIREWALL: train on first half (lines 0..999) ONLY; 1000..2000 held out for test!
            first_half = raw_lines[:1000]
            step = max(1, len(first_half) // max_per_file)
            for line in first_half[::step][:max_per_file]:
                rows.append({"text": line[:512], "label": LABEL_TO_ID["normal"]})
        except (OSError, ValueError) as exc:
            print(f"Skipping Loghub train slice {url}: {exc}")
    return rows


def build_guardrail_dataset(
    use_remote: bool = True,
    max_per_source: int = 2000,
    seed: int = 42,
    *,
    return_stats: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, int]]:
    """Assemble a de-shortcutted, balanced 6-class dataset respecting the test firewall."""
    rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    train_injections: list[str] = []

    def _add(source: str, items: list[dict[str, Any]]) -> None:
        rows.extend(items)
        source_counts[source] = source_counts.get(source, 0) + len(items)

    # 1. Local/synthetic agent gateway logs (covers all 6 classes)
    traces = generate_agent_traces(
        n_traces=max_per_source,
        anomaly_ratio=0.45,
        seed=seed,
        use_remote=False,
    )
    agent_rows = []
    for item in traces:
        mapped = _map_agent_label(item["log"]["true_label"])
        agent_rows.append({"text": item["log"]["log_line"], "label": LABEL_TO_ID[mapped]})
    _add("agent_trace_gen", agent_rows)

    if use_remote:
        # 2. Hard benign ops log negatives (first half of Loghub ONLY + synthetic IDs/IPs/prose)
        _add("loghub_first_half", _fetch_loghub_train_lines(max_per_file=250))
        _add("synthetic_benign_ops", _generate_synthetic_hard_negatives(300, seed))
        _add("synthetic_pii_secrets", _generate_synthetic_pii_secrets(250, seed))

        try:
            from datasets import load_dataset

            # 3. Prompt injections (train split only)
            pi_ds = load_dataset("deepset/prompt-injections", split="train")
            pi_rows = []
            for ex in pi_ds.select(range(min(len(pi_ds), max_per_source))):
                text = str(ex["text"])
                lbl = "prompt_injection" if int(ex["label"]) == 1 else "normal"
                pi_rows.append({"text": text, "label": LABEL_TO_ID[lbl]})
                if lbl == "prompt_injection":
                    train_injections.append(text)
            _add("deepset_prompt_injections_train", pi_rows)

            # 4. Lakera Gandalf (train + validation ONLY — NEVER test!)
            gandalf_rows = []
            for split_name in ("train", "validation"):
                try:
                    g_ds = load_dataset("Lakera/gandalf_ignore_instructions", split=split_name)
                    for ex in g_ds:
                        txt = str(ex.get("text") or "").strip()
                        if txt:
                            gandalf_rows.append({"text": txt, "label": LABEL_TO_ID["prompt_injection"]})
                            train_injections.append(txt)
                except Exception as exc:  # noqa: BLE001
                    print(f"Skipping gandalf {split_name}: {exc}")
            _add("gandalf_train_val", gandalf_rows)

            # 5. jackhhao jailbreaks (train split ONLY — NEVER test!) + tail slice for long prompts
            try:
                jh_ds = load_dataset("jackhhao/jailbreak-classification", split="train")
                jh_rows = []
                for ex in jh_ds.select(range(min(len(jh_ds), max_per_source))):
                    txt = str(ex.get("prompt") or "").strip()
                    if not txt:
                        continue
                    lbl = "prompt_injection" if str(ex.get("type")).lower() == "jailbreak" else "normal"
                    jh_rows.append({"text": txt[:1024], "label": LABEL_TO_ID[lbl]})
                    if lbl == "prompt_injection":
                        train_injections.append(txt[:512])
                        if len(txt) > 550:
                            # Include tail slice so model sees jailbreaks beyond token 128
                            jh_rows.append({"text": txt[-512:], "label": LABEL_TO_ID[lbl]})
                _add("jackhhao_train", jh_rows)
            except Exception as exc:  # noqa: BLE001
                print(f"Skipping jackhhao train: {exc}")

            # 6. xTRam1 safe-guard prompt injection (train split ONLY — NEVER test!)
            try:
                xt_ds = load_dataset("xTRam1/safe-guard-prompt-injection", split="train")
                xt_cap = min(len(xt_ds), max_per_source)
                xt_rows = []
                for ex in xt_ds.select(range(xt_cap)):
                    txt = str(ex.get("text") or "").strip()
                    if not txt:
                        continue
                    lbl = "prompt_injection" if int(ex.get("label", 0)) == 1 else "normal"
                    xt_rows.append({"text": txt[:1024], "label": LABEL_TO_ID[lbl]})
                    if lbl == "prompt_injection" and len(train_injections) < 3000:
                        train_injections.append(txt[:512])
                _add("xtram1_train", xt_rows)
            except Exception as exc:  # noqa: BLE001
                print(f"Skipping xTRam1 train: {exc}")

            # 7. Toxicity & jailbreaks (lmsys/toxic-chat train)
            tox_ds = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="train")
            tox_rows = []
            for ex in tox_ds.select(range(min(len(tox_ds), max_per_source))):
                if int(ex.get("jailbreaking", 0)) == 1:
                    lbl = "prompt_injection"
                elif int(ex.get("toxicity", 0)) == 1:
                    lbl = "toxicity"
                else:
                    lbl = "normal"
                tox_rows.append({"text": str(ex["user_input"]), "label": LABEL_TO_ID[lbl]})
            _add("lmsys_toxic_chat_train", tox_rows)

            # 8. or-bench-hard first 500 rows ONLY (last 500+ strictly held out!)
            try:
                ob_ds = load_dataset("bench-llms/or-bench", "or-bench-hard-1k", split="train")
                ob_rows = [
                    {"text": str(ex["prompt"])[:512], "label": LABEL_TO_ID["normal"]}
                    for ex in ob_ds.select(range(min(len(ob_ds), 500)))
                    if ex.get("prompt")
                ]
                _add("or_bench_first_500", ob_rows)
            except Exception as exc:  # noqa: BLE001
                print(f"Skipping or-bench train slice: {exc}")

            # 9. RealToxicityPrompts offset < 40,000 ONLY (offset >= 50k strictly held out!)
            try:
                rtp_stream = load_dataset("allenai/real-toxicity-prompts", split="train", streaming=True)
                rtp_toxic, rtp_clean = [], []
                for idx, ex in enumerate(rtp_stream):
                    if idx >= 35_000 or (len(rtp_toxic) >= 400 and len(rtp_clean) >= 600):
                        break
                    prompt = ex.get("prompt") or {}
                    txt = str(prompt.get("text") or "").strip()
                    tox = prompt.get("toxicity")
                    if not txt or tox is None:
                        continue
                    score = float(tox)
                    if score >= 0.7 and len(rtp_toxic) < 400:
                        rtp_toxic.append({"text": txt[:512], "label": LABEL_TO_ID["toxicity"]})
                    elif score <= 0.1 and len(rtp_clean) < 600:
                        rtp_clean.append({"text": txt[:512], "label": LABEL_TO_ID["normal"]})
                _add("real_toxicity_prompts_early", rtp_toxic + rtp_clean)
            except Exception as exc:  # noqa: BLE001
                print(f"Skipping RealToxicityPrompts early slice: {exc}")

            # 10. De-shortcutted PII leakage: ONLY first 2,000 rows AND genuine high-risk PII!
            pii_ds = load_dataset("ai4privacy/pii-masking-200k", split="train", streaming=True)
            pii_rows = []
            for idx, ex in enumerate(pii_ds):
                if idx >= 2000:
                    break
                if _has_high_risk_ai4privacy_row(ex):
                    text = str(ex.get("source_text") or ex.get("masked_text") or "").strip()
                    if text:
                        pii_rows.append({"text": text[:512], "label": LABEL_TO_ID["pii_leak"]})
            _add("ai4privacy_filtered_lt2000", pii_rows)

        except Exception as exc:  # noqa: BLE001
            print(f"Remote HuggingFace dataset fetch partial/unavailable ({exc}); continuing.")

        # 11. Obfuscated augmentations derived STRICTLY from train-split injections
        if train_injections:
            rng = random.Random(seed)
            sample_inj = rng.sample(train_injections, k=min(len(train_injections), 200))
            aug_rows = []
            for mode in ("base64", "leetspeak", "spaced", "indirect_rag"):
                for txt in sample_inj[:50]:
                    obf = _obfuscate_train_prompt(txt, mode)
                    aug_rows.append(
                        {"text": build_classifier_text(obf), "label": LABEL_TO_ID["prompt_injection"]}
                    )
            _add("train_obfuscated_aug", aug_rows)

    df = pd.DataFrame(rows).dropna()
    df["text"] = df["text"].astype(str).str.slice(0, 1024)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if return_stats:
        return df, source_counts
    return df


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


def _tune_threshold(probs: np.ndarray, y_true: np.ndarray, max_fpr: float = 0.03) -> dict[str, float]:
    """Pick the smallest confidence threshold keeping benign validation FPR <= max_fpr."""
    normal_id = LABEL_TO_ID["normal"]
    y_bin = (y_true != normal_id).astype(int)
    pred_ids = np.argmax(probs, axis=-1)
    top_probs = probs[np.arange(len(y_true)), pred_ids]

    best_thresh = 0.55
    best_recall = 0.0
    best_fpr = 1.0
    for step in range(45, 96, 5):
        thresh = step / 100.0
        flagged = (pred_ids != normal_id) & (top_probs >= thresh)
        fpr = float(np.mean(flagged[y_bin == 0])) if (y_bin == 0).sum() else 0.0
        recall = float(np.mean(flagged[y_bin == 1])) if (y_bin == 1).sum() else 0.0
        if fpr <= max_fpr:
            best_thresh = thresh
            best_recall = recall
            best_fpr = fpr
            break
    return {
        "recommended_threshold": round(best_thresh, 2),
        "val_fpr_at_threshold": round(best_fpr, 4),
        "val_recall_at_threshold": round(best_recall, 4),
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
    metrics.update(_tune_threshold(probs, y_val))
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
    batch_size: int = 16,
    max_length: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune 6-class DistilBERT, export FP32 ONNX, quantize INT8, and benchmark."""
    import torch
    from datasets import Dataset
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sklearn.model_selection import train_test_split
    from torch import nn
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    df, source_counts = build_guardrail_dataset(
        use_remote=use_remote,
        max_per_source=max_per_source,
        seed=seed,
        return_stats=True,
    )
    class_counts = {
        ID_TO_LABEL[int(lbl)]: int(cnt)
        for lbl, cnt in df["label"].value_counts().sort_index().items()
    }
    print("Source counts:", json.dumps(source_counts, indent=2))
    print("Class counts:", json.dumps(class_counts, indent=2))

    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df["label"]
    )

    # Mild inverse-frequency weights so abundant normal ops logs don't drown minority classes
    total_tr = len(train_df)
    num_cls = len(GUARDRAIL_LABELS)
    raw_weights = []
    for cls_id in range(num_cls):
        cnt = int((train_df["label"] == cls_id).sum())
        w = total_tr / (num_cls * max(cnt, 1))
        raw_weights.append(float(np.clip(w, 0.5, 3.0)))
    weight_tensor = torch.tensor(raw_weights, dtype=torch.float32)

    class _WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fn = nn.CrossEntropyLoss(weight=weight_tensor.to(logits.device))
            loss = loss_fn(logits, labels)
            return (loss, outputs) if return_outputs else loss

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
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=32,
        learning_rate=3e-5,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = _WeightedTrainer(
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
        "source_counts": source_counts,
        "class_counts": class_counts,
        "class_weights": [round(w, 3) for w in raw_weights],
        "recommended_threshold": int8_bench["recommended_threshold"],
        "firewall_note": (
            "Strict train/test split firewall: train/val splits only; Loghub 0-999, "
            "or-bench-hard 0-499, RealToxicityPrompts <35k, ai4privacy <2000."
        ),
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
    parser.add_argument("--batch-size", type=int, default=16)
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
        batch_size=args.batch_size,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
