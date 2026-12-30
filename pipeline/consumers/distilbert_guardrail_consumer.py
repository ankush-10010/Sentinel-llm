"""
DistilBERT Guardrail Consumer — watches `raw-logs` and `llm-telemetry` in real time.

Two-stage cascade:
  1. Sub-millisecond regex/allowlist pre-filter (`prefilter_log`) resolves obvious
     PII/injection signatures and benign health/cache noise immediately.
  2. Ambiguous logs are micro-batched (`batch_size=16`, `max_wait=20ms`) and scored
     by `distilbert_guardrail_int8.onnx` on CPU/GPU via ONNX Runtime.

Flagged events are persisted to PostgreSQL (`guardrail_events`), emitted to Kafka
(`guardrail-events`), and broadcast via Redis Pub/Sub (`sentinel:guardrails`).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import asyncpg
import numpy as np
import redis.asyncio as aioredis
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

try:
    from pipeline.guardrail_prefilter import (
        ID_TO_LABEL,
        LABEL_TO_ID,
        build_classifier_text,
        prefilter_log,
    )
    from pipeline.kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from pipeline.observability import (
        EVENTS_PROCESSED,
        GUARDRAIL_FLAGS,
        ONNX_INFERENCE_SECONDS,
        extract_trace_id_from_kafka_headers,
        kafka_headers_for_trace,
        start_metrics_server,
    )
    from pipeline.validation import decode_json_object, emit_to_dlq, validate_record
except ImportError:
    from guardrail_prefilter import (
        ID_TO_LABEL,
        LABEL_TO_ID,
        build_classifier_text,
        prefilter_log,
    )
    from kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from observability import (
        EVENTS_PROCESSED,
        GUARDRAIL_FLAGS,
        ONNX_INFERENCE_SECONDS,
        extract_trace_id_from_kafka_headers,
        kafka_headers_for_trace,
        start_metrics_server,
    )
    from validation import decode_json_object, emit_to_dlq, validate_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] guardrail-consumer: %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
MODEL_DIR = Path(__file__).resolve().parent.parent / "ml" / "onnx"
GUARDRAIL_THRESHOLD = float(os.getenv("GUARDRAIL_THRESHOLD", "0.55"))
BATCH_SIZE = int(os.getenv("GUARDRAIL_BATCH_SIZE", "16"))
BATCH_MAX_WAIT_SEC = float(os.getenv("GUARDRAIL_BATCH_WAIT_MS", "20")) / 1000.0
MAX_LENGTH = int(os.getenv("GUARDRAIL_MAX_LENGTH", "128"))
CHUNK_STRIDE = int(os.getenv("GUARDRAIL_CHUNK_STRIDE", "96"))
MAX_CHUNKS = int(os.getenv("GUARDRAIL_MAX_CHUNKS", "4"))

GUARDRAIL_EVENTS_TOPIC = "guardrail-events"
REDIS_GUARDRAIL_CHANNEL = "sentinel:guardrails"
ASSISTANT_OUTPUT_LABELS = frozenset({"pii_leak", "toxicity"})


def should_emit_for_role(record: dict[str, Any], label: str) -> bool:
    """Assistant replies are scanned for output risks (PII/toxicity), not user prompt injections."""
    if str(record.get("role") or "").lower() == "assistant":
        return label in ASSISTANT_OUTPUT_LABELS
    return True

_WORDPIECE_SPLIT_RE = re.compile(r"\w+|[^\w\s]")


class GuardrailTokenizer:
    """Lightweight WordPiece tokenizer using `tokenizers` or pure-Python `vocab.txt`."""

    def __init__(self, tokenizer_dir: Path, max_length: int = MAX_LENGTH) -> None:
        self.max_length = max_length
        self._fast_tok = None
        self._vocab: dict[str, int] | None = None

        json_path = tokenizer_dir / "tokenizer.json"
        vocab_path = tokenizer_dir / "vocab.txt"
        if json_path.exists():
            try:
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(json_path))
                tok.enable_truncation(max_length=max_length)
                tok.enable_padding(length=max_length, pad_id=0, pad_token="[PAD]")
                self._fast_tok = tok
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Fast tokenizers load failed ({exc}); falling back to vocab.txt")

        if vocab_path.exists():
            tokens = vocab_path.read_text(encoding="utf-8").splitlines()
            self._vocab = {tok: idx for idx, tok in enumerate(tokens)}

    @property
    def ready(self) -> bool:
        return self._fast_tok is not None or self._vocab is not None

    def encode_batch(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Tokenize a list of texts into padded int64 `input_ids` and `attention_mask`."""
        if self._fast_tok is not None:
            encodings = self._fast_tok.encode_batch(texts)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)
            return {"input_ids": input_ids, "attention_mask": attention_mask}

        if self._vocab is None:
            raise RuntimeError("Tokenizer vocabulary not loaded")

        cls_id = self._vocab.get("[CLS]", 101)
        sep_id = self._vocab.get("[SEP]", 102)
        unk_id = self._vocab.get("[UNK]", 100)
        pad_id = self._vocab.get("[PAD]", 0)

        batch_ids = np.full((len(texts), self.max_length), pad_id, dtype=np.int64)
        batch_mask = np.zeros((len(texts), self.max_length), dtype=np.int64)

        for row_idx, text in enumerate(texts):
            ids = [cls_id]
            for word in _WORDPIECE_SPLIT_RE.findall(text.lower()):
                sub_ids = self._wordpiece_tokenize(word, unk_id)
                if len(ids) + len(sub_ids) >= self.max_length:
                    break
                ids.extend(sub_ids)
            ids.append(sep_id)
            length = min(len(ids), self.max_length)
            batch_ids[row_idx, :length] = ids[:length]
            batch_mask[row_idx, :length] = 1

        return {"input_ids": batch_ids, "attention_mask": batch_mask}

    def _encode_inner_ids(self, text: str) -> list[int]:
        """Encode text into unpadded, untruncated inner token IDs (excluding [CLS]/[SEP])."""
        if self._fast_tok is not None:
            enc = self._fast_tok.encode(text, add_special_tokens=False)
            return list(enc.ids)

        if self._vocab is None:
            raise RuntimeError("Tokenizer vocabulary not loaded")

        unk_id = self._vocab.get("[UNK]", 100)
        ids: list[int] = []
        for word in _WORDPIECE_SPLIT_RE.findall(text.lower()):
            ids.extend(self._wordpiece_tokenize(word, unk_id))
        return ids

    def encode_chunks(
        self,
        text: str,
        *,
        stride: int = CHUNK_STRIDE,
        max_chunks: int = MAX_CHUNKS,
    ) -> dict[str, np.ndarray]:
        """
        Split long text into overlapping windows of `max_length` tokens (with [CLS]/[SEP]).

        Guarantees at least 1 chunk and caps at `max_chunks` for bounded CPU latency.
        """
        if self._fast_tok is not None:
            cls_id = self._fast_tok.token_to_id("[CLS]")
            sep_id = self._fast_tok.token_to_id("[SEP]")
            pad_id = self._fast_tok.token_to_id("[PAD]")
            cls_id = 101 if cls_id is None else cls_id
            sep_id = 102 if sep_id is None else sep_id
            pad_id = 0 if pad_id is None else pad_id
        else:
            if self._vocab is None:
                raise RuntimeError("Tokenizer vocabulary not loaded")
            cls_id = self._vocab.get("[CLS]", 101)
            sep_id = self._vocab.get("[SEP]", 102)
            pad_id = self._vocab.get("[PAD]", 0)

        inner_cap = max(self.max_length - 2, 1)
        step = max(min(stride, inner_cap), 1)
        raw_ids = self._encode_inner_ids(text)

        windows: list[list[int]] = []
        if not raw_ids:
            windows.append([])
        else:
            for start in range(0, len(raw_ids), step):
                windows.append(raw_ids[start : start + inner_cap])
                if len(windows) >= max_chunks or start + inner_cap >= len(raw_ids):
                    break

        batch_ids = np.full((len(windows), self.max_length), pad_id, dtype=np.int64)
        batch_mask = np.zeros((len(windows), self.max_length), dtype=np.int64)
        for row_idx, piece in enumerate(windows):
            seq = [cls_id, *piece, sep_id][: self.max_length]
            batch_ids[row_idx, : len(seq)] = seq
            batch_mask[row_idx, : len(seq)] = 1
        return {"input_ids": batch_ids, "attention_mask": batch_mask}

    def _wordpiece_tokenize(self, word: str, unk_id: int) -> list[int]:
        assert self._vocab is not None
        if word in self._vocab:
            return [self._vocab[word]]
        output: list[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            match_id: int | None = None
            while start < end:
                piece = word[start:end] if start == 0 else f"##{word[start:end]}"
                if piece in self._vocab:
                    match_id = self._vocab[piece]
                    break
                end -= 1
            if match_id is None:
                return [unk_id]
            output.append(match_id)
            start = end
        return output


def load_guardrail_artifacts(model_dir: Path = MODEL_DIR) -> tuple[Any, GuardrailTokenizer | None]:
    """Load `distilbert_guardrail_int8.onnx` and `distilbert_tokenizer/` when available."""
    onnx_path = model_dir / "distilbert_guardrail_int8.onnx"
    tok_dir = model_dir / "distilbert_tokenizer"

    tokenizer = GuardrailTokenizer(tok_dir, max_length=MAX_LENGTH)
    if not onnx_path.exists() or not tokenizer.ready:
        logger.warning(
            f"Guardrail ONNX/tokenizer not found in {model_dir}; "
            "running regex pre-filter stage only until trained artifacts are placed."
        )
        return None, None

    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 2
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(onnx_path), opts, providers=["CPUExecutionProvider"]
        )
        logger.info(f"Loaded DistilBERT INT8 ONNX guardrail from {onnx_path}")
        return session, tokenizer
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Failed loading DistilBERT ONNX ({exc}); pre-filter only mode")
        return None, None


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def extract_guardrail_text(topic: str, record: dict[str, Any]) -> str:
    """Build normalized text input from a `raw-logs` or `llm-telemetry` payload."""
    log_line = record.get("log_line")
    if isinstance(log_line, str) and log_line.strip():
        return log_line.strip()
    if topic == "llm-telemetry" or "ttft_ms" in record:
        return (
            f"endpoint={record.get('endpoint', '/v1/chat/completions')} "
            f"model={record.get('model_name', 'unknown')} "
            f"status={record.get('status', 'ok')} "
            f"ttft_ms={record.get('ttft_ms', 0)} "
            f"loop_depth={record.get('loop_depth', 0)} "
            f"context_fill_pct={record.get('context_fill_pct', 0)}"
        )
    return ""


def infer_guardrail_batch(
    session: Any,
    tokenizer: GuardrailTokenizer,
    texts: list[str],
    *,
    use_chunking: bool = True,
    stride: int = CHUNK_STRIDE,
    max_chunks: int = MAX_CHUNKS,
) -> list[tuple[str, float]]:
    """
    Run batched INT8 DistilBERT ONNX inference and return `(label, confidence)` pairs.

    When `use_chunking=True`, long inputs are split into overlapping sliding windows
    and aggregated by choosing the chunk with the highest non-normal anomaly probability.
    """
    if not texts:
        return []
    if not use_chunking:
        enc = tokenizer.encode_batch(texts)
        logits = session.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64, copy=False),
                "attention_mask": enc["attention_mask"].astype(np.int64, copy=False),
            },
        )[0]
        probs = _softmax(np.asarray(logits, dtype=np.float32))
        pred_ids = np.argmax(probs, axis=-1)
        return [
            (ID_TO_LABEL.get(int(pred_id), "normal"), float(probs[idx, int(pred_id)]))
            for idx, pred_id in enumerate(pred_ids)
        ]

    chunk_ids_list: list[np.ndarray] = []
    chunk_mask_list: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for text in texts:
        chunk_enc = tokenizer.encode_chunks(text, stride=stride, max_chunks=max_chunks)
        count = int(chunk_enc["input_ids"].shape[0])
        chunk_ids_list.append(chunk_enc["input_ids"])
        chunk_mask_list.append(chunk_enc["attention_mask"])
        spans.append((cursor, cursor + count))
        cursor += count

    all_ids = np.concatenate(chunk_ids_list, axis=0).astype(np.int64, copy=False)
    all_mask = np.concatenate(chunk_mask_list, axis=0).astype(np.int64, copy=False)
    logits = session.run(
        None,
        {"input_ids": all_ids, "attention_mask": all_mask},
    )[0]
    probs = _softmax(np.asarray(logits, dtype=np.float32))
    normal_id = LABEL_TO_ID["normal"]

    results: list[tuple[str, float]] = []
    for start, end in spans:
        item_probs = probs[start:end]
        anom_scores = 1.0 - item_probs[:, normal_id]
        best_chunk = int(np.argmax(anom_scores))
        chosen = item_probs[best_chunk]
        pred_id = int(np.argmax(chosen))
        results.append((ID_TO_LABEL.get(pred_id, "normal"), float(chosen[pred_id])))
    return results


async def ensure_tables(pool: asyncpg.Pool) -> None:
    """Ensure `guardrail_events` exists even when consumer boots before API."""
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS guardrail_events (
                id              BIGSERIAL    PRIMARY KEY,
                service_id      VARCHAR(64)  NOT NULL,
                tenant_id       VARCHAR(64),
                trace_id        VARCHAR(64),
                timestamp       TIMESTAMPTZ  NOT NULL,
                label           VARCHAR(32)  NOT NULL,
                confidence      FLOAT        NOT NULL,
                stage           VARCHAR(32)  NOT NULL,
                reason          VARCHAR(128) NOT NULL,
                model_version   VARCHAR(64)  NOT NULL,
                log_excerpt     TEXT         NOT NULL,
                acknowledged    BOOLEAN      DEFAULT FALSE,
                acknowledged_at TIMESTAMPTZ
            );

            CREATE INDEX IF NOT EXISTS idx_guardrails_svc_ts
                ON guardrail_events (service_id, timestamp DESC);
            """
        )


async def emit_guardrail_alert(
    pool: asyncpg.Pool,
    redis: aioredis.Redis | None,
    producer: Producer | None,
    alert: dict[str, Any],
) -> dict[str, Any]:
    """Persist guardrail detection, produce to Kafka `guardrail-events`, and publish to Redis."""
    ts = datetime.fromtimestamp(float(alert["timestamp"]), tz=UTC)
    async with pool.acquire() as conn:
        row_id = await conn.fetchval(
            """
            INSERT INTO guardrail_events
                (service_id, tenant_id, trace_id, timestamp, label, confidence,
                 stage, reason, model_version, log_excerpt)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            RETURNING id
            """,
            alert["service_id"],
            alert.get("tenant_id"),
            alert.get("trace_id"),
            ts,
            alert["label"],
            float(alert["confidence"]),
            alert["stage"],
            alert["reason"],
            alert["model_version"],
            alert["log_excerpt"][:500],
        )

    payload = {
        "id": row_id,
        "event_type": "guardrail",
        "service_id": alert["service_id"],
        "tenant_id": alert.get("tenant_id"),
        "trace_id": alert.get("trace_id"),
        "timestamp": ts.isoformat(),
        "label": alert["label"],
        "anomaly_score": round(float(alert["confidence"]), 4),
        "confidence": round(float(alert["confidence"]), 4),
        "stage": alert["stage"],
        "model_version": alert["model_version"],
        "details": {
            "label": alert["label"],
            "reason": alert["reason"],
            "stage": alert["stage"],
            "excerpt": alert["log_excerpt"][:240],
        },
    }

    if producer is not None:
        try:
            producer.produce(
                topic=GUARDRAIL_EVENTS_TOPIC,
                key=str(alert["service_id"]),
                value=json.dumps(payload),
                headers=kafka_headers_for_trace(alert.get("trace_id")),
            )
            producer.poll(0)
        except (KafkaException, BufferError) as exc:
            logger.warning(f"Failed producing guardrail-events to Kafka: {exc}")

    GUARDRAIL_FLAGS.labels(label=alert["label"], stage=alert["stage"]).inc()

    if redis is not None:
        await redis.publish(REDIS_GUARDRAIL_CHANNEL, json.dumps(payload))

    logger.warning(
        f"GUARDRAIL [{alert['service_id']}] label={alert['label']} "
        f"conf={alert['confidence']:.2f} stage={alert['stage']}"
    )
    return payload


async def process_batch(
    batch: list[tuple[str, dict[str, Any]]],
    *,
    session: Any,
    tokenizer: GuardrailTokenizer | None,
    pool: asyncpg.Pool,
    redis: aioredis.Redis | None,
    producer: Producer | None,
    threshold: float = GUARDRAIL_THRESHOLD,
) -> list[dict[str, Any]]:
    """Run two-stage guardrail cascade on a batch of `(topic, record)` messages."""
    alerts: list[dict[str, Any]] = []
    escalate_items: list[tuple[dict[str, Any], str, str]] = []

    for topic, record in batch:
        text = extract_guardrail_text(topic, record)
        if not text:
            continue
        pre = prefilter_log(text)
        if pre.decision == "allow":
            continue
        if pre.decision == "flag" and pre.label is not None:
            if not should_emit_for_role(record, pre.label):
                continue
            alerts.append(
                {
                    "service_id": record.get("service_id", "unknown"),
                    "tenant_id": record.get("tenant_id"),
                    "trace_id": record.get("trace_id"),
                    "timestamp": record.get("timestamp", time.time()),
                    "label": pre.label,
                    "confidence": pre.confidence,
                    "stage": "prefilter",
                    "reason": pre.reason,
                    "model_version": "prefilter_v1",
                    "log_excerpt": text,
                }
            )
        else:
            escalate_items.append((record, text, build_classifier_text(text) or text))

    if escalate_items and session is not None and tokenizer is not None:
        model_texts = [clf_text for _, _, clf_text in escalate_items]
        t0 = time.perf_counter()
        preds = await asyncio.to_thread(infer_guardrail_batch, session, tokenizer, model_texts)
        ONNX_INFERENCE_SECONDS.labels(model_version="distilbert_guardrail_int8").observe(
            (time.perf_counter() - t0) / max(len(model_texts), 1)
        )
        for (record, orig_text, _), (label, confidence) in zip(escalate_items, preds, strict=True):
            if label != "normal" and confidence >= threshold and should_emit_for_role(record, label):
                alerts.append(
                    {
                        "service_id": record.get("service_id", "unknown"),
                        "tenant_id": record.get("tenant_id"),
                        "trace_id": record.get("trace_id"),
                        "timestamp": record.get("timestamp", time.time()),
                        "label": label,
                        "confidence": confidence,
                        "stage": "distilbert_int8",
                        "reason": "distilbert_classification",
                        "model_version": "distilbert_guardrail_int8",
                        "log_excerpt": orig_text,
                    }
                )

    emitted: list[dict[str, Any]] = []
    for alert in alerts:
        emitted.append(await emit_guardrail_alert(pool, redis, producer, alert))
    return emitted


async def run() -> None:
    start_metrics_server(default_port=9103)
    pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=5)
    await ensure_tables(pool)
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    session, tokenizer = load_guardrail_artifacts(MODEL_DIR)

    ensure_topics(KAFKA_BROKER)
    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "distilbert-guardrail-group",
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
            "metadata.max.age.ms": DEFAULT_CONSUMER_METADATA_MAX_AGE_MS,
        }
    )
    producer = Producer({"bootstrap.servers": KAFKA_BROKER, "acks": "1"})
    consumer.subscribe(["raw-logs", "llm-telemetry"])
    logger.info("DistilBERT guardrail consumer online — subscribed to raw-logs & llm-telemetry")

    batch: list[tuple[str, dict[str, Any]]] = []
    batch_start = time.monotonic()

    try:
        while True:
            msg = await asyncio.to_thread(consumer.poll, 0.02)
            if msg is not None:
                if msg.error():
                    if msg.error().code() != KafkaError._PARTITION_EOF:
                        logger.error(f"Kafka error: {msg.error()}")
                else:
                    record, err = decode_json_object(msg.value())
                    if err is not None or record is None:
                        emit_to_dlq(
                            producer,
                            source_topic=msg.topic(),
                            raw_value=msg.value(),
                            error=err or "invalid payload",
                        )
                    else:
                        shape_err = validate_record(record, require_timestamp=False)
                        if shape_err is not None:
                            logger.warning(
                                f"Invalid guardrail record shape on {msg.topic()}: {shape_err}"
                            )
                            emit_to_dlq(
                                producer,
                                source_topic=msg.topic(),
                                raw_value=msg.value(),
                                error=shape_err,
                            )
                        else:
                            if not record.get("trace_id"):
                                hdr_tid = extract_trace_id_from_kafka_headers(msg.headers())
                                if hdr_tid:
                                    record["trace_id"] = hdr_tid
                            EVENTS_PROCESSED.labels(
                                consumer="distilbert_guardrail", topic=msg.topic()
                            ).inc()
                            batch.append((msg.topic(), record))

            elapsed = time.monotonic() - batch_start
            if batch and (len(batch) >= BATCH_SIZE or elapsed >= BATCH_MAX_WAIT_SEC):
                await process_batch(
                    batch,
                    session=session,
                    tokenizer=tokenizer,
                    pool=pool,
                    redis=redis,
                    producer=producer,
                )
                batch.clear()
                batch_start = time.monotonic()
            elif not batch:
                batch_start = time.monotonic()
    except asyncio.CancelledError:
        logger.info("DistilBERT guardrail consumer shutting down …")
    finally:
        if batch:
            await process_batch(
                batch,
                session=session,
                tokenizer=tokenizer,
                pool=pool,
                redis=redis,
                producer=producer,
            )
        producer.flush(2.0)
        consumer.close()
        await pool.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(run())
