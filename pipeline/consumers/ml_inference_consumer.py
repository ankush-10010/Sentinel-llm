"""
ML Inference Consumer — Consumer Group 3 of 3 on `raw-metrics`.

Runs feature engineering + ONNX model inference on every metric event.
Implements deterministic A/B routing: Model A (Isolation Forest) vs Model B (LSTM).
Writes scored anomaly events + A/B telemetry to PostgreSQL and caches in Redis.

ONNX models are loaded once at startup — no model loading per event.
"""
import asyncio
import json
import logging
import math
import os
import time
import zlib
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import asyncpg
import numpy as np
import redis.asyncio as aioredis
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

try:
    from pipeline.feature_engineering import (
        FeatureEngineer,
        ScaleInvariantFeatureEngineer,
        ewma_mad_score,
    )
    from pipeline.kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from pipeline.observability import (
        EVENTS_PROCESSED,
        ONNX_INFERENCE_SECONDS,
        start_metrics_server,
    )
    from pipeline.validation import (
        METRICS_NUMERIC_FIELDS,
        decode_json_object,
        emit_to_dlq,
        validate_record,
    )
except ImportError:
    from feature_engineering import (
        FeatureEngineer,
        ScaleInvariantFeatureEngineer,
        ewma_mad_score,
    )
    from kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from observability import (
        EVENTS_PROCESSED,
        ONNX_INFERENCE_SECONDS,
        start_metrics_server,
    )
    from validation import (
        METRICS_NUMERIC_FIELDS,
        decode_json_object,
        emit_to_dlq,
        validate_record,
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] ml-consumer: %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
AB_SPLIT_PERCENT = int(os.getenv("AB_SPLIT_PERCENT", "50"))

MODEL_DIR = Path(__file__).parent.parent / "ml" / "onnx"
ANOMALY_THRESHOLD = 0.65
LSTM_SEQ_LEN = 10
LSTM_MSE_SCALE = float(os.getenv("LSTM_MSE_SCALE", "1.0"))
MAX_SEQUENCE_BUFFERS = 5000
ANOMALY_EVENTS_TOPIC = "anomaly-events"
REDIS_ANOMALY_CHANNEL = "sentinel:anomalies"


def load_onnx_session(model_path: Path):
    """Load ONNX model. Returns None if model not yet trained."""
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 2
        opts.intra_op_num_threads = 2
        return ort.InferenceSession(str(model_path), opts)
    except Exception as exc:  # noqa: BLE001 - onnxruntime errors inherit from Exception directly
        logger.warning(f"Could not load ONNX model {model_path}: {exc}")
        return None


def load_model_metadata(model_dir: Path) -> dict:
    """Load optional calibration metadata (e.g., lstm_mse_scale) from model_dir."""
    meta_path = model_dir / "model_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(f"Could not load model metadata {meta_path}: {exc}")
        return {}


def apply_scaler(scaler_session, features: np.ndarray) -> np.ndarray:
    """Scale raw features using scaler_v1.onnx when available."""
    feat = features.astype(np.float32, copy=False)
    if scaler_session is None:
        return feat
    input_name = scaler_session.get_inputs()[0].name
    scaled = scaler_session.run(None, {input_name: feat})[0]
    return np.asarray(scaled, dtype=np.float32)


def ab_route(service_id: str, split_percent: int = AB_SPLIT_PERCENT) -> str:
    """Deterministic A/B routing using CRC32 (invariant across restarts)."""
    bucket = zlib.crc32(service_id.encode("utf-8")) % 100
    return "model_a" if bucket < split_percent else "model_b"


def resolve_model_version(
    model_variant: str,
    *,
    model_a_version: str,
    model_b_version: str,
    feature_version: str,
) -> str:
    """Return the actual model version that will run (never mislabel v1 LSTM as ewma_mad_v1)."""
    if model_variant == "model_a":
        return model_a_version
    if model_b_version == "ewma_mad_v1" and feature_version != "v2":
        return "lstm_v1"
    return model_b_version


def prepare_model_input(
    input_rank: int,
    features: np.ndarray,
    seq_buffer: deque[np.ndarray],
    seq_len: int = LSTM_SEQ_LEN,
) -> np.ndarray | None:
    """
    Prepare 2D features for IsolationForest or a sliding (1, seq_len, F) window for LSTM.
    Returns None while a 3D sequence buffer is still warming up.
    """
    feat = features.astype(np.float32, copy=False)
    if input_rank == 3:
        seq_buffer.append(feat)
        if len(seq_buffer) < seq_len:
            return None
        return np.concatenate(list(seq_buffer), axis=0)[np.newaxis, :, :]
    return feat


def compute_anomaly_score(
    model_input: np.ndarray,
    outputs: list[np.ndarray],
    mse_scale: float = LSTM_MSE_SCALE,
    if_offset: float = 0.0,
    if_scale: float = 10.0,
    if_bias: float = 0.0,
) -> float:
    """
    Convert raw ONNX outputs into a calibrated [0.0, 1.0] anomaly score.

    - 3D autoencoder output: MSE reconstruction error mapped via 1 - exp(-mse / scale)
    - sklearn IsolationForest (labels + decision scores): calibrated logistic map
      so `decision == if_offset` (normal p1 boundary) maps to ANOMALY_THRESHOLD
    - Single scalar fallback: maps integer labels (-1/1) or clips continuous floats
    """
    primary = np.asarray(outputs[0])

    if model_input.ndim == 3 and primary.shape == model_input.shape:
        mse = float(np.mean((primary - model_input) ** 2))
        scale = max(mse_scale, 1e-6)
        return float(np.clip(1.0 - math.exp(-mse / scale), 0.0, 1.0))

    if len(outputs) >= 2:
        decision = float(np.asarray(outputs[1]).flatten()[0])
        exponent = max(-50.0, min(50.0, (decision - if_offset) * if_scale - if_bias))
        return float(np.clip(1.0 / (1.0 + math.exp(exponent)), 0.0, 1.0))

    if np.issubdtype(primary.dtype, np.integer):
        label = int(primary.flatten()[0])
        return 0.9 if label == -1 else 0.1

    return float(np.clip(primary.flatten()[0], 0.0, 1.0))


def run_inference(
    session,
    features: np.ndarray,
    seq_buffer: deque[np.ndarray],
    scaler_session=None,
    mse_scale: float = LSTM_MSE_SCALE,
    if_offset: float = 0.0,
    if_scale: float = 10.0,
    if_bias: float = 0.0,
) -> tuple[float, float] | None:
    """Run optional ONNX scaler + model inference. Returns (score, latency_ms) or None."""
    t0 = time.perf_counter()
    scaled_features = apply_scaler(scaler_session, features)
    input_meta = session.get_inputs()[0]
    model_input = prepare_model_input(len(input_meta.shape), scaled_features, seq_buffer)
    if model_input is None:
        return None

    outputs = session.run(None, {input_meta.name: model_input})
    latency_ms = (time.perf_counter() - t0) * 1000
    score = compute_anomaly_score(
        model_input,
        outputs,
        mse_scale=mse_scale,
        if_offset=if_offset,
        if_scale=if_scale,
        if_bias=if_bias,
    )
    return score, latency_ms


def _get_seq_buffer(
    buffers: dict[str, deque[np.ndarray]], service_id: str
) -> deque[np.ndarray]:
    if service_id not in buffers:
        if len(buffers) >= MAX_SEQUENCE_BUFFERS:
            oldest_key = next(iter(buffers))
            del buffers[oldest_key]
        buffers[service_id] = deque(maxlen=LSTM_SEQ_LEN)
    return buffers[service_id]


async def run() -> None:
    start_metrics_server(default_port=9102)
    pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=5)
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    metadata = load_model_metadata(MODEL_DIR)
    feature_version = str(metadata.get("feature_version", "v1"))
    win_sec = int(metadata.get("window_seconds", 120 if feature_version == "v2" else 60))
    ewma_scale = float(metadata.get("ewma_mad_scale", 4.0))
    feature_engineer = (
        ScaleInvariantFeatureEngineer(window_seconds=win_sec)
        if feature_version == "v2"
        else FeatureEngineer(window_seconds=win_sec)
    )
    seq_buffers: dict[str, deque[np.ndarray]] = {}

    mse_scale = float(metadata.get("lstm_mse_scale", LSTM_MSE_SCALE))
    if_offset = float(metadata.get("if_decision_offset", 0.0))
    if_scale = float(metadata.get("if_decision_scale", 10.0))
    if_bias = (
        math.log(ANOMALY_THRESHOLD / (1.0 - ANOMALY_THRESHOLD))
        if "if_decision_offset" in metadata
        else 0.0
    )
    configured_model_a = os.getenv("MODEL_A_VERSION", "isolation_forest_v1")
    configured_model_b = os.getenv("MODEL_B_VERSION", "lstm_v1")
    if configured_model_b == "ewma_mad_v1" and feature_version != "v2":
        logger.warning(
            "MODEL_B_VERSION=ewma_mad_v1 requires feature_version=v2 metadata; "
            "falling back to lstm_v1 labels until v2 model_metadata.json is installed."
        )
    logger.info(
        f"Calibration loaded (feature_version={feature_version}, window={win_sec}s): "
        f"ewma_scale={ewma_scale} lstm_mse_scale={mse_scale} "
        f"if_offset={if_offset} if_scale={if_scale} if_bias={if_bias:.3f}"
    )
    scaler_session = load_onnx_session(MODEL_DIR / "scaler_v1.onnx")
    model_a = load_onnx_session(MODEL_DIR / "isolation_forest_v1.onnx")
    model_b = load_onnx_session(MODEL_DIR / "lstm_v1.onnx")

    if model_a is None and model_b is None:
        logger.warning(
            "No ONNX models found in ml/onnx/. "
            "Run Colab notebooks to train and export models. "
            "Consumer running in feature-engineering-only mode."
        )

    ensure_topics(KAFKA_BROKER)
    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "ml-inference-consumer-group",
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
            "metadata.max.age.ms": DEFAULT_CONSUMER_METADATA_MAX_AGE_MS,
        }
    )
    producer = Producer({"bootstrap.servers": KAFKA_BROKER, "acks": "1"})
    consumer.subscribe(["raw-metrics"])
    logger.info("ML inference consumer started")

    try:
        while True:
            msg = await asyncio.to_thread(consumer.poll, 0.5)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.error(f"Kafka error: {msg.error()}")
                continue

            metric, err = decode_json_object(msg.value())
            if err is not None or metric is None:
                emit_to_dlq(
                    producer,
                    source_topic=msg.topic(),
                    raw_value=msg.value(),
                    error=err or "invalid payload",
                )
                continue

            shape_err = validate_record(metric, numeric_fields=METRICS_NUMERIC_FIELDS)
            if shape_err is not None:
                logger.warning(f"Invalid metric shape routed to DLQ: {shape_err}")
                emit_to_dlq(
                    producer, source_topic=msg.topic(), raw_value=msg.value(), error=shape_err
                )
                continue

            service_id = metric["service_id"]

            # Feature engineering and inference run on every tick so short spikes are never skipped
            fv = feature_engineer.update(metric)
            features = fv.to_numpy()
            seq_buf = _get_seq_buffer(seq_buffers, service_id)

            model_variant = ab_route(service_id)
            model_version = resolve_model_version(
                model_variant,
                model_a_version=configured_model_a,
                model_b_version=configured_model_b,
                feature_version=feature_version,
            )

            if model_version == "ewma_mad_v1" and feature_version == "v2":
                t0 = time.perf_counter()
                score = ewma_mad_score(fv, scale=ewma_scale)
                latency_ms = (time.perf_counter() - t0) * 1000.0
            else:
                session = model_a if model_variant == "model_a" else model_b
                if session is None:
                    continue
                inference = run_inference(
                    session,
                    features,
                    seq_buf,
                    scaler_session=scaler_session,
                    mse_scale=mse_scale,
                    if_offset=if_offset,
                    if_scale=if_scale,
                    if_bias=if_bias,
                )
                if inference is None:
                    continue
                score, latency_ms = inference
            EVENTS_PROCESSED.labels(consumer="ml_inference", topic="raw-metrics").inc()
            ONNX_INFERENCE_SECONDS.labels(model_version=model_version).observe(latency_ms / 1000.0)

            await redis.setex(f"last_score:{service_id}", 5, str(score))

            is_anomaly = score >= ANOMALY_THRESHOLD
            ts = datetime.fromtimestamp(metric["timestamp"], tz=UTC)
            details = (
                {
                    "cpu_robust_z": round(fv.cpu_robust_z, 4),
                    "cpu_ewma_residual": round(fv.cpu_ewma_residual, 4),
                    "mem_rel_slope": round(fv.mem_rel_slope, 4),
                    "feature_version": "v2",
                }
                if feature_version == "v2"
                else {
                    "cpu_z_score": fv.cpu_z_score,
                    "memory_trend_slope": fv.memory_trend_slope,
                    "memory_delta_mb": fv.memory_delta_mb,
                }
            )
            should_alert = False
            if is_anomaly:
                cooldown_key = f"alert_cooldown:{service_id}:{model_version}"
                should_alert = bool(await redis.set(cooldown_key, "1", ex=5, nx=True))

            event_id = None
            async with pool.acquire() as conn:
                if should_alert:
                    event_id = await conn.fetchval(
                        """
                        INSERT INTO anomaly_events
                            (service_id, timestamp, event_type, anomaly_score, model_version, details)
                        VALUES ($1, $2, 'metric', $3, $4, $5)
                        RETURNING id
                        """,
                        service_id,
                        ts,
                        score,
                        model_version,
                        json.dumps(details),
                    )

                # Log A/B result for every scored event (both normal and anomalous)
                await conn.execute(
                    """
                    INSERT INTO model_ab_results
                        (service_id, model_version, anomaly_score, is_anomaly, inference_latency_ms)
                    VALUES ($1, $2, $3, $4, $5)
                    """,
                    service_id,
                    model_version,
                    score,
                    is_anomaly,
                    latency_ms,
                )

            if should_alert:
                alert_payload = {
                    "id": event_id,
                    "service_id": service_id,
                    "timestamp": ts.isoformat(),
                    "event_type": "metric",
                    "anomaly_score": round(float(score), 4),
                    "model_version": model_version,
                    "details": details,
                }
                try:
                    producer.produce(
                        topic=ANOMALY_EVENTS_TOPIC,
                        key=str(service_id),
                        value=json.dumps(alert_payload),
                    )
                    producer.poll(0)
                except (KafkaException, BufferError) as exc:
                    logger.warning(f"Failed producing anomaly-events to Kafka: {exc}")
                await redis.publish(REDIS_ANOMALY_CHANNEL, json.dumps(alert_payload))
                logger.warning(
                    f"ANOMALY [{service_id}] score={score:.3f} "
                    f"model={model_version} latency={latency_ms:.1f}ms"
                )

    except asyncio.CancelledError:
        logger.info("ML inference consumer shutting down …")
    finally:
        producer.flush(2.0)
        consumer.close()
        await pool.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(run())
