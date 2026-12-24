"""
ML Inference Consumer — Consumer Group 3 of 3 on `raw-metrics`.

Runs feature engineering + ONNX model inference on every metric event.
Implements A/B routing: Model A (Isolation Forest) vs Model B (LSTM).
Writes scored anomaly events to PostgreSQL + caches in Redis.

ONNX models are loaded once at startup — no model loading per event.
"""
import asyncio
import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import asyncpg
import numpy as np
import redis.asyncio as aioredis
from confluent_kafka import Consumer, KafkaError
from feature_engineering import FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] ml-consumer: %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
AB_SPLIT_PERCENT = int(os.getenv("AB_SPLIT_PERCENT", "50"))

MODEL_DIR = Path(__file__).parent.parent / "ml" / "onnx"
ANOMALY_THRESHOLD = 0.65   # scores above this → anomaly event written to DB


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


def ab_route(service_id: str) -> str:
    """Deterministic A/B routing by service_id hash."""
    return "model_a" if hash(service_id) % 100 < AB_SPLIT_PERCENT else "model_b"


def run_inference(session, features: np.ndarray) -> tuple[float, float]:
    """Run ONNX inference. Returns (score, latency_ms)."""
    t0 = time.perf_counter()
    input_name = session.get_inputs()[0].name
    
    # Ensure float32 (ONNX models strictly require this)
    if features.dtype != np.float32:
        features = features.astype(np.float32)

    # If the model is an LSTM, it expects a 3D input (batch, seq_len, features)
    input_shape = session.get_inputs()[0].shape
    if len(input_shape) == 3 and len(features.shape) == 2:
        # ONNX requires seq_len = 10 as per the model's static graph
        # Since we only have 1 event, we repeat it 10 times to satisfy the LSTM shape
        features = np.expand_dims(features, axis=1)
        features = np.repeat(features, 10, axis=1)

    result = session.run(None, {input_name: features})
    latency_ms = (time.perf_counter() - t0) * 1000

    # Output: [[score]] for regression models, or decision function value
    score = float(np.clip(result[0].flatten()[0], 0.0, 1.0))
    return score, latency_ms


async def run() -> None:
    pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=5)
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    feature_engineer = FeatureEngineer(window_seconds=60)

    # Load ONNX models at startup (None until trained in Colab)
    model_a = load_onnx_session(MODEL_DIR / "isolation_forest_v1.onnx")
    model_b = load_onnx_session(MODEL_DIR / "lstm_v1.onnx")

    if model_a is None and model_b is None:
        logger.warning(
            "No ONNX models found in ml/onnx/. "
            "Run Colab notebooks to train and export models. "
            "Consumer running in feature-engineering-only mode."
        )

    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "ml-inference-consumer-group",
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
        }
    )
    consumer.subscribe(["raw-metrics"])
    logger.info("ML inference consumer started")

    try:
        while True:
            msg = consumer.poll(timeout=0.5)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.error(f"Kafka error: {msg.error()}")
                continue

            try:
                metric = json.loads(msg.value().decode("utf-8"))
            except json.JSONDecodeError:
                continue

            service_id = metric["service_id"]

            # Check Redis cache — skip if we scored this service in last 5s
            cache_key = f"last_score:{service_id}"
            if await redis.exists(cache_key):
                continue

            # Feature engineering (Pandas/NumPy)
            fv = feature_engineer.update(metric)
            features = fv.to_numpy()

            # A/B routing
            model_variant = ab_route(service_id)
            session = model_a if model_variant == "model_a" else model_b
            model_version = (
                os.getenv("MODEL_A_VERSION", "isolation_forest_v1")
                if model_variant == "model_a"
                else os.getenv("MODEL_B_VERSION", "lstm_v1")
            )

            if session is None:
                continue

            score, latency_ms = run_inference(session, features)

            # Cache result to avoid re-scoring same service in burst
            await redis.setex(cache_key, 5, str(score))

            # Write to DB only if above anomaly threshold
            if score >= ANOMALY_THRESHOLD:
                async with pool.acquire() as conn:
                    await conn.execute(
                        """
                        INSERT INTO anomaly_events
                            (service_id, timestamp, event_type, anomaly_score, model_version, details)
                        VALUES ($1, $2, 'metric', $3, $4, $5)
                        """,
                        service_id,
                        datetime.fromtimestamp(metric["timestamp"], tz=UTC),
                        score,
                        model_version,
                        json.dumps({
                            "cpu_z_score": fv.cpu_z_score,
                            "memory_trend_slope": fv.memory_trend_slope,
                            "memory_delta_mb": fv.memory_delta_mb,
                        }),
                    )

                    # Log A/B result for every event (not just anomalies)
                    await conn.execute(
                        """
                        INSERT INTO model_ab_results
                            (service_id, model_version, anomaly_score, is_anomaly, inference_latency_ms)
                        VALUES ($1, $2, $3, $4, $5)
                        """,
                        service_id,
                        model_version,
                        score,
                        score >= ANOMALY_THRESHOLD,
                        latency_ms,
                    )

                logger.warning(
                    f"ANOMALY [{service_id}] score={score:.3f} "
                    f"model={model_version} latency={latency_ms:.1f}ms"
                )

    except asyncio.CancelledError:
        logger.info("ML inference consumer shutting down …")
    finally:
        consumer.close()
        await pool.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(run())
