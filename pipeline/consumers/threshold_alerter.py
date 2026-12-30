"""
Threshold Alerter — Consumer Group 2 of 3 on `raw-metrics`.

Simple rule-based alerter. Independent of ML consumer.
Fires IMMEDIATELY when a threshold is breached — no ML latency.
ML consumer runs alongside for smarter anomaly scoring.

This is the difference:
  Threshold alerter: CPU > 85%? → alert NOW (no context)
  ML consumer:       CPU trending up for 10 min + memory growing? → alert (with context)
Both are useful. Together they're better than either alone.
"""
import asyncio
import json
import logging
import os
from datetime import UTC, datetime

import asyncpg
import redis.asyncio as aioredis
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

try:
    from pipeline.kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from pipeline.observability import EVENTS_PROCESSED, start_metrics_server
    from pipeline.validation import decode_json_object, emit_to_dlq, validate_record
except ImportError:
    from kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from observability import EVENTS_PROCESSED, start_metrics_server
    from validation import decode_json_object, emit_to_dlq, validate_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] alerter: %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
CPU_THRESHOLD = float(os.getenv("CPU_THRESHOLD", "85"))
MEMORY_THRESHOLD = float(os.getenv("MEMORY_THRESHOLD", "90"))
THRESHOLD_COOLDOWN_SEC = int(os.getenv("THRESHOLD_COOLDOWN_SEC", "10"))
ANOMALY_EVENTS_TOPIC = "anomaly-events"
REDIS_ANOMALY_CHANNEL = "sentinel:anomalies"


async def should_emit_alert(
    redis: aioredis.Redis | None,
    service_id: str,
    metric_name: str,
    cooldown_sec: int = THRESHOLD_COOLDOWN_SEC,
) -> bool:
    """Atomically gate repeated threshold alerts per service and metric."""
    if redis is None or cooldown_sec <= 0:
        return True
    cooldown_key = f"threshold_cooldown:{service_id}:{metric_name}"
    return bool(await redis.set(cooldown_key, "1", ex=cooldown_sec, nx=True))


async def get_pool() -> asyncpg.Pool:
    return await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=3)


async def save_alert(
    pool: asyncpg.Pool,
    metric: dict,
    reason: str,
    score: float,
    redis: aioredis.Redis | None = None,
    producer: Producer | None = None,
) -> dict:
    ts = datetime.fromtimestamp(metric["timestamp"], tz=UTC)
    details = {"reason": reason, "value": metric.get(reason.split(">")[0].strip())}
    async with pool.acquire() as conn:
        event_id = await conn.fetchval(
            """
            INSERT INTO anomaly_events
                (service_id, timestamp, event_type, anomaly_score, model_version, details)
            VALUES ($1, $2, 'metric', $3, 'threshold_v1', $4)
            RETURNING id
            """,
            metric["service_id"],
            ts,
            score,
            json.dumps(details),
        )

    payload = {
        "id": event_id,
        "service_id": metric["service_id"],
        "timestamp": ts.isoformat(),
        "event_type": "metric",
        "anomaly_score": round(float(score), 4),
        "model_version": "threshold_v1",
        "details": details,
    }
    if producer is not None:
        try:
            producer.produce(
                topic=ANOMALY_EVENTS_TOPIC,
                key=str(metric["service_id"]),
                value=json.dumps(payload),
            )
            producer.poll(0)
        except (KafkaException, BufferError) as exc:
            logger.warning(f"Failed producing threshold alert to Kafka: {exc}")
    if redis is not None:
        await redis.publish(REDIS_ANOMALY_CHANNEL, json.dumps(payload))

    logger.warning(f"ALERT [{metric['service_id']}] {reason} → score={score:.2f}")
    return payload


async def run() -> None:
    start_metrics_server(default_port=9101)
    pool = await get_pool()
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    producer = Producer({"bootstrap.servers": KAFKA_BROKER, "acks": "1"})

    ensure_topics(KAFKA_BROKER)
    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "threshold-alerter-group",   # own group → own offset
            "auto.offset.reset": "latest",            # only care about live data
            "enable.auto.commit": True,
            "metadata.max.age.ms": DEFAULT_CONSUMER_METADATA_MAX_AGE_MS,
        }
    )
    consumer.subscribe(["raw-metrics"])
    logger.info(
        f"Threshold alerter started — CPU>{CPU_THRESHOLD}% | Memory>{MEMORY_THRESHOLD}%"
    )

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

            shape_err = validate_record(metric, numeric_fields=("cpu_percent", "memory_percent"))
            if shape_err is not None:
                logger.warning(f"Invalid metric shape routed to DLQ: {shape_err}")
                emit_to_dlq(
                    producer, source_topic=msg.topic(), raw_value=msg.value(), error=shape_err
                )
                continue

            EVENTS_PROCESSED.labels(consumer="threshold_alerter", topic="raw-metrics").inc()

            cpu = float(metric.get("cpu_percent") or 0.0)
            mem = float(metric.get("memory_percent") or 0.0)

            if cpu > CPU_THRESHOLD and await should_emit_alert(
                redis, metric["service_id"], "cpu"
            ):
                score = min(1.0, (cpu - CPU_THRESHOLD) / (100 - CPU_THRESHOLD))
                await save_alert(
                    pool, metric, f"cpu_percent > {CPU_THRESHOLD}", score, redis, producer
                )

            if mem > MEMORY_THRESHOLD and await should_emit_alert(
                redis, metric["service_id"], "memory"
            ):
                score = min(1.0, (mem - MEMORY_THRESHOLD) / (100 - MEMORY_THRESHOLD))
                await save_alert(
                    pool, metric, f"memory_percent > {MEMORY_THRESHOLD}", score, redis, producer
                )

    except asyncio.CancelledError:
        logger.info("Threshold alerter shutting down …")
    finally:
        producer.flush(2.0)
        consumer.close()
        await pool.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(run())
