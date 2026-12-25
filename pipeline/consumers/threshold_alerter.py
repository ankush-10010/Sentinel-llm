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
from confluent_kafka import Consumer, KafkaError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] alerter: %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
CPU_THRESHOLD = float(os.getenv("CPU_THRESHOLD", "85"))
MEMORY_THRESHOLD = float(os.getenv("MEMORY_THRESHOLD", "90"))


async def get_pool() -> asyncpg.Pool:
    return await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=3)


async def save_alert(pool: asyncpg.Pool, metric: dict, reason: str, score: float) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO anomaly_events
                (service_id, timestamp, event_type, anomaly_score, model_version, details)
            VALUES ($1, $2, 'metric', $3, 'threshold_v1', $4)
            """,
            metric["service_id"],
            datetime.fromtimestamp(metric["timestamp"], tz=UTC),
            score,
            json.dumps({"reason": reason, "value": metric.get(reason.split(">")[0].strip())}),
        )
    logger.warning(f"ALERT [{metric['service_id']}] {reason} → score={score:.2f}")


async def run() -> None:
    pool = await get_pool()

    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "threshold-alerter-group",   # own group → own offset
            "auto.offset.reset": "latest",            # only care about live data
            "enable.auto.commit": True,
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

            try:
                metric = json.loads(msg.value().decode("utf-8"))
            except json.JSONDecodeError:
                continue

            cpu = metric.get("cpu_percent", 0)
            mem = metric.get("memory_percent", 0)

            if cpu > CPU_THRESHOLD:
                score = min(1.0, (cpu - CPU_THRESHOLD) / (100 - CPU_THRESHOLD))
                await save_alert(pool, metric, f"cpu_percent > {CPU_THRESHOLD}", score)

            if mem > MEMORY_THRESHOLD:
                score = min(1.0, (mem - MEMORY_THRESHOLD) / (100 - MEMORY_THRESHOLD))
                await save_alert(pool, metric, f"memory_percent > {MEMORY_THRESHOLD}", score)

    except asyncio.CancelledError:
        logger.info("Threshold alerter shutting down …")
    finally:
        consumer.close()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(run())
