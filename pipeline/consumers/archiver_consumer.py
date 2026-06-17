"""
Archiver Consumer — Consumer Group 1 of 3 on `raw-metrics`.

Reads every metric event from Kafka and batch-writes to PostgreSQL.
Completely independent of the ML inference consumer — this demonstrates
Kafka's multi-consumer value: archiver writes at batch speed while
the ML consumer processes in real-time. Neither knows about the other.
"""
import asyncio
import json
import logging
import os
from datetime import datetime, timezone

import asyncpg
from confluent_kafka import Consumer, KafkaError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] archiver: %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
BATCH_SIZE = int(os.getenv("ARCHIVER_BATCH_SIZE", "50"))


async def get_pool() -> asyncpg.Pool:
    return await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=5)


async def flush_to_postgres(pool: asyncpg.Pool, batch: list[dict]) -> None:
    """Batch-insert metric readings. Also upserts service registry."""
    async with pool.acquire() as conn:
        # Upsert service registry
        service_ids = list({m["service_id"] for m in batch})
        await conn.executemany(
            """
            INSERT INTO services (id, name, last_seen)
            VALUES ($1, $1, NOW())
            ON CONFLICT (id) DO UPDATE SET last_seen = NOW()
            """,
            [(sid,) for sid in service_ids],
        )

        # Bulk insert metrics
        await conn.executemany(
            """
            INSERT INTO metrics_history
                (service_id, timestamp, cpu_percent, memory_percent,
                 memory_mb, host_cpu_percent, host_memory_percent, num_threads)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            """,
            [
                (
                    m["service_id"],
                    datetime.fromtimestamp(m["timestamp"], tz=timezone.utc),
                    m.get("cpu_percent"),
                    m.get("memory_percent"),
                    m.get("memory_mb"),
                    m.get("host_cpu_percent"),
                    m.get("host_memory_percent"),
                    m.get("num_threads"),
                )
                for m in batch
            ],
        )
    logger.info(f"Archived {len(batch)} metrics → PostgreSQL")


async def run() -> None:
    pool = await get_pool()

    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "archiver-consumer-group",   # own group → own offset
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
            "session.timeout.ms": 30_000,
        }
    )
    consumer.subscribe(["raw-metrics", "raw-logs"])
    logger.info("Archiver consumer started — waiting for events …")

    batch: list[dict] = []

    try:
        while True:
            msg = consumer.poll(timeout=1.0)

            if msg is None:
                # Flush partial batch on idle
                if batch:
                    await flush_to_postgres(pool, batch)
                    batch.clear()
                continue

            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.error(f"Kafka error: {msg.error()}")
                continue

            try:
                record = json.loads(msg.value().decode("utf-8"))
                batch.append(record)
            except json.JSONDecodeError as exc:
                logger.warning(f"Malformed message skipped: {exc}")
                continue

            if len(batch) >= BATCH_SIZE:
                await flush_to_postgres(pool, batch)
                batch.clear()

    except asyncio.CancelledError:
        logger.info("Archiver shutting down …")
    finally:
        if batch:
            await flush_to_postgres(pool, batch)
        consumer.close()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(run())
