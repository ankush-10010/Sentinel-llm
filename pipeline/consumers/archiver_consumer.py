"""
Archiver Consumer — Consumer Group 1 of 3 on `raw-metrics` & `raw-logs`.

Reads metric and log events from Kafka and batch-writes them to separate
PostgreSQL tables (`metrics_history` and `logs_history`).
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


async def ensure_tables(pool: asyncpg.Pool) -> None:
    """Ensure archiver target tables exist even if archiver boots before API."""
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS services (
                id          VARCHAR(64)  PRIMARY KEY,
                name        VARCHAR(128) NOT NULL,
                first_seen  TIMESTAMPTZ  DEFAULT NOW(),
                last_seen   TIMESTAMPTZ  DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS metrics_history (
                id                    BIGSERIAL    PRIMARY KEY,
                service_id            VARCHAR(64)  NOT NULL,
                timestamp             TIMESTAMPTZ  NOT NULL,
                cpu_percent           FLOAT,
                memory_percent        FLOAT,
                memory_mb             FLOAT,
                host_cpu_percent      FLOAT,
                host_memory_percent   FLOAT,
                num_threads           INTEGER
            );

            CREATE TABLE IF NOT EXISTS logs_history (
                id          BIGSERIAL    PRIMARY KEY,
                service_id  VARCHAR(64)  NOT NULL,
                timestamp   TIMESTAMPTZ  NOT NULL,
                level       VARCHAR(16),
                log_line    TEXT         NOT NULL,
                true_label  VARCHAR(32)
            );
            """
        )


def route_record(topic: str, record: dict, metric_batch: list[dict], log_batch: list[dict]) -> None:
    """Route a decoded Kafka message into the appropriate topic batch."""
    if topic == "raw-logs" or ("log_line" in record and "cpu_percent" not in record):
        log_batch.append(record)
    else:
        metric_batch.append(record)


async def flush_to_postgres(
    pool: asyncpg.Pool,
    metric_batch: list[dict],
    log_batch: list[dict],
) -> None:
    """Batch-insert metric and log readings and upsert the service registry."""
    if not metric_batch and not log_batch:
        return

    async with pool.acquire() as conn:
        service_ids = list({m["service_id"] for m in (*metric_batch, *log_batch)})
        await conn.executemany(
            """
            INSERT INTO services (id, name, last_seen)
            VALUES ($1, $1, NOW())
            ON CONFLICT (id) DO UPDATE SET last_seen = NOW()
            """,
            [(sid,) for sid in service_ids],
        )

        if metric_batch:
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
                        datetime.fromtimestamp(m["timestamp"], tz=UTC),
                        m.get("cpu_percent"),
                        m.get("memory_percent"),
                        m.get("memory_mb"),
                        m.get("host_cpu_percent"),
                        m.get("host_memory_percent"),
                        m.get("num_threads"),
                    )
                    for m in metric_batch
                ],
            )

        if log_batch:
            await conn.executemany(
                """
                INSERT INTO logs_history
                    (service_id, timestamp, level, log_line, true_label)
                VALUES ($1, $2, $3, $4, $5)
                """,
                [
                    (
                        entry["service_id"],
                        datetime.fromtimestamp(entry["timestamp"], tz=UTC),
                        entry.get("level"),
                        entry.get("log_line", ""),
                        entry.get("true_label"),
                    )
                    for entry in log_batch
                ],
            )

    logger.info(
        f"Archived {len(metric_batch)} metrics and {len(log_batch)} logs → PostgreSQL"
    )


async def run() -> None:
    pool = await get_pool()
    await ensure_tables(pool)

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

    metric_batch: list[dict] = []
    log_batch: list[dict] = []

    try:
        while True:
            msg = await asyncio.to_thread(consumer.poll, 1.0)

            if msg is None:
                if metric_batch or log_batch:
                    await flush_to_postgres(pool, metric_batch, log_batch)
                    metric_batch.clear()
                    log_batch.clear()
                continue

            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.error(f"Kafka error: {msg.error()}")
                continue

            try:
                record = json.loads(msg.value().decode("utf-8"))
                route_record(msg.topic(), record, metric_batch, log_batch)
            except json.JSONDecodeError as exc:
                logger.warning(f"Malformed message skipped: {exc}")
                continue

            if len(metric_batch) + len(log_batch) >= BATCH_SIZE:
                await flush_to_postgres(pool, metric_batch, log_batch)
                metric_batch.clear()
                log_batch.clear()

    except asyncio.CancelledError:
        logger.info("Archiver shutting down …")
    finally:
        if metric_batch or log_batch:
            await flush_to_postgres(pool, metric_batch, log_batch)
        consumer.close()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(run())
