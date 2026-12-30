"""
Archiver Consumer — Consumer Group 1 of 3 on `raw-metrics`, `raw-logs`, and `llm-telemetry`.

Reads telemetry and log events from Kafka and batch-writes them into dedicated
PostgreSQL tables (`metrics_history`, `logs_history`, and `llm_telemetry`).
"""
import asyncio
import logging
import os
from datetime import UTC, datetime

import asyncpg
from confluent_kafka import Consumer, KafkaError, Producer

try:
    from pipeline.kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from pipeline.observability import EVENTS_PROCESSED, start_metrics_server
    from pipeline.sinks.clickhouse_sink import ClickHouseSink
    from pipeline.validation import (
        DLQ_TOPIC,
        LLM_NUMERIC_FIELDS,
        METRICS_NUMERIC_FIELDS,
        decode_json_object,
        emit_to_dlq,
        validate_record,
    )
except ImportError:
    from kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from observability import EVENTS_PROCESSED, start_metrics_server
    from sinks.clickhouse_sink import ClickHouseSink
    from validation import (
        DLQ_TOPIC,
        LLM_NUMERIC_FIELDS,
        METRICS_NUMERIC_FIELDS,
        decode_json_object,
        emit_to_dlq,
        validate_record,
    )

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
CLICKHOUSE_URL = os.getenv("CLICKHOUSE_URL", "")
CLICKHOUSE_DB = os.getenv("CLICKHOUSE_DB", "sentinelai")
__all__ = ["DLQ_TOPIC", "emit_to_dlq"]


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
                true_label  VARCHAR(32),
                trace_id    VARCHAR(64),
                tenant_id   VARCHAR(64)
            );

            ALTER TABLE logs_history ADD COLUMN IF NOT EXISTS trace_id VARCHAR(64);
            ALTER TABLE logs_history ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(64);

            CREATE TABLE IF NOT EXISTS llm_telemetry (
                id                BIGSERIAL    PRIMARY KEY,
                service_id        VARCHAR(64)  NOT NULL,
                tenant_id         VARCHAR(64)  NOT NULL,
                trace_id          VARCHAR(64)  NOT NULL,
                timestamp         TIMESTAMPTZ  NOT NULL,
                model_name        VARCHAR(64)  NOT NULL,
                endpoint          VARCHAR(64)  NOT NULL,
                ttft_ms           FLOAT        NOT NULL,
                tpot_ms           FLOAT        NOT NULL,
                tokens_in         INTEGER      NOT NULL,
                tokens_out        INTEGER      NOT NULL,
                context_fill_pct  FLOAT        NOT NULL,
                cost_usd          FLOAT        NOT NULL,
                tool_calls        INTEGER      DEFAULT 0,
                loop_depth        INTEGER      DEFAULT 0,
                status            VARCHAR(32)  NOT NULL,
                true_label        VARCHAR(32)
            );
            """
        )


def route_record(
    topic: str,
    record: dict,
    metric_batch: list[dict],
    log_batch: list[dict],
    llm_batch: list[dict] | None = None,
) -> None:
    """Route a decoded Kafka message into the appropriate topic batch."""
    if topic == "llm-telemetry" or ("ttft_ms" in record and "tokens_in" in record):
        if llm_batch is not None:
            llm_batch.append(record)
    elif topic == "raw-logs" or ("log_line" in record and "cpu_percent" not in record):
        log_batch.append(record)
    else:
        metric_batch.append(record)


async def flush_to_postgres(
    pool: asyncpg.Pool,
    metric_batch: list[dict],
    log_batch: list[dict],
    llm_batch: list[dict] | None = None,
) -> None:
    """Batch-insert metric, log, and LLM telemetry rows and upsert the service registry."""
    llm_rows = llm_batch or []
    if not metric_batch and not log_batch and not llm_rows:
        return

    async with pool.acquire() as conn:
        service_ids = list({m["service_id"] for m in (*metric_batch, *log_batch, *llm_rows)})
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
                    (service_id, timestamp, level, log_line, true_label, trace_id, tenant_id)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                [
                    (
                        entry["service_id"],
                        datetime.fromtimestamp(entry["timestamp"], tz=UTC),
                        entry.get("level"),
                        entry.get("log_line", ""),
                        entry.get("true_label"),
                        entry.get("trace_id"),
                        entry.get("tenant_id"),
                    )
                    for entry in log_batch
                ],
            )

        if llm_rows:
            await conn.executemany(
                """
                INSERT INTO llm_telemetry
                    (service_id, tenant_id, trace_id, timestamp, model_name, endpoint,
                     ttft_ms, tpot_ms, tokens_in, tokens_out, context_fill_pct,
                     cost_usd, tool_calls, loop_depth, status, true_label)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
                """,
                [
                    (
                        row["service_id"],
                        row.get("tenant_id", "unknown"),
                        row.get("trace_id", ""),
                        datetime.fromtimestamp(row["timestamp"], tz=UTC),
                        row.get("model_name", "unknown"),
                        row.get("endpoint", "/v1/chat/completions"),
                        float(row.get("ttft_ms", 0.0)),
                        float(row.get("tpot_ms", 0.0)),
                        int(row.get("tokens_in", 0)),
                        int(row.get("tokens_out", 0)),
                        float(row.get("context_fill_pct", 0.0)),
                        float(row.get("cost_usd", 0.0)),
                        int(row.get("tool_calls", 0)),
                        int(row.get("loop_depth", 0)),
                        row.get("status", "ok"),
                        row.get("true_label"),
                    )
                    for row in llm_rows
                ],
            )

    logger.info(
        f"Archived {len(metric_batch)} metrics, {len(log_batch)} logs, "
        f"and {len(llm_rows)} llm-telemetry events → PostgreSQL"
    )


async def run() -> None:
    start_metrics_server(default_port=9100)
    pool = await get_pool()
    await ensure_tables(pool)
    ch_sink = ClickHouseSink(CLICKHOUSE_URL, database=CLICKHOUSE_DB)
    if ch_sink.enabled:
        logger.info(f"ClickHouse dual-write sink enabled → {CLICKHOUSE_URL} ({CLICKHOUSE_DB})")

    ensure_topics(KAFKA_BROKER)
    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "archiver-consumer-group",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
            "session.timeout.ms": 30_000,
            "metadata.max.age.ms": DEFAULT_CONSUMER_METADATA_MAX_AGE_MS,
        }
    )
    producer = Producer({"bootstrap.servers": KAFKA_BROKER, "acks": "1"})
    consumer.subscribe(["raw-metrics", "raw-logs", "llm-telemetry"])
    logger.info("Archiver consumer started — waiting for events …")

    metric_batch: list[dict] = []
    log_batch: list[dict] = []
    llm_batch: list[dict] = []

    try:
        while True:
            msg = await asyncio.to_thread(consumer.poll, 1.0)

            if msg is None:
                if metric_batch or log_batch or llm_batch:
                    await flush_to_postgres(pool, metric_batch, log_batch, llm_batch)
                    await ch_sink.write_batches(metric_batch, log_batch, llm_batch)
                    metric_batch.clear()
                    log_batch.clear()
                    llm_batch.clear()
                continue

            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.error(f"Kafka error: {msg.error()}")
                continue

            record, err = decode_json_object(msg.value())
            if err is not None or record is None:
                logger.warning(f"Malformed message routed to DLQ: {err}")
                emit_to_dlq(
                    producer,
                    source_topic=msg.topic(),
                    raw_value=msg.value(),
                    error=err or "invalid payload",
                )
                continue

            topic = msg.topic()
            num_fields = (
                LLM_NUMERIC_FIELDS
                if topic == "llm-telemetry"
                else METRICS_NUMERIC_FIELDS
                if topic == "raw-metrics"
                else ()
            )
            shape_err = validate_record(record, numeric_fields=num_fields)
            if shape_err is not None:
                logger.warning(f"Invalid record shape on {topic} routed to DLQ: {shape_err}")
                emit_to_dlq(producer, source_topic=topic, raw_value=msg.value(), error=shape_err)
                continue

            EVENTS_PROCESSED.labels(consumer="archiver", topic=topic).inc()
            route_record(topic, record, metric_batch, log_batch, llm_batch)

            if len(metric_batch) + len(log_batch) + len(llm_batch) >= BATCH_SIZE:
                await flush_to_postgres(pool, metric_batch, log_batch, llm_batch)
                await ch_sink.write_batches(metric_batch, log_batch, llm_batch)
                metric_batch.clear()
                log_batch.clear()
                llm_batch.clear()

    except asyncio.CancelledError:
        logger.info("Archiver shutting down …")
    finally:
        if metric_batch or log_batch or llm_batch:
            await flush_to_postgres(pool, metric_batch, log_batch, llm_batch)
            await ch_sink.write_batches(metric_batch, log_batch, llm_batch)
        producer.flush(2.0)
        consumer.close()
        await pool.close()


if __name__ == "__main__":
    asyncio.run(run())
