"""Database utilities — PostgreSQL schema creation and dependency injection."""
import logging

import asyncpg
from fastapi import Request

logger = logging.getLogger(__name__)

_HYPERTABLE_DDL = (
    (
        "metrics_history",
        "ALTER TABLE metrics_history DROP CONSTRAINT IF EXISTS metrics_history_pkey",
        "ALTER TABLE metrics_history ADD PRIMARY KEY (id, timestamp)",
        (
            "SELECT create_hypertable("
            "'metrics_history', 'timestamp', migrate_data => TRUE, if_not_exists => TRUE"
            ")"
        ),
    ),
    (
        "llm_telemetry",
        "ALTER TABLE llm_telemetry DROP CONSTRAINT IF EXISTS llm_telemetry_pkey",
        "ALTER TABLE llm_telemetry ADD PRIMARY KEY (id, timestamp)",
        (
            "SELECT create_hypertable("
            "'llm_telemetry', 'timestamp', migrate_data => TRUE, if_not_exists => TRUE"
            ")"
        ),
    ),
)


async def _enable_timescaledb(pool: asyncpg.Pool) -> None:
    """Best-effort TimescaleDB hypertable, compression, and retention setup.

    Runs on a separate connection and isolates each step so a TimescaleDB
    issue (missing extension, lock contention, or dropped backend connection)
    never prevents the API from starting on plain PostgreSQL.
    """
    try:
        async with pool.acquire() as conn:
            preload = await conn.fetchval("SHOW shared_preload_libraries")
            if not isinstance(preload, str) or "timescaledb" not in preload:
                if isinstance(preload, str):
                    logger.info(
                        "shared_preload_libraries=%r lacks 'timescaledb'; using plain PostgreSQL.",
                        preload,
                    )
                return

            available = await conn.fetchval(
                "SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb'"
            )
            if not available:
                logger.info("TimescaleDB extension not installed; using plain PostgreSQL.")
                return

            await conn.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")

            for table_name, drop_pk_sql, add_pk_sql, create_ht_sql in _HYPERTABLE_DDL:
                is_ht = await conn.fetchval(
                    "SELECT 1 FROM timescaledb_information.hypertables "
                    "WHERE hypertable_name = $1",
                    table_name,
                )
                if not is_ht:
                    async with conn.transaction():
                        await conn.execute("SET LOCAL lock_timeout = '5s'")
                        await conn.execute(drop_pk_sql)
                        await conn.execute(add_pk_sql)
                        await conn.execute(create_ht_sql)

            compression_enabled = await conn.fetchval(
                "SELECT compression_enabled FROM timescaledb_information.hypertables "
                "WHERE hypertable_name = 'metrics_history'"
            )
            if compression_enabled is False:
                await conn.execute(
                    "ALTER TABLE metrics_history SET ("
                    "timescaledb.compress, "
                    "timescaledb.compress_segmentby = 'service_id'"
                    ")"
                )

            await conn.execute(
                "SELECT add_compression_policy("
                "'metrics_history', INTERVAL '1 day', if_not_exists => TRUE"
                ")"
            )
            await conn.execute(
                "SELECT add_retention_policy("
                "'metrics_history', INTERVAL '7 days', if_not_exists => TRUE"
                ")"
            )
            await conn.execute(
                "SELECT add_retention_policy("
                "'llm_telemetry', INTERVAL '7 days', if_not_exists => TRUE"
                ")"
            )
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as exc:
        logger.warning(
            "TimescaleDB setup skipped; continuing on plain PostgreSQL: %s", exc
        )


async def create_tables(pool: asyncpg.Pool) -> None:
    """Idempotent schema migration. Safe to run on every startup."""
    async with pool.acquire() as conn:
        await conn.execute("""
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

            CREATE INDEX IF NOT EXISTS idx_metrics_svc_ts
                ON metrics_history (service_id, timestamp DESC);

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

            CREATE INDEX IF NOT EXISTS idx_logs_svc_ts
                ON logs_history (service_id, timestamp DESC);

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

            CREATE INDEX IF NOT EXISTS idx_llm_svc_ts
                ON llm_telemetry (service_id, timestamp DESC);

            CREATE TABLE IF NOT EXISTS anomaly_events (
                id              BIGSERIAL    PRIMARY KEY,
                service_id      VARCHAR(64)  NOT NULL,
                timestamp       TIMESTAMPTZ  NOT NULL,
                event_type      VARCHAR(32)  NOT NULL,
                anomaly_score   FLOAT        NOT NULL,
                model_version   VARCHAR(64)  NOT NULL,
                details         JSONB,
                acknowledged    BOOLEAN      DEFAULT FALSE,
                acknowledged_at TIMESTAMPTZ
            );

            CREATE INDEX IF NOT EXISTS idx_anomaly_svc_ts
                ON anomaly_events (service_id, timestamp DESC);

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

            CREATE TABLE IF NOT EXISTS incidents (
                id              BIGSERIAL    PRIMARY KEY,
                service_id      VARCHAR(64)  NOT NULL,
                tenant_id       VARCHAR(64),
                trace_id        VARCHAR(64),
                incident_kind   VARCHAR(64)  NOT NULL,
                severity        VARCHAR(8)   NOT NULL,
                status          VARCHAR(16)  NOT NULL DEFAULT 'open',
                summary         TEXT         NOT NULL,
                peak_score      FLOAT        NOT NULL,
                event_count     INTEGER      NOT NULL DEFAULT 1,
                first_seen      TIMESTAMPTZ  NOT NULL,
                last_seen       TIMESTAMPTZ  NOT NULL,
                evidence        JSONB,
                acknowledged_at TIMESTAMPTZ,
                resolved_at     TIMESTAMPTZ
            );

            CREATE INDEX IF NOT EXISTS idx_incidents_svc_status_ts
                ON incidents (service_id, status, last_seen DESC);

            CREATE TABLE IF NOT EXISTS healing_actions (
                id            BIGSERIAL    PRIMARY KEY,
                incident_id   BIGINT,
                service_id    VARCHAR(64)  NOT NULL,
                tenant_id     VARCHAR(64),
                incident_kind VARCHAR(64)  NOT NULL,
                severity      VARCHAR(8)   NOT NULL,
                action        VARCHAR(64)  NOT NULL,
                mode          VARCHAR(16)  NOT NULL,
                status        VARCHAR(32)  NOT NULL,
                executed      BOOLEAN      NOT NULL DEFAULT FALSE,
                control_key   VARCHAR(128) NOT NULL,
                reason        TEXT         NOT NULL,
                parameters    JSONB,
                created_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                updated_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_healing_svc_ts
                ON healing_actions (service_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS model_ab_results (
                id                    BIGSERIAL   PRIMARY KEY,
                service_id            VARCHAR(64) NOT NULL,
                model_version         VARCHAR(64) NOT NULL,
                anomaly_score         FLOAT       NOT NULL,
                is_anomaly            BOOLEAN     NOT NULL,
                inference_latency_ms  FLOAT       NOT NULL,
                timestamp             TIMESTAMPTZ DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_model_ab_version_ts
                ON model_ab_results (model_version, timestamp DESC);

            CREATE TABLE IF NOT EXISTS feedback_labels (
                id                BIGSERIAL    PRIMARY KEY,
                event_type        VARCHAR(32)  NOT NULL,
                event_id          BIGINT       NOT NULL,
                service_id        VARCHAR(64)  NOT NULL,
                predicted_label   VARCHAR(64)  NOT NULL,
                is_false_positive BOOLEAN      NOT NULL DEFAULT TRUE,
                notes             TEXT,
                created_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                UNIQUE (event_type, event_id)
            );

            CREATE INDEX IF NOT EXISTS idx_feedback_type_ts
                ON feedback_labels (event_type, created_at DESC);
        """)

    await _enable_timescaledb(pool)


async def get_db(request: Request) -> asyncpg.Connection:
    """FastAPI dependency — yields a pooled connection."""
    async with request.app.state.db_pool.acquire() as conn:
        yield conn
