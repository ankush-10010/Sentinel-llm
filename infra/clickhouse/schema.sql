-- SentinelAI ClickHouse Scale-Path Schema (ZSTD columnar + 7-day hot TTL)
CREATE DATABASE IF NOT EXISTS sentinelai;

CREATE TABLE IF NOT EXISTS sentinelai.metrics_history
(
    service_id           String,
    timestamp            DateTime64(3, 'UTC'),
    cpu_percent          Float32,
    memory_percent       Float32,
    memory_mb            Float32,
    host_cpu_percent     Float32,
    host_memory_percent  Float32,
    num_threads          UInt32
)
ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (service_id, timestamp)
TTL toDateTime(timestamp) + INTERVAL 7 DAY
SETTINGS index_granularity = 8192;

CREATE TABLE IF NOT EXISTS sentinelai.logs_history
(
    service_id  String,
    timestamp   DateTime64(3, 'UTC'),
    level       LowCardinality(String),
    log_line    String CODEC(ZSTD(3)),
    true_label  LowCardinality(String),
    trace_id    String,
    tenant_id   LowCardinality(String)
)
ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (service_id, timestamp)
TTL toDateTime(timestamp) + INTERVAL 7 DAY
SETTINGS index_granularity = 8192;

CREATE TABLE IF NOT EXISTS sentinelai.llm_telemetry
(
    service_id        String,
    tenant_id         LowCardinality(String),
    trace_id          String,
    timestamp         DateTime64(3, 'UTC'),
    model_name        LowCardinality(String),
    endpoint          LowCardinality(String),
    ttft_ms           Float32,
    tpot_ms           Float32,
    tokens_in         UInt32,
    tokens_out        UInt32,
    context_fill_pct  Float32,
    cost_usd          Float64,
    tool_calls        UInt16,
    loop_depth        UInt16,
    status            LowCardinality(String),
    true_label        LowCardinality(String)
)
ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (tenant_id, service_id, timestamp)
TTL toDateTime(timestamp) + INTERVAL 7 DAY
SETTINGS index_granularity = 8192;

-- Materialized 1-minute rollup for long-term capacity planning (1-year retention)
CREATE TABLE IF NOT EXISTS sentinelai.metrics_1m_rollup
(
    service_id   String,
    minute       DateTime('UTC'),
    event_count  UInt64,
    cpu_sum      Float64,
    mem_mb_sum   Float64
)
ENGINE = SummingMergeTree()
ORDER BY (service_id, minute)
TTL minute + INTERVAL 365 DAY;

CREATE MATERIALIZED VIEW IF NOT EXISTS sentinelai.metrics_1m_rollup_mv
TO sentinelai.metrics_1m_rollup
AS
SELECT
    service_id,
    toStartOfMinute(timestamp) AS minute,
    count()                    AS event_count,
    sum(cpu_percent)           AS cpu_sum,
    sum(memory_mb)             AS mem_mb_sum
FROM sentinelai.metrics_history
GROUP BY service_id, minute;
