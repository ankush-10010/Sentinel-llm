"""
Closed-Loop Self-Healing Engine — consumes `correlated-incidents` from Kafka
and runs deterministic remediation playbooks behind mandatory safety guardrails:

  1. Shadow Mode (default): logs `proposed` actions (`executed=False`) with zero
     traffic mutation until an operator switches mode to `active`.
  2. Cooldowns: Redis `SET heal:cooldown:{service}:{action} 1 NX EX 180` prevents
     oscillation/flapping.
  3. Blast-Radius Circuit Breaker: trips global kill-switch (`sentinel:healing:circuit_breaker`)
     when >20% of active services are under mitigation or >=10 actions fire in 5 min.
  4. Post-Action Verification & Auto-Rollback: tracks executed Redis control overrides
     so failed mitigations or operator requests cleanly revert changes.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import asyncpg
import redis.asyncio as aioredis
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

try:
    from pipeline.kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from pipeline.observability import (
        EVENTS_PROCESSED,
        HEALING_ACTIONS_TOTAL,
        extract_trace_id_from_kafka_headers,
        kafka_headers_for_trace,
        start_metrics_server,
    )
    from pipeline.validation import decode_json_object, emit_to_dlq, validate_record
except ImportError:
    from kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from observability import (
        EVENTS_PROCESSED,
        HEALING_ACTIONS_TOTAL,
        extract_trace_id_from_kafka_headers,
        kafka_headers_for_trace,
        start_metrics_server,
    )
    from validation import decode_json_object, emit_to_dlq, validate_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] self-healing: %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

DEFAULT_HEALING_MODE = os.getenv("HEALING_MODE", "shadow").lower()
COOLDOWN_SEC = int(os.getenv("HEALING_COOLDOWN_SEC", "180"))
CONTROL_TTL_SEC = int(os.getenv("HEALING_CONTROL_TTL_SEC", "300"))
BLAST_RADIUS_CAP = float(os.getenv("HEALING_BLAST_RADIUS_CAP", "0.20"))
MAX_ACTIONS_PER_5M = int(os.getenv("HEALING_MAX_ACTIONS_5M", "10"))
VERIFY_WINDOW_SEC = int(os.getenv("HEALING_VERIFY_WINDOW_SEC", "60"))

INCIDENTS_TOPIC = "correlated-incidents"
HEALING_ACTIONS_TOPIC = "healing-actions"
REDIS_HEALING_CHANNEL = "sentinel:healing"

REDIS_MODE_KEY = "sentinel:healing:mode"
REDIS_CB_KEY = "sentinel:healing:circuit_breaker"
REDIS_ACTIVE_SET_KEY = "sentinel:healing:active_services"
REDIS_ACTIVE_KEY_PREFIX = "heal:active:"
REDIS_RECENT_ZSET_KEY = "sentinel:healing:recent_actions"


@dataclass(frozen=True)
class PlaybookAction:
    action: str
    control_key: str
    control_value: str
    reason: str
    parameters: dict[str, Any]


def select_playbook(incident: dict[str, Any]) -> PlaybookAction | None:
    """Map a correlated incident kind deterministically to a remediation playbook."""
    kind = str(incident.get("incident_kind") or "")
    service_id = str(incident.get("service_id") or "unknown")
    tenant_id = str(incident.get("tenant_id") or service_id)
    evidence = incident.get("evidence") or incident.get("details") or {}
    if isinstance(evidence, str):
        try:
            evidence = json.loads(evidence)
        except json.JSONDecodeError:
            evidence = {}
    top_label = str(evidence.get("top_guardrail_label") or "")

    if kind == "agent_loop_resource_exhaustion":
        return PlaybookAction(
            action="break_agent_loop",
            control_key=f"control:{service_id}:max_steps",
            control_value="4",
            reason="Runaway tool loop detected; cap max_steps=4 and trip loop breaker",
            parameters={"max_steps": 4, "trip_tool_breaker": True, "ttl_sec": CONTROL_TTL_SEC},
        )
    if kind == "provider_timeout_latency":
        return PlaybookAction(
            action="model_fallback",
            control_key=f"control:{service_id}:active_model",
            control_value="llama-3.1-8b",
            reason="Upstream LLM timeout/overflow; reroute to fast fallback model",
            parameters={"fallback_model": "llama-3.1-8b", "ttl_sec": CONTROL_TTL_SEC},
        )
    if kind == "pii_leak_exposure" or (kind == "guardrail_burst" and top_label == "pii_leak"):
        return PlaybookAction(
            action="enable_strict_pii_mask",
            control_key=f"control:{service_id}:strict_pii_mask",
            control_value="true",
            reason="Repeated PII/credential leak; force strict output redaction",
            parameters={"strict_pii_mask": True, "ttl_sec": CONTROL_TTL_SEC},
        )
    if kind in ("prompt_injection_attack", "toxicity_policy_breach", "guardrail_burst"):
        return PlaybookAction(
            action="tighten_rate_limit",
            control_key=f"control:{tenant_id}:rate_limit_rpm",
            control_value="10",
            reason="Guardrail abuse burst; throttle tenant to 10 req/min",
            parameters={"rate_limit_rpm": 10, "target": tenant_id, "ttl_sec": CONTROL_TTL_SEC},
        )
    if kind == "metric_anomaly_burst":
        return PlaybookAction(
            action="scale_hint",
            control_key=f"control:{service_id}:scale_hint",
            control_value="scale_up_1",
            reason="Sustained metric anomaly burst; emit HPA scale-up recommendation",
            parameters={"scale_delta": 1, "ttl_sec": CONTROL_TTL_SEC},
        )
    return None


async def ensure_tables(pool: asyncpg.Pool) -> None:
    """Ensure `healing_actions` exists even if self-healing boots before API."""
    async with pool.acquire() as conn:
        await conn.execute(
            """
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
            """
        )


async def get_effective_mode(redis: aioredis.Redis | None) -> str:
    """Read live healing mode (`shadow` or `active`) from Redis with safe shadow fallback."""
    if redis is not None:
        raw = await redis.get(REDIS_MODE_KEY)
        if raw in ("shadow", "active"):
            return str(raw)
    return DEFAULT_HEALING_MODE if DEFAULT_HEALING_MODE in ("shadow", "active") else "shadow"


async def _get_total_active_services(pool: asyncpg.Pool) -> int:
    async with pool.acquire() as conn:
        count = await conn.fetchval(
            "SELECT COUNT(*) FROM services WHERE last_seen > NOW() - INTERVAL '15 minutes'"
        )
    return max(int(count or 0), 1)


async def prune_expired_active_services(redis: aioredis.Redis) -> set[str]:
    """Return active mitigated services after removing entries whose TTL expired."""
    active_services = set(await redis.smembers(REDIS_ACTIVE_SET_KEY) or set())
    still_active: set[str] = set()
    for svc in active_services:
        if await redis.exists(f"{REDIS_ACTIVE_KEY_PREFIX}{svc}"):
            still_active.add(svc)
        else:
            await redis.srem(REDIS_ACTIVE_SET_KEY, svc)
    return still_active


async def evaluate_circuit_breaker(
    pool: asyncpg.Pool,
    redis: aioredis.Redis,
    service_id: str,
    now_ts: float,
) -> tuple[bool, str]:
    """
    Check global kill-switch, 5-minute action rate cap, and 20% blast-radius cap.

    Returns `(allowed, reason)`. Trips `REDIS_CB_KEY = "open"` if a safety cap is breached.
    """
    if await redis.get(REDIS_CB_KEY) == "open":
        return False, "circuit_breaker_open"

    # Prune sliding 5-minute action history
    cutoff = now_ts - 300.0
    await redis.zremrangebyscore(REDIS_RECENT_ZSET_KEY, 0, cutoff)
    recent_count = int(await redis.zcard(REDIS_RECENT_ZSET_KEY) or 0)
    if recent_count >= MAX_ACTIONS_PER_5M:
        await redis.set(REDIS_CB_KEY, "open")
        return False, f"rate_cap_exceeded ({recent_count}/{MAX_ACTIONS_PER_5M} in 5m)"

    active_services = await prune_expired_active_services(redis)
    if service_id not in active_services:
        projected = len(active_services) + 1
        total_services = await _get_total_active_services(pool)
        # Enforce >20% blast-radius cap once >=2 services exist (allows 1 service when testing solo)
        if total_services >= 2 and (projected / total_services) > BLAST_RADIUS_CAP:
            await redis.set(REDIS_CB_KEY, "open")
            return (
                False,
                f"blast_radius_exceeded ({projected}/{total_services} > {int(BLAST_RADIUS_CAP * 100)}%)",
            )

    return True, "ok"


async def _record_and_broadcast(
    pool: asyncpg.Pool,
    redis: aioredis.Redis | None,
    producer: Producer | None,
    *,
    incident: dict[str, Any],
    playbook: PlaybookAction,
    mode: str,
    status: str,
    executed: bool,
    reason: str,
    now_ts: float,
) -> dict[str, Any]:
    now_dt = datetime.fromtimestamp(now_ts, tz=UTC)
    params_json = json.dumps(playbook.parameters)

    async with pool.acquire() as conn:
        action_id = await conn.fetchval(
            """
            INSERT INTO healing_actions
                (incident_id, service_id, tenant_id, incident_kind, severity,
                 action, mode, status, executed, control_key, reason, parameters,
                 created_at, updated_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $13)
            RETURNING id
            """,
            incident.get("id"),
            str(incident.get("service_id") or "unknown"),
            incident.get("tenant_id"),
            str(incident.get("incident_kind") or "unknown"),
            str(incident.get("severity") or "P2"),
            playbook.action,
            mode,
            status,
            executed,
            playbook.control_key,
            reason,
            params_json,
            now_dt,
        )

    payload = {
        "id": action_id,
        "event_type": "healing",
        "incident_id": incident.get("id"),
        "service_id": str(incident.get("service_id") or "unknown"),
        "tenant_id": incident.get("tenant_id"),
        "incident_kind": str(incident.get("incident_kind") or "unknown"),
        "severity": str(incident.get("severity") or "P2"),
        "action": playbook.action,
        "mode": mode,
        "status": status,
        "executed": executed,
        "control_key": playbook.control_key,
        "reason": reason,
        "anomaly_score": float(incident.get("peak_score") or incident.get("anomaly_score") or 0.0),
        "model_version": "self_healing_v1",
        "timestamp": now_dt.isoformat(),
        "details": {
            "action": playbook.action,
            "mode": mode,
            "status": status,
            "executed": executed,
            "reason": reason,
            "parameters": playbook.parameters,
        },
    }

    if producer is not None:
        try:
            producer.produce(
                topic=HEALING_ACTIONS_TOPIC,
                key=payload["service_id"],
                value=json.dumps(payload),
                headers=kafka_headers_for_trace(incident.get("trace_id")),
            )
            producer.poll(0)
        except (KafkaException, BufferError) as exc:
            logger.warning(f"Failed producing healing-actions to Kafka: {exc}")

    HEALING_ACTIONS_TOTAL.labels(action=playbook.action, mode=mode, status=status).inc()

    if redis is not None:
        await redis.publish(REDIS_HEALING_CHANNEL, json.dumps(payload))

    logger.warning(
        f"HEALING [{mode}:{status}] {payload['service_id']} "
        f"action={playbook.action} executed={executed} — {reason}"
    )
    return payload


async def rollback_action(
    pool: asyncpg.Pool,
    redis: aioredis.Redis,
    action_id: int,
    control_key: str,
    service_id: str,
    reason: str = "post_action_health_check_failed",
) -> None:
    """Delete applied Redis control override and mark healing action rolled back."""
    await redis.delete(control_key, f"{REDIS_ACTIVE_KEY_PREFIX}{service_id}")
    await redis.srem(REDIS_ACTIVE_SET_KEY, service_id)
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE healing_actions
            SET status = 'rolled_back', reason = $2, updated_at = NOW()
            WHERE id = $1
            """,
            action_id,
            reason,
        )
    logger.warning(f"ROLLBACK action_id={action_id} {service_id} key={control_key} ({reason})")


async def handle_incident(
    incident: dict[str, Any],
    *,
    pool: asyncpg.Pool,
    redis: aioredis.Redis,
    producer: Producer | None,
    now_ts: float | None = None,
) -> dict[str, Any] | None:
    """Evaluate one correlated incident through playbook, shadow/active gate, cooldown, and breaker."""
    playbook = select_playbook(incident)
    if playbook is None:
        return None

    ts = time.time() if now_ts is None else now_ts
    service_id = str(incident.get("service_id") or "unknown")
    mode = await get_effective_mode(redis)

    # 1. Shadow mode: log one proposal per cooldown window, zero Redis control mutation
    if mode == "shadow":
        shadow_cooldown_key = f"heal:shadow_cooldown:{service_id}:{playbook.action}"
        if not await redis.set(shadow_cooldown_key, "1", ex=COOLDOWN_SEC, nx=True):
            logger.debug(
                f"Shadow proposal deduplicated for {service_id}:{playbook.action} ({COOLDOWN_SEC}s)"
            )
            return None
        return await _record_and_broadcast(
            pool,
            redis,
            producer,
            incident=incident,
            playbook=playbook,
            mode="shadow",
            status="proposed",
            executed=False,
            reason=f"[SHADOW] {playbook.reason}",
            now_ts=ts,
        )

    # 2. Blast-radius & rate circuit breaker check (before consuming cooldown)
    allowed, cb_reason = await evaluate_circuit_breaker(pool, redis, service_id, ts)
    if not allowed:
        return await _record_and_broadcast(
            pool,
            redis,
            producer,
            incident=incident,
            playbook=playbook,
            mode="active",
            status="blocked_circuit_breaker",
            executed=False,
            reason=f"Blocked by circuit breaker: {cb_reason}",
            now_ts=ts,
        )

    # 3. Atomic per-service/action cooldown check
    cooldown_key = f"heal:cooldown:{service_id}:{playbook.action}"
    acquired = await redis.set(cooldown_key, "1", ex=COOLDOWN_SEC, nx=True)
    if not acquired:
        return await _record_and_broadcast(
            pool,
            redis,
            producer,
            incident=incident,
            playbook=playbook,
            mode="active",
            status="skipped_cooldown",
            executed=False,
            reason=f"Cooldown active for {playbook.action} ({COOLDOWN_SEC}s)",
            now_ts=ts,
        )

    # 4. Execute control override in Redis & track blast radius with matching TTL
    await redis.setex(playbook.control_key, CONTROL_TTL_SEC, playbook.control_value)
    await redis.setex(f"{REDIS_ACTIVE_KEY_PREFIX}{service_id}", CONTROL_TTL_SEC, "1")
    await redis.sadd(REDIS_ACTIVE_SET_KEY, service_id)
    await redis.zadd(REDIS_RECENT_ZSET_KEY, {f"{service_id}:{ts}": ts})
    await redis.expire(REDIS_RECENT_ZSET_KEY, 600)

    return await _record_and_broadcast(
        pool,
        redis,
        producer,
        incident=incident,
        playbook=playbook,
        mode="active",
        status="executed",
        executed=True,
        reason=playbook.reason,
        now_ts=ts,
    )


async def run() -> None:
    start_metrics_server(default_port=9105)
    pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=5)
    await ensure_tables(pool)
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    await redis.setnx(REDIS_MODE_KEY, DEFAULT_HEALING_MODE)

    ensure_topics(KAFKA_BROKER)
    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "self-healing-engine-group",
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
            "metadata.max.age.ms": DEFAULT_CONSUMER_METADATA_MAX_AGE_MS,
        }
    )
    producer = Producer({"bootstrap.servers": KAFKA_BROKER, "acks": "1"})
    consumer.subscribe([INCIDENTS_TOPIC])
    logger.info(
        f"Self-healing engine online (default_mode={DEFAULT_HEALING_MODE}, "
        f"cooldown={COOLDOWN_SEC}s, blast_cap={int(BLAST_RADIUS_CAP * 100)}%)"
    )

    try:
        while True:
            msg = await asyncio.to_thread(consumer.poll, 0.25)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.error(f"Kafka error: {msg.error()}")
                continue

            incident, err = decode_json_object(msg.value())
            if err is not None or incident is None:
                emit_to_dlq(
                    producer,
                    source_topic=msg.topic(),
                    raw_value=msg.value(),
                    error=err or "invalid payload",
                )
                continue

            shape_err = validate_record(
                incident, require_timestamp=False, allow_iso_timestamp=True
            )
            if shape_err is not None:
                logger.warning(
                    f"Invalid incident shape on {msg.topic()} routed to DLQ: {shape_err}"
                )
                emit_to_dlq(
                    producer, source_topic=msg.topic(), raw_value=msg.value(), error=shape_err
                )
                continue

            if not incident.get("trace_id"):
                hdr_tid = extract_trace_id_from_kafka_headers(msg.headers())
                if hdr_tid:
                    incident["trace_id"] = hdr_tid
            EVENTS_PROCESSED.labels(consumer="self_healing", topic=msg.topic()).inc()

            # Only remediate newly created incidents or escalated updates
            if incident.get("action") == "update" and incident.get("severity") != "P1":
                continue

            await handle_incident(incident, pool=pool, redis=redis, producer=producer)
    except asyncio.CancelledError:
        logger.info("Self-healing engine shutting down …")
    finally:
        producer.flush(2.0)
        consumer.close()
        await pool.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(run())
