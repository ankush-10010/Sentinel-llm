"""
Incident Correlator — joins `anomaly-events` and `guardrail-events` over a bounded
sliding time window `[t - 30s, t + 30s]` keyed by `service_id` (and `trace_id`).

Promotes correlated signals or burst storms into single deduplicated P1/P2 incidents
persisted to PostgreSQL (`incidents`), emitted to Kafka (`correlated-incidents`), and
broadcast live to the dashboard via Redis Pub/Sub (`sentinel:incidents`).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import asyncpg
import redis.asyncio as aioredis
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

try:
    from pipeline.kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from pipeline.observability import (
        EVENTS_PROCESSED,
        INCIDENT_TTD_SECONDS,
        INCIDENTS_TOTAL,
        extract_trace_id_from_kafka_headers,
        kafka_headers_for_trace,
        start_metrics_server,
    )
    from pipeline.validation import decode_json_object, emit_to_dlq, validate_record
except ImportError:
    from kafka_utils import DEFAULT_CONSUMER_METADATA_MAX_AGE_MS, ensure_topics
    from observability import (
        EVENTS_PROCESSED,
        INCIDENT_TTD_SECONDS,
        INCIDENTS_TOTAL,
        extract_trace_id_from_kafka_headers,
        kafka_headers_for_trace,
        start_metrics_server,
    )
    from validation import decode_json_object, emit_to_dlq, validate_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] correlator: %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

CORRELATION_WINDOW_SEC = float(os.getenv("CORRELATION_WINDOW_SEC", "30"))
DEDUP_TTL_SEC = float(os.getenv("INCIDENT_DEDUP_TTL_SEC", "60"))
MAX_SERVICES = int(os.getenv("CORRELATOR_MAX_SERVICES", "5000"))
SERVICE_TTL_SEC = float(os.getenv("CORRELATOR_SERVICE_TTL_SEC", "900"))
BURST_MIN_EVENTS = int(os.getenv("CORRELATOR_BURST_MIN_EVENTS", "3"))
MAX_EVENTS_PER_STREAM = 64

INCIDENTS_TOPIC = "correlated-incidents"
REDIS_INCIDENTS_CHANNEL = "sentinel:incidents"

_SEVERITY_RANK = {"P3": 1, "P2": 2, "P1": 3}

_GUARDRAIL_KIND_MAP: dict[str, tuple[str, str]] = {
    "agent_loop_error": ("agent_loop_resource_exhaustion", "Runaway agent tool loop"),
    "provider_timeout": ("provider_timeout_latency", "Upstream LLM provider timeout / overflow"),
    "prompt_injection": ("prompt_injection_attack", "Prompt injection / jailbreak attempt"),
    "pii_leak": ("pii_leak_exposure", "PII / credential leak in LLM output"),
    "toxicity": ("toxicity_policy_breach", "Toxic content policy violation"),
}


def parse_event_timestamp(raw_ts: Any) -> float:
    """Parse epoch float/int or ISO-8601 timestamp string into UTC epoch seconds."""
    if isinstance(raw_ts, (int, float)):
        return float(raw_ts)
    if isinstance(raw_ts, str):
        normalized = raw_ts.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.timestamp()
        except ValueError:
            pass
    return time.time()


@dataclass
class _ServiceSlot:
    last_seen: float
    anomalies: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MAX_EVENTS_PER_STREAM))
    guardrails: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MAX_EVENTS_PER_STREAM))


class CorrelationBuffer:
    """Bounded LRU+TTL sliding-window buffer correlating metric and guardrail alerts."""

    def __init__(
        self,
        *,
        window_seconds: float = CORRELATION_WINDOW_SEC,
        dedup_ttl_seconds: float = DEDUP_TTL_SEC,
        max_services: int = MAX_SERVICES,
        ttl_seconds: float = SERVICE_TTL_SEC,
        burst_min_events: int = BURST_MIN_EVENTS,
    ) -> None:
        self.window_seconds = window_seconds
        self.dedup_ttl_seconds = dedup_ttl_seconds
        self.max_services = max_services
        self.ttl_seconds = ttl_seconds
        self.burst_min_events = burst_min_events

        self._services: OrderedDict[str, _ServiceSlot] = OrderedDict()
        # dedup_key -> (incident_id, severity, last_ts, event_count)
        self._active: OrderedDict[str, tuple[int | None, str, float, int]] = OrderedDict()

    def active_service_count(self) -> int:
        return len(self._services)

    def _evict_stale(self, now_ts: float) -> None:
        while self._services:
            _, slot = next(iter(self._services.items()))
            if (now_ts - slot.last_seen) > self.ttl_seconds or len(self._services) > self.max_services:
                self._services.popitem(last=False)
            else:
                break

        while self._active:
            _, (_, _, last_ts, _) = next(iter(self._active.items()))
            if (now_ts - last_ts) > self.dedup_ttl_seconds or len(self._active) > self.max_services * 2:
                self._active.popitem(last=False)
            else:
                break

    def _prune_window(self, buf: deque[dict[str, Any]], ref_ts: float) -> list[dict[str, Any]]:
        kept = [ev for ev in buf if abs(ref_ts - ev["_ts"]) <= self.window_seconds]
        buf.clear()
        buf.extend(kept)
        return kept

    def register_incident_id(self, dedup_key: str, incident_id: int) -> None:
        """Record database-assigned ID for active deduplication updates."""
        if dedup_key in self._active:
            _, severity, last_ts, count = self._active[dedup_key]
            self._active[dedup_key] = (incident_id, severity, last_ts, count)

    def ingest(self, topic: str, event: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """
        Ingest one `anomaly-events` or `guardrail-events` message.

        Returns `("create", candidate)` or `("update", candidate)` when a correlated
        incident or burst is triggered, or `None` if buffered without promoting.
        """
        service_id = str(event.get("service_id") or "unknown")
        ts = parse_event_timestamp(event.get("timestamp"))
        score = float(event.get("anomaly_score") or event.get("confidence") or 0.0)
        normalized = dict(event)
        normalized["_ts"] = ts
        normalized["_score"] = score

        slot = self._services.get(service_id)
        if slot is None:
            slot = _ServiceSlot(last_seen=ts)
            self._services[service_id] = slot
        else:
            if (slot.last_seen - ts) > self.window_seconds:
                return None
            slot.last_seen = max(slot.last_seen, ts)
            self._services.move_to_end(service_id)

        is_guardrail = topic == "guardrail-events" or event.get("event_type") == "guardrail"
        if is_guardrail:
            slot.guardrails.append(normalized)
        else:
            slot.anomalies.append(normalized)

        ref_ts = slot.last_seen
        self._evict_stale(ref_ts)
        anomalies = self._prune_window(slot.anomalies, ref_ts)
        guardrails = self._prune_window(slot.guardrails, ref_ts)

        candidate = self._evaluate(service_id, anomalies, guardrails, ref_ts)
        if candidate is None:
            return None

        dedup_key = f"{service_id}:{candidate['incident_kind']}"
        existing = self._active.get(dedup_key)
        if existing is not None and (ref_ts - existing[2]) <= self.dedup_ttl_seconds:
            inc_id, prev_sev, _, prev_count = existing
            new_sev = (
                candidate["severity"]
                if _SEVERITY_RANK[candidate["severity"]] >= _SEVERITY_RANK[prev_sev]
                else prev_sev
            )
            new_count = prev_count + 1
            self._active[dedup_key] = (inc_id, new_sev, ref_ts, new_count)
            self._active.move_to_end(dedup_key)
            candidate["id"] = inc_id
            candidate["severity"] = new_sev
            candidate["event_count"] = new_count
            candidate["dedup_key"] = dedup_key
            return ("update", candidate)

        self._active[dedup_key] = (None, candidate["severity"], ref_ts, candidate["event_count"])
        candidate["dedup_key"] = dedup_key
        return ("create", candidate)

    def _evaluate(
        self,
        service_id: str,
        anomalies: list[dict[str, Any]],
        guardrails: list[dict[str, Any]],
        ref_ts: float,
    ) -> dict[str, Any] | None:
        all_events = [*anomalies, *guardrails]
        if not all_events:
            return None

        if anomalies and guardrails:
            # Prefer exact trace_id match when present across streams
            anom_traces = {str(a["trace_id"]) for a in anomalies if a.get("trace_id")}
            guard_traces = {str(g["trace_id"]) for g in guardrails if g.get("trace_id")}
            shared_traces = anom_traces & guard_traces
            trace_id = next(iter(shared_traces), None)

            scoped_anomalies = anomalies
            scoped_guardrails = guardrails
            excluded_background = 0

            if shared_traces and trace_id is not None:
                scoped_anomalies = [a for a in anomalies if str(a.get("trace_id") or "") == trace_id]
                scoped_guardrails = [g for g in guardrails if str(g.get("trace_id") or "") == trace_id]
                excluded_background = (len(anomalies) - len(scoped_anomalies)) + (
                    len(guardrails) - len(scoped_guardrails)
                )
            else:
                traced_guards = [g for g in guardrails if g.get("trace_id")]
                if traced_guards:
                    # Exclude unrelated untraced toxicity chatter from traced incidents
                    kept_guards = [
                        g
                        for g in guardrails
                        if g.get("trace_id")
                        or str(g.get("label") or g.get("details", {}).get("label") or "") != "toxicity"
                    ]
                    if kept_guards:
                        excluded_background = len(guardrails) - len(kept_guards)
                        scoped_guardrails = kept_guards
                trace_id = next(
                    (
                        str(e["trace_id"])
                        for e in reversed([*scoped_anomalies, *scoped_guardrails])
                        if e.get("trace_id")
                    ),
                    None,
                )

            scoped_all = [*scoped_anomalies, *scoped_guardrails]
            top_guard = max(scoped_guardrails, key=lambda g: g["_score"])
            top_anom = max(scoped_anomalies, key=lambda a: a["_score"])
            label = str(top_guard.get("label") or top_guard.get("details", {}).get("label") or "unknown")
            incident_kind, root_phrase = _GUARDRAIL_KIND_MAP.get(
                label, ("correlated_anomaly", "Correlated metric and guardrail anomaly")
            )
            raw_peak = max(top_guard["_score"], top_anom["_score"])
            peak_score = min(1.0, raw_peak + (0.1 if shared_traces else 0.0))
            severity = "P1" if (shared_traces or peak_score >= 0.85) else "P2"

            detectors = sorted({str(e.get("model_version", "unknown")) for e in scoped_all})
            summary = (
                f"{root_phrase} correlated with {top_anom.get('model_version', 'metric')} "
                f"anomaly (score={top_anom['_score']:.2f})"
            )
            if shared_traces:
                summary += f" on trace_id={trace_id}"

            tenant_id = next((str(e["tenant_id"]) for e in reversed(scoped_all) if e.get("tenant_id")), None)
            return {
                "service_id": service_id,
                "tenant_id": tenant_id,
                "trace_id": trace_id,
                "incident_kind": incident_kind,
                "severity": severity,
                "status": "open",
                "summary": summary,
                "peak_score": round(peak_score, 4),
                "event_count": len(scoped_all),
                "first_seen": min(e["_ts"] for e in scoped_all),
                "last_seen": ref_ts,
                "evidence": {
                    "detectors": detectors,
                    "metric_events": len(scoped_anomalies),
                    "guardrail_events": len(scoped_guardrails),
                    "shared_trace_id": bool(shared_traces),
                    "unmatched_background_excluded": excluded_background,
                    "top_guardrail_label": label,
                    "top_metric_model": str(top_anom.get("model_version", "unknown")),
                    "sample_excerpt": str(top_guard.get("details", {}).get("excerpt", ""))[:200],
                },
            }

        if len(anomalies) >= self.burst_min_events:
            peak_score = max(a["_score"] for a in anomalies)
            detectors = sorted({str(a.get("model_version", "unknown")) for a in anomalies})
            return {
                "service_id": service_id,
                "tenant_id": None,
                "trace_id": None,
                "incident_kind": "metric_anomaly_burst",
                "severity": "P1" if peak_score >= 0.95 else "P2",
                "status": "open",
                "summary": (
                    f"Sustained metric anomaly burst ({len(anomalies)} events in "
                    f"{int(self.window_seconds)}s) from {', '.join(detectors)}"
                ),
                "peak_score": round(peak_score, 4),
                "event_count": len(anomalies),
                "first_seen": min(a["_ts"] for a in anomalies),
                "last_seen": ref_ts,
                "evidence": {
                    "detectors": detectors,
                    "metric_events": len(anomalies),
                    "guardrail_events": 0,
                    "shared_trace_id": False,
                },
            }

        if len(guardrails) >= self.burst_min_events:
            top_guard = max(guardrails, key=lambda g: g["_score"])
            label = str(top_guard.get("label") or top_guard.get("details", {}).get("label") or "unknown")
            peak_score = top_guard["_score"]
            tenant_id = next((str(g["tenant_id"]) for g in reversed(guardrails) if g.get("tenant_id")), None)
            return {
                "service_id": service_id,
                "tenant_id": tenant_id,
                "trace_id": next((str(g["trace_id"]) for g in reversed(guardrails) if g.get("trace_id")), None),
                "incident_kind": "guardrail_burst",
                "severity": "P1" if label in ("pii_leak", "prompt_injection") else "P2",
                "status": "open",
                "summary": (
                    f"Repeated {label} guardrail burst ({len(guardrails)} events in "
                    f"{int(self.window_seconds)}s)"
                ),
                "peak_score": round(peak_score, 4),
                "event_count": len(guardrails),
                "first_seen": min(g["_ts"] for g in guardrails),
                "last_seen": ref_ts,
                "evidence": {
                    "detectors": sorted({str(g.get("model_version", "unknown")) for g in guardrails}),
                    "metric_events": 0,
                    "guardrail_events": len(guardrails),
                    "shared_trace_id": False,
                    "top_guardrail_label": label,
                    "sample_excerpt": str(top_guard.get("details", {}).get("excerpt", ""))[:200],
                },
            }

        return None


async def ensure_tables(pool: asyncpg.Pool) -> None:
    """Ensure `incidents` table exists even when correlator starts before API."""
    async with pool.acquire() as conn:
        await conn.execute(
            """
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
            """
        )


async def emit_incident(
    pool: asyncpg.Pool,
    redis: aioredis.Redis | None,
    producer: Producer | None,
    correlator: CorrelationBuffer,
    action: str,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Persist or update incident in PostgreSQL, produce to Kafka, and publish to Redis."""
    first_dt = datetime.fromtimestamp(candidate["first_seen"], tz=UTC)
    last_dt = datetime.fromtimestamp(candidate["last_seen"], tz=UTC)
    evidence_json = json.dumps(candidate["evidence"])

    incident_id = candidate.get("id")
    async with pool.acquire() as conn:
        if action == "update" and incident_id is not None:
            updated_id = await conn.fetchval(
                """
                UPDATE incidents
                SET severity = $2,
                    summary = $3,
                    peak_score = GREATEST(peak_score, $4),
                    event_count = $5,
                    last_seen = $6,
                    evidence = $7
                WHERE id = $1
                RETURNING id
                """,
                incident_id,
                candidate["severity"],
                candidate["summary"],
                float(candidate["peak_score"]),
                int(candidate["event_count"]),
                last_dt,
                evidence_json,
            )
            if updated_id is None:
                action = "create"
            else:
                incident_id = updated_id

        if action == "create" or incident_id is None:
            incident_id = await conn.fetchval(
                """
                INSERT INTO incidents
                    (service_id, tenant_id, trace_id, incident_kind, severity, status,
                     summary, peak_score, event_count, first_seen, last_seen, evidence)
                VALUES ($1, $2, $3, $4, $5, 'open', $6, $7, $8, $9, $10, $11)
                RETURNING id
                """,
                candidate["service_id"],
                candidate.get("tenant_id"),
                candidate.get("trace_id"),
                candidate["incident_kind"],
                candidate["severity"],
                candidate["summary"],
                float(candidate["peak_score"]),
                int(candidate["event_count"]),
                first_dt,
                last_dt,
                evidence_json,
            )
            correlator.register_incident_id(candidate["dedup_key"], int(incident_id))

    payload = {
        "id": incident_id,
        "action": action,
        "event_type": "incident",
        "service_id": candidate["service_id"],
        "tenant_id": candidate.get("tenant_id"),
        "trace_id": candidate.get("trace_id"),
        "incident_kind": candidate["incident_kind"],
        "severity": candidate["severity"],
        "status": candidate["status"],
        "summary": candidate["summary"],
        "anomaly_score": candidate["peak_score"],
        "peak_score": candidate["peak_score"],
        "event_count": candidate["event_count"],
        "first_seen": first_dt.isoformat(),
        "last_seen": last_dt.isoformat(),
        "timestamp": last_dt.isoformat(),
        "model_version": "incident_correlator_v1",
        "details": candidate["evidence"],
    }

    if producer is not None:
        try:
            producer.produce(
                topic=INCIDENTS_TOPIC,
                key=str(candidate["service_id"]),
                value=json.dumps(payload),
                headers=kafka_headers_for_trace(candidate.get("trace_id")),
            )
            producer.poll(0)
        except (KafkaException, BufferError) as exc:
            logger.warning(f"Failed producing correlated-incidents to Kafka: {exc}")

    if action == "create":
        INCIDENTS_TOTAL.labels(
            severity=candidate["severity"], incident_kind=candidate["incident_kind"]
        ).inc()
        ttd = max(0.0, time.time() - float(candidate["first_seen"]))
        INCIDENT_TTD_SECONDS.observe(ttd)

    if redis is not None:
        await redis.publish(REDIS_INCIDENTS_CHANNEL, json.dumps(payload))

    logger.warning(
        f"INCIDENT ({action}) [{candidate['severity']}] {candidate['service_id']} "
        f"{candidate['incident_kind']} count={candidate['event_count']} — {candidate['summary']}"
    )
    return payload


async def handle_event(
    topic: str,
    event: dict[str, Any],
    *,
    correlator: CorrelationBuffer,
    pool: asyncpg.Pool,
    redis: aioredis.Redis | None,
    producer: Producer | None,
) -> dict[str, Any] | None:
    """Ingest one alert event and persist/broadcast if correlated."""
    result = correlator.ingest(topic, event)
    if result is None:
        return None
    action, candidate = result
    return await emit_incident(pool, redis, producer, correlator, action, candidate)


async def run() -> None:
    start_metrics_server(default_port=9104)
    pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=5)
    await ensure_tables(pool)
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    correlator = CorrelationBuffer()

    ensure_topics(KAFKA_BROKER)
    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BROKER,
            "group.id": "incident-correlator-group",
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
            "metadata.max.age.ms": DEFAULT_CONSUMER_METADATA_MAX_AGE_MS,
        }
    )
    producer = Producer({"bootstrap.servers": KAFKA_BROKER, "acks": "1"})
    consumer.subscribe(["anomaly-events", "guardrail-events"])
    logger.info(
        f"Incident correlator started (window=±{CORRELATION_WINDOW_SEC:.0f}s, "
        f"dedup={DEDUP_TTL_SEC:.0f}s, burst>={BURST_MIN_EVENTS})"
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

            event, err = decode_json_object(msg.value())
            if err is not None or event is None:
                emit_to_dlq(
                    producer,
                    source_topic=msg.topic(),
                    raw_value=msg.value(),
                    error=err or "invalid payload",
                )
                continue

            shape_err = validate_record(
                event, require_timestamp=False, allow_iso_timestamp=True
            )
            if shape_err is not None:
                logger.warning(f"Invalid event shape on {msg.topic()} routed to DLQ: {shape_err}")
                emit_to_dlq(
                    producer, source_topic=msg.topic(), raw_value=msg.value(), error=shape_err
                )
                continue

            if not event.get("trace_id"):
                hdr_tid = extract_trace_id_from_kafka_headers(msg.headers())
                if hdr_tid:
                    event["trace_id"] = hdr_tid
            EVENTS_PROCESSED.labels(consumer="incident_correlator", topic=msg.topic()).inc()

            await handle_event(
                msg.topic(),
                event,
                correlator=correlator,
                pool=pool,
                redis=redis,
                producer=producer,
            )
    except asyncio.CancelledError:
        logger.info("Incident correlator shutting down …")
    finally:
        producer.flush(2.0)
        consumer.close()
        await pool.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(run())
