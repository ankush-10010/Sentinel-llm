"""
LogEmitter — publishes application log lines to Kafka `raw-logs` topic.
Each service emits a mix of normal and anomalous log lines.
The DistilBERT classifier will learn to distinguish these.
"""
import asyncio
import json
import logging
import os
import random
import time

from confluent_kafka import KafkaException, Producer

logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
TOPIC = "raw-logs"

# ── Log corpora ────────────────────────────────────────────────────────────────
# These mirror real application logs from FastAPI/Python services.
# DistilBERT fine-tuned on BGL will classify each line.

NORMAL_LOGS = [
    "GET /route 200 OK in 45ms",
    "GET /health 200 OK in 2ms",
    "Database query completed in 12ms — rows=150",
    "Cache hit for key route:delhi:100",
    "Worker pool: 4/10 threads active",
    "Processed 150 orders in zone=delhi in 1.2s",
    "Redis PING → PONG (2ms)",
    "OR-Tools solver converged in 0.8s for 100 orders",
    "Kafka producer: message delivered to raw-metrics partition 0 offset 14820",
    "Startup complete. Listening on 0.0.0.0:8000",
    "ALNS iteration 50/100 — cost improvement: 3.2%",
    "Connection pool: 2/10 connections in use",
    "JWT token validated for user_id=42",
]

ANOMALY_LOGS = [
    # These directly mirror BGL-style error patterns
    "ERROR: DB connection pool exhausted. Retry 3/3 failed.",
    "ERROR: Memory usage at 94%. GC pressure detected.",
    "ERROR: Connection timeout after 30s to postgres:5432",
    "CRITICAL: Circuit breaker OPEN for downstream service",
    "ERROR: OR-Tools solver timeout after 30s on 500-order set",
    "ERROR: Kafka producer queue full — dropping metrics events",
    "WARNING: Response time severely degraded: p95=4200ms (SLA=500ms)",
    "CRITICAL: OOM kill signal received — process memory limit exceeded",
    "ERROR: asyncpg.exceptions.TooManyConnectionsError: connection limit exceeded",
    "ERROR: uvicorn worker failed to respond within 30s — restarting",
    "CRITICAL: Redis connection refused — cache unavailable",
    "ERROR: ALNS failed to find feasible solution after 1000 iterations",
]


class LogEmitter:
    def __init__(self, service_id: str):
        self.service_id = service_id
        self.producer = Producer(
            {
                "bootstrap.servers": KAFKA_BROKER,
                "client.id": f"log-producer-{service_id}",
            }
        )
        # Natural anomaly rate in a healthy service (~4%)
        self.anomaly_rate = float(os.getenv("ANOMALY_RATE", "0.04"))

    async def start(self, interval: float = 2.0):
        """Emit one log event every 2 seconds."""
        logger.info(f"LogEmitter started → topic={TOPIC}")
        while True:
            try:
                self._emit()
            except (KafkaException, BufferError, OSError, TypeError, ValueError) as exc:
                logger.error(f"LogEmitter error: {exc}")
            await asyncio.sleep(interval)

    def _emit(self):
        is_anomaly = random.random() < self.anomaly_rate
        log_line = random.choice(ANOMALY_LOGS if is_anomaly else NORMAL_LOGS)

        event = {
            "service_id": self.service_id,
            "timestamp": time.time(),
            "log_line": log_line,
            "level": "ERROR" if is_anomaly else "INFO",
            # Ground truth label for evaluation / ML training data collection
            "true_label": "anomaly" if is_anomaly else "normal",
        }

        self.producer.produce(
            topic=TOPIC,
            key=self.service_id,
            value=json.dumps(event),
        )
        self.producer.poll(0)
