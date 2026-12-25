"""
LLMEmitter — publishes event-driven & background LLM/AI-agent telemetry
to Kafka `llm-telemetry` topic.
"""
import asyncio
import hashlib
import json
import logging
import os
import random
import secrets
import time
import uuid

from confluent_kafka import KafkaException, Producer

logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
TOPIC = "llm-telemetry"

TENANTS = ("tenant-acme", "tenant-fin", "tenant-dev", "tenant-support")
MODELS = (
    ("gpt-4o-mini", 0.00015, 0.0006),
    ("llama-3.1-8b", 0.00005, 0.00015),
    ("claude-3-5-sonnet", 0.003, 0.015),
)


def estimate_cost_usd(model_name: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate request USD cost from per-1K token pricing."""
    for name, in_rate, out_rate in MODELS:
        if name == model_name:
            return round((tokens_in / 1000.0) * in_rate + (tokens_out / 1000.0) * out_rate, 6)
    return round((tokens_in + tokens_out) * 0.000001, 6)


class LLMEmitter:
    def __init__(self, service_id: str) -> None:
        self.service_id = service_id
        self.producer = Producer(
            {
                "bootstrap.servers": KAFKA_BROKER,
                "client.id": f"llm-producer-{service_id}",
                "acks": "1",
                "linger.ms": 5,
            }
        )
        self.anomaly_rate = float(os.getenv("ANOMALY_RATE", "0.04"))

    async def start(self, interval: float = 1.5) -> None:
        """Emit periodic simulated LLM gateway telemetry."""
        logger.info(f"LLMEmitter started → topic={TOPIC}")
        while True:
            try:
                self._emit_background_event()
            except (KafkaException, BufferError, OSError, TypeError, ValueError) as exc:
                logger.error(f"LLMEmitter error: {exc}")
            await asyncio.sleep(interval)

    def emit_event(
        self,
        *,
        tenant_id: str,
        trace_id: str,
        model_name: str,
        endpoint: str,
        ttft_ms: float,
        tpot_ms: float,
        tokens_in: int,
        tokens_out: int,
        context_fill_pct: float,
        tool_calls: int = 0,
        loop_depth: int = 0,
        status: str = "ok",
        true_label: str = "normal",
    ) -> dict:
        """Emit a single event-driven LLM telemetry payload to Kafka."""
        event = {
            "service_id": self.service_id,
            "tenant_id": tenant_id,
            "trace_id": trace_id,
            "timestamp": time.time(),
            "model_name": model_name,
            "endpoint": endpoint,
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "context_fill_pct": round(context_fill_pct, 2),
            "cost_usd": estimate_cost_usd(model_name, tokens_in, tokens_out),
            "tool_calls": tool_calls,
            "loop_depth": loop_depth,
            "status": status,
            "true_label": true_label,
        }
        headers = [
            (
                "traceparent",
                f"00-{hashlib.sha256(trace_id.encode('utf-8')).hexdigest()[:32]}-{secrets.token_hex(8)}-01".encode(),
            ),
            ("x-trace-id", trace_id.encode("utf-8")),
        ]
        self.producer.produce(
            topic=TOPIC,
            key=self.service_id,
            value=json.dumps(event),
            headers=headers,
        )
        self.producer.poll(0)
        return event

    def _emit_background_event(self) -> None:
        tenant_id = random.choice(TENANTS)
        model_name, _, _ = random.choice(MODELS)
        trace_id = f"tr-{uuid.uuid4().hex[:12]}"
        is_anomaly = random.random() < self.anomaly_rate

        if not is_anomaly:
            tokens_in = random.randint(120, 1800)
            tokens_out = random.randint(40, 420)
            self.emit_event(
                tenant_id=tenant_id,
                trace_id=trace_id,
                model_name=model_name,
                endpoint="/v1/chat/completions",
                ttft_ms=random.uniform(75.0, 260.0),
                tpot_ms=random.uniform(8.0, 24.0),
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                context_fill_pct=(tokens_in + tokens_out) / 1280.0,
                tool_calls=random.randint(0, 3),
                loop_depth=random.randint(0, 3),
                status="ok",
                true_label="normal",
            )
            return

        kind = random.choice(("ttft_spike", "agent_loop", "context_overflow"))
        if kind == "ttft_spike":
            self.emit_event(
                tenant_id=tenant_id,
                trace_id=trace_id,
                model_name=model_name,
                endpoint="/v1/chat/completions",
                ttft_ms=random.uniform(3500.0, 9500.0),
                tpot_ms=random.uniform(55.0, 120.0),
                tokens_in=900,
                tokens_out=220,
                context_fill_pct=0.88,
                status="timeout",
                true_label="ttft_spike",
            )
        elif kind == "agent_loop":
            steps = random.randint(12, 22)
            self.emit_event(
                tenant_id=tenant_id,
                trace_id=trace_id,
                model_name=model_name,
                endpoint="/v1/agent/run",
                ttft_ms=random.uniform(300.0, 900.0),
                tpot_ms=random.uniform(18.0, 45.0),
                tokens_in=steps * 1400,
                tokens_out=steps * 320,
                context_fill_pct=min(98.0, (steps * 1720) / 1280.0),
                tool_calls=steps,
                loop_depth=steps,
                status="loop_aborted",
                true_label="agent_loop",
            )
        else:
            self.emit_event(
                tenant_id=tenant_id,
                trace_id=trace_id,
                model_name=model_name,
                endpoint="/v1/chat/completions",
                ttft_ms=random.uniform(900.0, 2200.0),
                tpot_ms=random.uniform(25.0, 60.0),
                tokens_in=126_500,
                tokens_out=1_500,
                context_fill_pct=100.0,
                status="context_overflow",
                true_label="context_overflow",
            )
