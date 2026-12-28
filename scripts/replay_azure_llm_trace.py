"""
Azure LLM Inference Trace Replayer.

Downloads real production LLM arrival/token rows from Microsoft's AzurePublicDataset
(falling back cleanly to Azure-calibrated statistics if offline/rate-limited) and
streams correlated `llm-telemetry` events to Kafka.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import secrets
import time
import urllib.request
import uuid
from typing import Any

AZURE_TRACE_URLS = (
    (
        "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
        "data/AzureLLMInferenceTrace_conv.csv"
    ),
    (
        "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
        "data/AzureLLMInferenceTrace_code.csv"
    ),
)
TENANTS = ("tenant-acme", "tenant-fin", "tenant-dev", "tenant-support")
MODELS = (
    ("gpt-4o-mini", 0.00015, 0.0006),
    ("llama-3.1-8b", 0.00005, 0.00015),
    ("claude-3-5-sonnet", 0.003, 0.015),
)


def _estimate_cost(model_name: str, tokens_in: int, tokens_out: int) -> float:
    for name, in_rate, out_rate in MODELS:
        if name == model_name:
            return round((tokens_in / 1000.0) * in_rate + (tokens_out / 1000.0) * out_rate, 6)
    return round((tokens_in + tokens_out) * 0.000001, 6)


def fetch_azure_rows(limit: int) -> tuple[list[dict[str, Any]], str]:
    """Fetch real Azure LLM trace rows or return a deterministic calibrated fallback."""
    for url in AZURE_TRACE_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SentinelAI-Replayer/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            reader = csv.DictReader(io.StringIO(body))
            rows: list[dict[str, Any]] = []
            for row in reader:
                ctx = int(float(row.get("ContextTokens") or row.get("context_tokens") or 0))
                gen = int(float(row.get("GeneratedTokens") or row.get("generated_tokens") or 0))
                if ctx <= 0 and gen <= 0:
                    continue
                rows.append({"tokens_in": ctx, "tokens_out": gen, "raw_ts": row.get("TIMESTAMP", "")})
                if len(rows) >= limit:
                    break
            if rows:
                return rows, url
        except (OSError, ValueError):
            continue

    # Calibrated Azure-like fallback (log-normal context/generated lengths)
    import math
    import random

    rng = random.Random(42)
    fallback_rows = []
    for _ in range(limit):
        ctx = max(64, int(math.exp(rng.gauss(7.1, 0.9))))
        gen = max(16, int(math.exp(rng.gauss(5.2, 0.7))))
        fallback_rows.append({"tokens_in": min(ctx, 128_000), "tokens_out": min(gen, 4096), "raw_ts": ""})
    return fallback_rows, "azure-calibrated-fallback"


def build_telemetry_event(row: dict[str, Any], index: int, service_id: str) -> dict[str, Any]:
    """Convert one Azure trace row into a SentinelAI `llm-telemetry` payload."""
    tenant_id = TENANTS[index % len(TENANTS)]
    model_name = MODELS[index % len(MODELS)][0]
    tokens_in = int(row["tokens_in"])
    tokens_out = int(row["tokens_out"])
    ctx_pct = round(min(100.0, (tokens_in + tokens_out) / 1280.0), 2)
    is_overflow = tokens_in + tokens_out > 120_000
    ttft_ms = round(90.0 + min(tokens_in, 128_000) * 0.015, 2)
    tpot_ms = round(10.0 + (tokens_out / 500.0) * 6.0, 2)
    status = "context_overflow" if is_overflow else "ok"
    return {
        "service_id": service_id,
        "tenant_id": tenant_id,
        "trace_id": f"az-{uuid.uuid4().hex[:12]}",
        "timestamp": time.time(),
        "model_name": model_name,
        "endpoint": "/v1/chat/completions",
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "context_fill_pct": ctx_pct,
        "cost_usd": _estimate_cost(model_name, tokens_in, tokens_out),
        "tool_calls": 0,
        "loop_depth": 0,
        "status": status,
        "true_label": "context_overflow" if is_overflow else "normal",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Azure LLM Inference Trace into Kafka.")
    parser.add_argument("--broker", default=os.getenv("KAFKA_BROKER", "localhost:9092"))
    parser.add_argument("--topic", default="llm-telemetry")
    parser.add_argument("--service-id", default="azure-replay-gateway")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows, source = fetch_azure_rows(args.limit)
    print(f"Loaded {len(rows)} rows from {source}")

    if args.dry_run:
        sample = build_telemetry_event(rows[0], 0, args.service_id)
        print(json.dumps(sample, indent=2))
        return

    from confluent_kafka import Producer

    producer = Producer({"bootstrap.servers": args.broker, "acks": "1", "linger.ms": 5})
    interval = 1.0 / max(args.rate_hz, 0.1)
    for idx, row in enumerate(rows):
        event = build_telemetry_event(row, idx, args.service_id)
        tid = event["trace_id"]
        traceparent = (
            f"00-{hashlib.sha256(tid.encode('utf-8')).hexdigest()[:32]}"
            f"-{secrets.token_hex(8)}-01"
        )
        producer.produce(
            topic=args.topic,
            key=args.service_id,
            value=json.dumps(event),
            headers=[("traceparent", traceparent.encode()), ("x-trace-id", tid.encode())],
        )
        producer.poll(0)
        time.sleep(interval)
    producer.flush(5.0)
    print(f"Replayed {len(rows)} events to Kafka topic '{args.topic}' on {args.broker}")


if __name__ == "__main__":
    main()
