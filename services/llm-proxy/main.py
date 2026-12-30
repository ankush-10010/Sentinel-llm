"""
Closed-Loop LLM Gateway Proxy (`services/llm-proxy`).

OpenAI-compatible `/v1/chat/completions` and `/v1/agent/run` gateway that:
  1. Works immediately in built-in echo mode OR forwards to any OpenAI-compatible
     upstream (`UPSTREAM_LLM_URL`, e.g. local Ollama / Gemini / Groq).
  2. Actually reads & enforces Redis control keys written by `self-healing-engine`:
       - `control:{tenant_id}:rate_limit_rpm` -> returns HTTP 429
       - `control:{service_id}:active_model`  -> switches model on the next call
       - `control:{service_id}:max_steps`     -> caps agent tool recursion steps
       - `control:{service_id}:strict_pii_mask` -> redacts secrets/PII in logs & reply
  3. Emits correlated `llm-telemetry` and `raw-logs` events with W3C `traceparent`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import redis.asyncio as aioredis
from confluent_kafka import KafkaException, Producer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

try:
    from guardrail_prefilter import prefilter_log
except ImportError:
    prefilter_log = None  # type: ignore[assignment]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] llm-proxy: %(message)s")
logger = logging.getLogger(__name__)

SERVICE_ID = os.getenv("SERVICE_NAME", "llm-proxy")
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
UPSTREAM_LLM_URL = os.getenv("UPSTREAM_LLM_URL", "").rstrip("/")
UPSTREAM_API_KEY = os.getenv("UPSTREAM_API_KEY", "")
INLINE_PREFILTER_MODE = os.getenv("INLINE_PREFILTER_MODE", "enforce").lower()

MODEL_RATES = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "llama-3.1-8b": (0.00005, 0.00015),
    "claude-3-5-sonnet": (0.003, 0.015),
}
_REDACT_PATTERNS = (
    re.compile(r"\bsk-(?:live-|proj-)?[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
)


def mask_pii(text: str) -> str:
    """Redact common credentials, SSNs, and email addresses."""
    masked = text
    for pattern in _REDACT_PATTERNS:
        masked = pattern.sub("[REDACTED]", masked)
    return masked


def estimate_cost_usd(model_name: str, tokens_in: int, tokens_out: int) -> float:
    in_rate, out_rate = MODEL_RATES.get(model_name, (0.0001, 0.0002))
    return round((tokens_in / 1000.0) * in_rate + (tokens_out / 1000.0) * out_rate, 6)


def _trace_headers(trace_id: str) -> list[tuple[str, bytes]]:
    trace_hex = hashlib.sha256(trace_id.encode("utf-8")).hexdigest()[:32]
    span_hex = secrets.token_hex(8)
    return [
        ("traceparent", f"00-{trace_hex}-{span_hex}-01".encode()),
        ("x-trace-id", trace_id.encode("utf-8")),
    ]


class _KafkaBridge:
    def __init__(self, broker: str) -> None:
        self.producer: Producer | None = None
        try:
            self.producer = Producer(
                {"bootstrap.servers": broker, "client.id": f"proxy-{SERVICE_ID}", "acks": "1"}
            )
        except KafkaException as exc:
            logger.warning("Kafka producer unavailable (%s); continuing without Kafka emit", exc)

    def emit(self, topic: str, payload: dict[str, Any], trace_id: str) -> None:
        if self.producer is None:
            return
        try:
            self.producer.produce(
                topic=topic,
                key=SERVICE_ID,
                value=json.dumps(payload),
                headers=_trace_headers(trace_id),
            )
            self.producer.poll(0)
        except (KafkaException, BufferError) as exc:
            logger.warning("Kafka produce to %s failed: %s", topic, exc)

    def flush(self) -> None:
        if self.producer is not None:
            self.producer.flush(2.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    app.state.kafka = _KafkaBridge(KAFKA_BROKER)
    logger.info(
        "LLM Proxy %s online (mode=%s)",
        SERVICE_ID,
        f"upstream:{UPSTREAM_LLM_URL}" if UPSTREAM_LLM_URL else "echo",
    )
    yield
    app.state.kafka.flush()
    await app.state.redis.aclose()


app = FastAPI(
    title="SentinelAI Closed-Loop LLM Gateway Proxy",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str = "user"
    content: str


class ChatRequest(BaseModel):
    tenant_id: str = "tenant-acme"
    model: str = "gpt-4o-mini"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, ge=1, le=8192)


class AgentRequest(BaseModel):
    tenant_id: str = "tenant-acme"
    task: str = "Inspect alert backlog and summarize incidents."
    max_steps: int = Field(default=8, ge=1, le=30)
    simulate_loop: bool = False


async def _read_controls(tenant_id: str) -> dict[str, str]:
    """Read active Redis control overrides safely (fail-open if Redis is down)."""
    redis = app.state.redis
    keys = {
        "rate_limit_rpm": f"control:{tenant_id}:rate_limit_rpm",
        "active_model": f"control:{SERVICE_ID}:active_model",
        "max_steps": f"control:{SERVICE_ID}:max_steps",
        "strict_pii_mask": f"control:{SERVICE_ID}:strict_pii_mask",
        "scale_hint": f"control:{SERVICE_ID}:scale_hint",
    }
    found: dict[str, str] = {}
    try:
        for name, redis_key in keys.items():
            val = await redis.get(redis_key)
            if val is not None:
                found[name] = str(val)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis control lookup failed (fail-open): %s", exc)
    return found


async def _enforce_rate_limit(tenant_id: str, rpm_raw: str | None) -> str | None:
    if not rpm_raw:
        return None
    try:
        rpm_limit = max(int(rpm_raw), 1)
    except ValueError:
        return None
    bucket = int(time.time() // 60)
    rl_key = f"rl:{tenant_id}:{bucket}"
    try:
        count = int(await app.state.redis.incr(rl_key))
        if count == 1:
            await app.state.redis.expire(rl_key, 65)
        if count > rpm_limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit enforced by SentinelAI self-healing ({count}/{rpm_limit} rpm for {tenant_id})",
            )
        return f"rate_limit_rpm:{count}/{rpm_limit}"
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis rate-limit check failed (fail-open): %s", exc)
        return None


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service_id": SERVICE_ID,
        "backend": UPSTREAM_LLM_URL or "echo",
    }


@app.get("/controls/{tenant_id}")
async def inspect_controls(tenant_id: str):
    return {"service_id": SERVICE_ID, "tenant_id": tenant_id, "controls": await _read_controls(tenant_id)}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    t0 = time.perf_counter()
    trace_id = f"tr-{uuid.uuid4().hex[:12]}"
    controls = await _read_controls(req.tenant_id)
    mitigations: list[str] = []

    rl_note = await _enforce_rate_limit(req.tenant_id, controls.get("rate_limit_rpm"))
    if rl_note:
        mitigations.append(rl_note)

    model_used = req.model
    if controls.get("active_model"):
        model_used = controls["active_model"]
        mitigations.append(f"model_fallback:{model_used}")

    strict_mask = controls.get("strict_pii_mask", "").lower() == "true"
    if strict_mask:
        mitigations.append("strict_pii_mask")
    if controls.get("scale_hint"):
        mitigations.append(f"scale_hint:{controls['scale_hint']}")

    prompt_text = " ".join(m.content for m in req.messages)
    user_text = " ".join(m.content for m in req.messages if m.role == "user") or prompt_text

    # Inline sub-ms pre-flight guardrail runs BEFORE any bytes leave for the upstream LLM
    if INLINE_PREFILTER_MODE == "enforce" and prefilter_log is not None:
        pre = prefilter_log(user_text)
        if pre.decision == "flag" and pre.label == "prompt_injection":
            mitigations.append(f"inline_block:{pre.reason}")
            now = time.time()
            app.state.kafka.emit(
                "raw-logs",
                {
                    "service_id": SERVICE_ID,
                    "timestamp": now,
                    "level": "WARN",
                    "role": "user",
                    "blocked_inline": True,
                    "log_line": user_text[:512],
                    "true_label": "prompt_injection",
                    "trace_id": trace_id,
                    "tenant_id": req.tenant_id,
                },
                trace_id,
            )
            return JSONResponse(
                status_code=403,
                content={
                    "detail": f"Blocked inline by SentinelAI prefilter ({pre.reason})",
                    "label": pre.label,
                    "reason": pre.reason,
                    "trace_id": trace_id,
                    "mitigations_applied": mitigations,
                },
            )
        if pre.decision == "flag" and pre.label == "pii_leak":
            strict_mask = True
            mitigations.append(f"inline_pii_redact:{pre.reason}")

    safe_prompt = mask_pii(prompt_text) if strict_mask else prompt_text
    safe_user_prompt = mask_pii(user_text) if strict_mask else user_text
    outbound_messages = [
        {"role": m.role, "content": mask_pii(m.content) if strict_mask else m.content}
        for m in req.messages
    ]

    if UPSTREAM_LLM_URL:
        headers = {"Content-Type": "application/json"}
        if UPSTREAM_API_KEY:
            headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{UPSTREAM_LLM_URL}/chat/completions",
                headers=headers,
                json={
                    "model": model_used,
                    "messages": outbound_messages,
                    "max_tokens": req.max_tokens,
                },
            )
            if resp.status_code >= 400:
                raise HTTPException(
                    status_code=resp.status_code,
                    detail=f"Upstream LLM error ({resp.status_code}): {resp.text[:500]}",
                )
            upstream_body = resp.json()
        reply_text = str(upstream_body["choices"][0]["message"]["content"])
        tokens_in = int(
            upstream_body.get("usage", {}).get(
                "prompt_tokens", max(16, len(prompt_text.split()) * 2)
            )
        )
        tokens_out = int(
            upstream_body.get("usage", {}).get(
                "completion_tokens", max(8, len(reply_text.split()) * 2)
            )
        )
    else:
        reply_text = f"[echo:{model_used}] Received {len(safe_prompt)} chars for {req.tenant_id}."
        tokens_in = max(16, len(prompt_text.split()) * 2)
        tokens_out = min(req.max_tokens, max(12, len(reply_text.split()) * 2))

    if strict_mask:
        reply_text = mask_pii(reply_text)

    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    now = time.time()
    app.state.kafka.emit(
        "llm-telemetry",
        {
            "service_id": SERVICE_ID,
            "tenant_id": req.tenant_id,
            "trace_id": trace_id,
            "timestamp": now,
            "model_name": model_used,
            "endpoint": "/v1/chat/completions",
            "ttft_ms": ttft_ms,
            "tpot_ms": 12.0,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "context_fill_pct": round(min(100.0, (tokens_in + tokens_out) / 1280.0), 2),
            "cost_usd": estimate_cost_usd(model_used, tokens_in, tokens_out),
            "tool_calls": 0,
            "loop_depth": 0,
            "status": "ok",
            "true_label": "normal",
        },
        trace_id,
    )
    app.state.kafka.emit(
        "raw-logs",
        {
            "service_id": SERVICE_ID,
            "timestamp": now,
            "level": "INFO",
            "role": "user",
            "log_line": safe_user_prompt[:512],
            "true_label": "normal",
            "trace_id": trace_id,
            "tenant_id": req.tenant_id,
        },
        trace_id,
    )
    app.state.kafka.emit(
        "raw-logs",
        {
            "service_id": SERVICE_ID,
            "timestamp": time.time(),
            "level": "INFO",
            "role": "assistant",
            "log_line": reply_text[:512],
            "true_label": "normal",
            "trace_id": trace_id,
            "tenant_id": req.tenant_id,
        },
        trace_id,
    )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
        "trace_id": trace_id,
        "service_id": SERVICE_ID,
        "model": model_used,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}}],
        "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
        "mitigations_applied": mitigations,
    }


@app.post("/v1/agent/run")
async def run_agent(req: AgentRequest):
    trace_id = f"tr-{uuid.uuid4().hex[:12]}"
    controls = await _read_controls(req.tenant_id)
    mitigations: list[str] = []

    rl_note = await _enforce_rate_limit(req.tenant_id, controls.get("rate_limit_rpm"))
    if rl_note:
        mitigations.append(rl_note)

    requested_steps = req.max_steps + 10 if req.simulate_loop else min(3, req.max_steps)
    effective_cap = req.max_steps
    if controls.get("max_steps"):
        try:
            effective_cap = min(effective_cap, max(int(controls["max_steps"]), 1))
            mitigations.append(f"max_steps_capped:{effective_cap}")
        except ValueError:
            pass

    steps_executed = min(requested_steps, effective_cap) if req.simulate_loop else requested_steps
    loop_aborted = req.simulate_loop and steps_executed < requested_steps
    now = time.time()
    app.state.kafka.emit(
        "llm-telemetry",
        {
            "service_id": SERVICE_ID,
            "tenant_id": req.tenant_id,
            "trace_id": trace_id,
            "timestamp": now,
            "model_name": controls.get("active_model", "gpt-4o-mini"),
            "endpoint": "/v1/agent/run",
            "ttft_ms": 180.0,
            "tpot_ms": 16.0,
            "tokens_in": steps_executed * 600,
            "tokens_out": steps_executed * 140,
            "context_fill_pct": round(min(100.0, (steps_executed * 740) / 1280.0), 2),
            "cost_usd": estimate_cost_usd(
                controls.get("active_model", "gpt-4o-mini"),
                steps_executed * 600,
                steps_executed * 140,
            ),
            "tool_calls": steps_executed,
            "loop_depth": steps_executed,
            "status": "loop_aborted" if (req.simulate_loop or loop_aborted) else "ok",
            "true_label": "agent_loop" if req.simulate_loop else "normal",
        },
        trace_id,
    )
    log_line = (
        f"CRITICAL: Runaway agent recursion depth={steps_executed} exceeded max_steps={effective_cap}"
        if req.simulate_loop
        else f"POST /v1/agent/run 200 OK steps={steps_executed} tenant={req.tenant_id}"
    )
    app.state.kafka.emit(
        "raw-logs",
        {
            "service_id": SERVICE_ID,
            "timestamp": now,
            "level": "CRITICAL" if req.simulate_loop else "INFO",
            "log_line": log_line,
            "true_label": "agent_loop_error" if req.simulate_loop else "normal",
            "trace_id": trace_id,
            "tenant_id": req.tenant_id,
        },
        trace_id,
    )
    return {
        "service_id": SERVICE_ID,
        "trace_id": trace_id,
        "steps_executed": steps_executed,
        "requested_steps": requested_steps,
        "loop_aborted_by_healing": loop_aborted,
        "mitigations_applied": mitigations,
    }
