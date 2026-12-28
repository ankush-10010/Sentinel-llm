"""
SentinelAI API — FastAPI application.

Exposes REST endpoints + a WebSocket for the React dashboard.
OpenAPI/Swagger UI auto-generated at /docs.
"""
import logging
import os
from contextlib import asynccontextmanager

import asyncpg
import redis.asyncio as aioredis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.db import create_tables
from api.observability import observability_middleware
from api.observability import router as observability_router
from api.routers import (
    ab_test,
    anomalies,
    feedback,
    guardrails,
    healing,
    health,
    incidents,
    logs,
    metrics,
    services,
    ws,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://sentinel:sentinel@localhost:5432/sentinelai"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────
    app.state.db_pool = await asyncpg.create_pool(
        DATABASE_URL, min_size=2, max_size=10
    )
    app.state.redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    await create_tables(app.state.db_pool)
    logger.info("SentinelAI API online")

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────
    await ws.stop_pubsub_listener()
    await app.state.db_pool.close()
    await app.state.redis.aclose()
    logger.info("SentinelAI API offline")


app = FastAPI(
    title="SentinelAI API",
    description=(
        "Real-time AIOps anomaly detection platform. "
        "Monitors multiple microservices via Kafka-ingested telemetry, "
        "scores events with ML models, and streams alerts via WebSocket."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://sentinelai.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.middleware("http")(observability_middleware)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(health.router)
app.include_router(observability_router)
app.include_router(services.router, prefix="/api/v1")
app.include_router(metrics.router, prefix="/api/v1")
app.include_router(anomalies.router, prefix="/api/v1")
app.include_router(guardrails.router, prefix="/api/v1")
app.include_router(incidents.router, prefix="/api/v1")
app.include_router(healing.router, prefix="/api/v1")
app.include_router(logs.router, prefix="/api/v1")
app.include_router(ab_test.router, prefix="/api/v1")
app.include_router(feedback.router, prefix="/api/v1")
app.include_router(ws.router)
