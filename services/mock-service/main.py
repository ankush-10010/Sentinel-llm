import asyncio
import json
import logging
import os
import random
import uuid
from contextlib import asynccontextmanager

import psutil
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from metrics_emitter import MetricsEmitter
from log_emitter import LogEmitter

# ── Logging setup ─────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"logs/{os.getenv('SERVICE_NAME', 'mock-service')}.log"),
    ],
)
logger = logging.getLogger(__name__)

# Unique ID per container instance
SERVICE_ID = os.getenv("SERVICE_NAME", "mock-service") + "-" + str(uuid.uuid4())[:8]


# ── Lifespan: start background emitters ──────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    metrics_task = asyncio.create_task(MetricsEmitter(SERVICE_ID).start())
    logs_task = asyncio.create_task(LogEmitter(SERVICE_ID).start())
    logger.info(f"Service {SERVICE_ID} online")
    yield
    metrics_task.cancel()
    logs_task.cancel()
    logger.info(f"Service {SERVICE_ID} shutting down")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="SentinelAI Mock Service",
    description="Simulated microservice monitored by SentinelAI",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class RouteRequest(BaseModel):
    orders: int
    zone: str = "delhi"
    algorithm: str = "ortools"   # "ortools" | "alns"


class RouteResponse(BaseModel):
    service_id: str
    orders_processed: int
    routes_computed: int
    algorithm_used: str
    duration_ms: float


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok", "service_id": SERVICE_ID}


@app.post("/route", response_model=RouteResponse, tags=["Routing"])
async def compute_route(req: RouteRequest):
    """
    Simulates a vehicle routing computation.
    Larger order counts → longer processing → higher CPU → anomaly candidate.
    """
    import time
    start = time.perf_counter()

    if req.orders > 400:
        logger.warning(f"Large order set requested: {req.orders} orders in {req.zone}")

    # Simulate CPU-bound work proportional to order count
    if req.algorithm == "alns":
        # ALNS is heavier: O(n^2) neighbourhood search
        _ = [i * j for i in range(req.orders) for j in range(min(req.orders, 50))]
        logger.info(f"ALNS phase complete for {req.orders} orders")
    else:
        await asyncio.sleep(req.orders * 0.002)   # OR-Tools: async-friendly

    duration_ms = (time.perf_counter() - start) * 1000

    return RouteResponse(
        service_id=SERVICE_ID,
        orders_processed=req.orders,
        routes_computed=max(1, req.orders // 50),
        algorithm_used=req.algorithm,
        duration_ms=round(duration_ms, 2),
    )


@app.post("/inject-anomaly", tags=["Demo"])
async def inject_anomaly(anomaly_type: str = "cpu_spike"):
    """
    Demo endpoint: triggers a REAL anomaly for SentinelAI to detect.
    SentinelAI should alert within ~2 seconds of calling this.

    anomaly_type options:
    - cpu_spike      : real CPU burst
    - memory_leak    : real memory allocation
    - latency_spike  : real response delay
    - error_flood    : real error log emission
    """
    if anomaly_type == "cpu_spike":
        logger.error(f"[ANOMALY INJECTED] CPU spike on {SERVICE_ID}")
        # Real CPU spike — not simulated
        [x ** 2 for x in range(8_000_000)]
        return {"injected": "cpu_spike", "service_id": SERVICE_ID}

    elif anomaly_type == "memory_leak":
        logger.error(f"[ANOMALY INJECTED] Memory allocation spike on {SERVICE_ID}")
        # Allocate 100MB
        _leak = [bytearray(1024 * 1024) for _ in range(100)]   # noqa: F841
        await asyncio.sleep(5)
        return {"injected": "memory_leak", "service_id": SERVICE_ID}

    elif anomaly_type == "latency_spike":
        logger.error(f"[ANOMALY INJECTED] Latency spike on {SERVICE_ID}")
        await asyncio.sleep(8)
        return {"injected": "latency_spike", "service_id": SERVICE_ID}

    elif anomaly_type == "error_flood":
        for _ in range(20):
            logger.error("DB connection pool exhausted. Retry 3/3 failed.")
            logger.error("Connection timeout after 30s to postgres:5432")
            logger.error("Circuit breaker OPEN for downstream service")
        return {"injected": "error_flood", "service_id": SERVICE_ID}

    raise HTTPException(status_code=400, detail=f"Unknown anomaly_type: {anomaly_type}")
