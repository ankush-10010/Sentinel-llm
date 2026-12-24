from typing import Annotated

import asyncpg
from fastapi import APIRouter, Depends, Query

from api.db import get_db

router = APIRouter(prefix="/metrics", tags=["Metrics"])


@router.get(
    "/{service_id}",
    summary="Get recent metric readings for a service",
)
async def get_metrics(
    service_id: str,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    limit: int = Query(120, ge=1, le=3600),
):
    rows = await db.fetch(
        """
        SELECT service_id, timestamp, cpu_percent, memory_percent,
               memory_mb, host_cpu_percent, host_memory_percent
        FROM metrics_history
        WHERE service_id = $1
        ORDER BY timestamp DESC
        LIMIT $2
        """,
        service_id,
        limit,
    )
    # Return in chronological order for charting
    return [dict(r) for r in reversed(rows)]


@router.get(
    "/",
    summary="Get latest reading for each service (dashboard overview)",
)
async def get_latest_metrics(db: Annotated[asyncpg.Connection, Depends(get_db)]):
    rows = await db.fetch(
        """
        SELECT DISTINCT ON (service_id)
            service_id, timestamp, cpu_percent, memory_percent, memory_mb
        FROM metrics_history
        ORDER BY service_id, timestamp DESC
        """
    )
    return [dict(r) for r in rows]
