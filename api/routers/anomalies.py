from typing import Annotated

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Query

from api.db import get_db

router = APIRouter(prefix="/anomalies", tags=["Anomalies"])


@router.get(
    "/",
    summary="List recent anomaly events",
    description="Returns anomaly events, optionally filtered by service. "
                "Ordered by timestamp descending.",
)
async def list_anomalies(
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    limit: int = Query(50, ge=1, le=500),
    service_id: str | None = Query(None),
    unacked_only: bool = Query(False),
):
    filters, params = [], []
    if service_id:
        params.append(service_id)
        filters.append(f"service_id = ${len(params)}")
    if unacked_only:
        filters.append("acknowledged = FALSE")

    where = f"WHERE {' AND '.join(filters)}" if filters else ""
    params.append(limit)

    rows = await db.fetch(
        f"""
        SELECT id, service_id, timestamp, event_type,
               anomaly_score, model_version, details, acknowledged, acknowledged_at
        FROM anomaly_events
        {where}
        ORDER BY timestamp DESC
        LIMIT ${len(params)}
        """,
        *params,
    )
    return [dict(r) for r in rows]


@router.post(
    "/{anomaly_id}/acknowledge",
    summary="Acknowledge an anomaly alert",
)
async def acknowledge(
    anomaly_id: int,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
):
    row = await db.fetchrow(
        """
        UPDATE anomaly_events
        SET acknowledged = TRUE, acknowledged_at = NOW()
        WHERE id = $1
        RETURNING id
        """,
        anomaly_id,
    )
    if not row:
        raise HTTPException(status_code=404, detail="Anomaly not found")
    return {"id": anomaly_id, "acknowledged": True}
