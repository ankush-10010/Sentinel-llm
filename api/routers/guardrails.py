from typing import Annotated

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Query

from api.db import get_db

router = APIRouter(prefix="/guardrails", tags=["Guardrails"])


@router.get(
    "/",
    summary="List recent LLM guardrail detections",
    description="Returns prompt injection, PII leak, toxicity, agent loop, and timeout alerts.",
)
async def list_guardrails(
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    limit: int = Query(50, ge=1, le=500),
    service_id: str | None = Query(None),
    label: str | None = Query(None),
    unacked_only: bool = Query(False),
):
    filters, params = [], []
    if service_id:
        params.append(service_id)
        filters.append(f"service_id = ${len(params)}")
    if label:
        params.append(label)
        filters.append(f"label = ${len(params)}")
    if unacked_only:
        filters.append("acknowledged = FALSE")

    where = f"WHERE {' AND '.join(filters)}" if filters else ""
    params.append(limit)

    rows = await db.fetch(
        f"""
        SELECT id, service_id, tenant_id, trace_id, timestamp, label,
               confidence, stage, reason, model_version, log_excerpt,
               acknowledged, acknowledged_at
        FROM guardrail_events
        {where}
        ORDER BY timestamp DESC
        LIMIT ${len(params)}
        """,
        *params,
    )
    return [dict(r) for r in rows]


@router.get(
    "/stats",
    summary="Guardrail detection summary by label and cascade stage (last 24h)",
)
async def guardrail_stats(db: Annotated[asyncpg.Connection, Depends(get_db)]):
    rows = await db.fetch(
        """
        SELECT
            label,
            stage,
            COUNT(*) AS total_events,
            ROUND(AVG(confidence)::numeric, 4) AS avg_confidence
        FROM guardrail_events
        WHERE timestamp > NOW() - INTERVAL '24 hours'
        GROUP BY label, stage
        ORDER BY total_events DESC
        """
    )
    return [dict(r) for r in rows]


@router.post(
    "/{event_id}/acknowledge",
    summary="Acknowledge a guardrail alert",
)
async def acknowledge_guardrail(
    event_id: int,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
):
    row = await db.fetchrow(
        """
        UPDATE guardrail_events
        SET acknowledged = TRUE, acknowledged_at = NOW()
        WHERE id = $1
        RETURNING id
        """,
        event_id,
    )
    if not row:
        raise HTTPException(status_code=404, detail="Guardrail event not found")
    return {"id": event_id, "acknowledged": True}
