from typing import Annotated

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Query

from api.db import get_db

router = APIRouter(prefix="/incidents", tags=["Incidents"])


@router.get(
    "/",
    summary="List correlated incidents",
    description="Returns deduplicated P1/P2/P3 incidents built from correlated metrics and logs.",
)
async def list_incidents(
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    limit: int = Query(50, ge=1, le=500),
    service_id: str | None = Query(None),
    severity: str | None = Query(None),
    status: str | None = Query(None),
):
    filters, params = [], []
    if service_id:
        params.append(service_id)
        filters.append(f"service_id = ${len(params)}")
    if severity:
        params.append(severity.upper())
        filters.append(f"severity = ${len(params)}")
    if status:
        params.append(status.lower())
        filters.append(f"status = ${len(params)}")

    where = f"WHERE {' AND '.join(filters)}" if filters else ""
    params.append(limit)

    rows = await db.fetch(
        f"""
        SELECT id, service_id, tenant_id, trace_id, incident_kind, severity, status,
               summary, peak_score, event_count, first_seen, last_seen, evidence,
               acknowledged_at, resolved_at
        FROM incidents
        {where}
        ORDER BY last_seen DESC
        LIMIT ${len(params)}
        """,
        *params,
    )
    return [dict(r) for r in rows]


@router.get(
    "/stats",
    summary="Incident summary by severity, status, and kind (last 24h)",
)
async def incident_stats(db: Annotated[asyncpg.Connection, Depends(get_db)]):
    rows = await db.fetch(
        """
        SELECT
            severity,
            status,
            incident_kind,
            COUNT(*) AS total_incidents,
            COALESCE(SUM(event_count), 0) AS total_correlated_events
        FROM incidents
        WHERE last_seen > NOW() - INTERVAL '24 hours'
        GROUP BY severity, status, incident_kind
        ORDER BY total_incidents DESC
        """
    )
    return [dict(r) for r in rows]


@router.get(
    "/{incident_id}",
    summary="Get a single correlated incident",
)
async def get_incident(
    incident_id: int,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
):
    row = await db.fetchrow("SELECT * FROM incidents WHERE id = $1", incident_id)
    if not row:
        raise HTTPException(status_code=404, detail="Incident not found")
    return dict(row)


@router.post(
    "/{incident_id}/acknowledge",
    summary="Acknowledge an incident",
)
async def acknowledge_incident(
    incident_id: int,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
):
    row = await db.fetchrow(
        """
        UPDATE incidents
        SET status = 'acknowledged', acknowledged_at = NOW()
        WHERE id = $1
        RETURNING id, status
        """,
        incident_id,
    )
    if not row:
        raise HTTPException(status_code=404, detail="Incident not found")
    return dict(row)


@router.post(
    "/{incident_id}/resolve",
    summary="Resolve an incident",
)
async def resolve_incident(
    incident_id: int,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
):
    row = await db.fetchrow(
        """
        UPDATE incidents
        SET status = 'resolved', resolved_at = NOW()
        WHERE id = $1
        RETURNING id, status
        """,
        incident_id,
    )
    if not row:
        raise HTTPException(status_code=404, detail="Incident not found")
    return dict(row)
