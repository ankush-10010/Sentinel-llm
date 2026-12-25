from typing import Annotated

import asyncpg
from fastapi import APIRouter, Depends, Query

from api.db import get_db

router = APIRouter(prefix="/logs", tags=["Logs"])


@router.get(
    "/",
    summary="List recent structured LLM & agent logs",
    description="Returns rows from logs_history with optional service, level, and trace filters.",
)
async def list_logs(
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    service_id: str | None = Query(None),
    level: str | None = Query(None),
    trace_id: str | None = Query(None),
):
    filters, params = [], []
    if service_id:
        params.append(service_id)
        filters.append(f"service_id = ${len(params)}")
    if level:
        params.append(level.upper())
        filters.append(f"level = ${len(params)}")
    if trace_id:
        params.append(trace_id)
        filters.append(f"trace_id = ${len(params)}")

    where = f"WHERE {' AND '.join(filters)}" if filters else ""
    params.append(limit)

    rows = await db.fetch(
        f"""
        SELECT id, service_id, timestamp, level, log_line, true_label, trace_id, tenant_id
        FROM logs_history
        {where}
        ORDER BY timestamp DESC
        LIMIT ${len(params)}
        """,
        *params,
    )
    return [dict(r) for r in rows]
