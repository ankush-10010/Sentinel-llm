from typing import Annotated, Literal

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from api.db import get_db

router = APIRouter(prefix="/healing", tags=["Self-Healing"])

REDIS_MODE_KEY = "sentinel:healing:mode"
REDIS_CB_KEY = "sentinel:healing:circuit_breaker"
REDIS_ACTIVE_SET_KEY = "sentinel:healing:active_services"
REDIS_ACTIVE_KEY_PREFIX = "heal:active:"
REDIS_RECENT_ZSET_KEY = "sentinel:healing:recent_actions"


class HealingModeRequest(BaseModel):
    mode: Literal["shadow", "active"]


@router.get(
    "/actions",
    summary="List self-healing actions (shadow proposals and executed remediations)",
)
async def list_actions(
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    limit: int = Query(50, ge=1, le=500),
    service_id: str | None = Query(None),
    mode: str | None = Query(None),
    status: str | None = Query(None),
):
    filters, params = [], []
    if service_id:
        params.append(service_id)
        filters.append(f"service_id = ${len(params)}")
    if mode:
        params.append(mode.lower())
        filters.append(f"mode = ${len(params)}")
    if status:
        params.append(status.lower())
        filters.append(f"status = ${len(params)}")

    where = f"WHERE {' AND '.join(filters)}" if filters else ""
    params.append(limit)

    rows = await db.fetch(
        f"""
        SELECT id, incident_id, service_id, tenant_id, incident_kind, severity,
               action, mode, status, executed, control_key, reason, parameters,
               created_at, updated_at
        FROM healing_actions
        {where}
        ORDER BY created_at DESC
        LIMIT ${len(params)}
        """,
        *params,
    )
    return [dict(r) for r in rows]


@router.get(
    "/status",
    summary="Get current self-healing mode, circuit-breaker state, and 24h counts",
)
async def healing_status(
    request: Request,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
):
    redis = request.app.state.redis
    mode = await redis.get(REDIS_MODE_KEY) or "shadow"
    cb_open = (await redis.get(REDIS_CB_KEY)) == "open"
    raw_active = await redis.smembers(REDIS_ACTIVE_SET_KEY) or set()
    active_services: list[str] = []
    for svc in sorted(raw_active):
        if await redis.exists(f"{REDIS_ACTIVE_KEY_PREFIX}{svc}"):
            active_services.append(svc)
        else:
            await redis.srem(REDIS_ACTIVE_SET_KEY, svc)
    recent_5m = int(await redis.zcard(REDIS_RECENT_ZSET_KEY) or 0)

    counts = await db.fetch(
        """
        SELECT mode, status, COUNT(*) AS total
        FROM healing_actions
        WHERE created_at > NOW() - INTERVAL '24 hours'
        GROUP BY mode, status
        ORDER BY total DESC
        """
    )
    return {
        "mode": mode,
        "circuit_breaker_open": cb_open,
        "active_mitigations": active_services,
        "recent_actions_5m": recent_5m,
        "summary_24h": [dict(r) for r in counts],
    }


@router.post(
    "/mode",
    summary="Switch self-healing between shadow (log-only) and active mode",
)
async def set_healing_mode(body: HealingModeRequest, request: Request):
    await request.app.state.redis.set(REDIS_MODE_KEY, body.mode)
    return {"mode": body.mode}


@router.post(
    "/circuit-breaker/reset",
    summary="Reset the self-healing blast-radius circuit breaker",
)
async def reset_circuit_breaker(request: Request):
    redis = request.app.state.redis
    active_services = await redis.smembers(REDIS_ACTIVE_SET_KEY) or set()
    keys_to_delete = [REDIS_CB_KEY, REDIS_ACTIVE_SET_KEY, REDIS_RECENT_ZSET_KEY]
    keys_to_delete.extend(f"{REDIS_ACTIVE_KEY_PREFIX}{svc}" for svc in active_services)
    await redis.delete(*keys_to_delete)
    return {"circuit_breaker_open": False, "reset": True}


@router.post(
    "/actions/{action_id}/rollback",
    summary="Roll back an executed remediation action",
)
async def rollback_healing_action(
    action_id: int,
    request: Request,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
):
    row = await db.fetchrow(
        """
        UPDATE healing_actions
        SET status = 'rolled_back', updated_at = NOW()
        WHERE id = $1
        RETURNING id, service_id, control_key, status
        """,
        action_id,
    )
    if not row:
        raise HTTPException(status_code=404, detail="Healing action not found")

    redis = request.app.state.redis
    await redis.delete(row["control_key"], f"{REDIS_ACTIVE_KEY_PREFIX}{row['service_id']}")
    await redis.srem(REDIS_ACTIVE_SET_KEY, row["service_id"])
    return dict(row)
