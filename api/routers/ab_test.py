"""
A/B Test router — compares Model A vs Model B performance in production.
Powers the model comparison panel on the React dashboard.
"""
from typing import Annotated

import asyncpg
from fastapi import APIRouter, Depends, Query

from api.db import get_db

router = APIRouter(prefix="/ab-test", tags=["A/B Testing"])


@router.get(
    "/results",
    summary="Compare Model A vs Model B — precision, recall, latency",
    description=(
        "Aggregates inference results split by model version. "
        "Use this to decide which model to promote to production."
    ),
)
async def get_ab_results(db: Annotated[asyncpg.Connection, Depends(get_db)]):
    rows = await db.fetch(
        """
        SELECT
            model_version,
            COUNT(*)                                        AS total_events,
            SUM(CASE WHEN is_anomaly THEN 1 ELSE 0 END)    AS anomalies_detected,
            AVG(anomaly_score)                              AS avg_score,
            AVG(inference_latency_ms)                       AS avg_latency_ms,
            PERCENTILE_CONT(0.95) WITHIN GROUP
                (ORDER BY inference_latency_ms)             AS p95_latency_ms
        FROM model_ab_results
        GROUP BY model_version
        ORDER BY model_version
        """
    )
    return [dict(r) for r in rows]


@router.get(
    "/timeline",
    summary="Anomaly rate over time per model (for time-series chart)",
)
async def get_ab_timeline(
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    bucket_minutes: int = Query(5, ge=1, le=60),
):
    rows = await db.fetch(
        """
        SELECT
            DATE_TRUNC('minute', timestamp) -
                (EXTRACT(MINUTE FROM timestamp)::int % $1) * INTERVAL '1 minute'
                                                            AS bucket,
            model_version,
            COUNT(*)                                        AS events,
            AVG(CASE WHEN is_anomaly THEN 1.0 ELSE 0.0 END) AS anomaly_rate
        FROM model_ab_results
        WHERE timestamp > NOW() - INTERVAL '6 hours'
        GROUP BY bucket, model_version
        ORDER BY bucket, model_version
        """,
        bucket_minutes,
    )
    return [dict(r) for r in rows]
