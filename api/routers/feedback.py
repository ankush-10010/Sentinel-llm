"""Operator feedback router — stores false-positive labels for future hard-negative retraining."""
from typing import Annotated, Literal

import asyncpg
from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from api.db import get_db

router = APIRouter(prefix="/feedback", tags=["Feedback"])


class FeedbackRequest(BaseModel):
    event_type: Literal["guardrail", "anomaly"]
    event_id: int = Field(ge=1)
    service_id: str = Field(min_length=1, max_length=64)
    predicted_label: str = Field(min_length=1, max_length=64)
    is_false_positive: bool = True
    notes: str | None = Field(default=None, max_length=500)


@router.post("/", summary="Mark or unmark a guardrail/anomaly alert as a false positive")
async def upsert_feedback(
    body: FeedbackRequest,
    db: Annotated[asyncpg.Connection, Depends(get_db)],
):
    row = await db.fetchrow(
        """
        INSERT INTO feedback_labels
            (event_type, event_id, service_id, predicted_label, is_false_positive, notes)
        VALUES ($1, $2, $3, $4, $5, $6)
        ON CONFLICT (event_type, event_id) DO UPDATE SET
            is_false_positive = EXCLUDED.is_false_positive,
            notes = EXCLUDED.notes,
            created_at = NOW()
        RETURNING id, event_type, event_id, service_id, predicted_label,
                  is_false_positive, notes, created_at
        """,
        body.event_type,
        body.event_id,
        body.service_id,
        body.predicted_label,
        body.is_false_positive,
        body.notes,
    )
    return dict(row)


@router.get("/", summary="List stored operator feedback labels")
async def list_feedback(
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    event_type: Literal["guardrail", "anomaly"] | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
):
    if event_type:
        rows = await db.fetch(
            """
            SELECT id, event_type, event_id, service_id, predicted_label,
                   is_false_positive, notes, created_at
            FROM feedback_labels
            WHERE event_type = $1
            ORDER BY created_at DESC
            LIMIT $2
            """,
            event_type,
            limit,
        )
    else:
        rows = await db.fetch(
            """
            SELECT id, event_type, event_id, service_id, predicted_label,
                   is_false_positive, notes, created_at
            FROM feedback_labels
            ORDER BY created_at DESC
            LIMIT $1
            """,
            limit,
        )
    return [dict(r) for r in rows]


@router.get("/export", summary="Export false-positive labels as JSONL for hard-negative retraining")
async def export_feedback_jsonl(
    db: Annotated[asyncpg.Connection, Depends(get_db)],
    event_type: Literal["guardrail", "anomaly"] = Query("guardrail"),
):
    import json

    rows = await db.fetch(
        """
        SELECT event_type, event_id, service_id, predicted_label,
               is_false_positive, notes, created_at
        FROM feedback_labels
        WHERE event_type = $1 AND is_false_positive = TRUE
        ORDER BY created_at DESC
        """,
        event_type,
    )
    lines = [
        json.dumps(
            {
                **dict(r),
                "created_at": str(r["created_at"]),
            }
        )
        for r in rows
    ]
    return PlainTextResponse("\n".join(lines) + ("\n" if lines else ""), media_type="application/x-ndjson")
