"""
WebSocket router — streams live anomaly events to the React dashboard.

The frontend connects once; every new anomaly written to Postgres
is pushed to all connected clients within ~1 second.
This eliminates polling and gives true real-time UX.
"""
import asyncio
import json
import logging
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from api.db import get_db

router = APIRouter(tags=["WebSocket"])
logger = logging.getLogger(__name__)

# Simple in-memory connection manager
_connections: list[WebSocket] = []


async def broadcast(message: dict):
    """Send a message to all connected WebSocket clients."""
    dead = []
    for ws in _connections:
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _connections.remove(ws)


@router.websocket("/ws/live-feed")
async def live_feed(websocket: WebSocket):
    """
    WebSocket endpoint. React dashboard connects here.
    Sends anomaly events as they are detected (< 2s latency).
    """
    await websocket.accept()
    _connections.append(websocket)
    logger.info(f"WebSocket connected. Total clients: {len(_connections)}")

    try:
        # Poll new anomaly events every second and push to client
        db_pool = websocket.app.state.db_pool
        last_id = 0

        # Get the current max ID so we only push NEW events
        async with db_pool.acquire() as conn:
            row = await conn.fetchrow("SELECT COALESCE(MAX(id), 0) as max_id FROM anomaly_events")
            last_id = row["max_id"]

        while True:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT id, service_id, timestamp, event_type,
                           anomaly_score, model_version, details
                    FROM anomaly_events
                    WHERE id > $1
                    ORDER BY id ASC
                    LIMIT 20
                    """,
                    last_id,
                )

            for row in rows:
                event = dict(row)
                # Serialize datetime + JSONB
                event["timestamp"] = event["timestamp"].isoformat()
                if event["details"] and isinstance(event["details"], str):
                    event["details"] = json.loads(event["details"])
                await websocket.send_json(event)
                last_id = event["id"]

            await asyncio.sleep(1.0)

    except WebSocketDisconnect:
        _connections.remove(websocket)
        logger.info(f"WebSocket disconnected. Total clients: {len(_connections)}")
