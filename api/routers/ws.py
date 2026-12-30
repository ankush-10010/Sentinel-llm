"""
WebSocket router — real-time Redis Pub/Sub fan-out to connected dashboard clients.

Replaces per-client 1s Postgres polling with one shared Redis Pub/Sub listener
subscribing to `sentinel:anomalies`, `sentinel:guardrails`, `sentinel:incidents`,
and `sentinel:healing`, fanning out to bounded per-client asyncio queues.
"""
import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["WebSocket"])
logger = logging.getLogger(__name__)

PUBSUB_CHANNELS = (
    "sentinel:anomalies",
    "sentinel:guardrails",
    "sentinel:incidents",
    "sentinel:healing",
)
CLIENT_QUEUE_MAXSIZE = 256

_client_queues: set[asyncio.Queue[dict[str, Any]]] = set()
_listener_task: asyncio.Task[None] | None = None


def broadcast_event(event: dict[str, Any]) -> None:
    """Push an event into every connected client's bounded queue (drop oldest if full)."""
    for queue in list(_client_queues):
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            pass


def _decode_pubsub_message(message: dict[str, Any]) -> dict[str, Any] | None:
    if message.get("type") != "message":
        return None
    raw_data = message.get("data")
    if isinstance(raw_data, bytes):
        raw_data = raw_data.decode("utf-8")
    if isinstance(raw_data, str):
        try:
            parsed = json.loads(raw_data)
        except json.JSONDecodeError:
            return None
    elif isinstance(raw_data, dict):
        parsed = dict(raw_data)
    else:
        return None

    channel = message.get("channel")
    if isinstance(channel, bytes):
        channel = channel.decode("utf-8")
    if channel and "channel" not in parsed:
        parsed["channel"] = channel
    return parsed


async def _redis_pubsub_loop(
    redis_client: Any,
    *,
    reconnect_delay_sec: float = 1.0,
    max_backoff_sec: float = 30.0,
) -> None:
    """Subscribe to Sentinel Redis channels and reconnect automatically if Redis restarts."""
    delay = reconnect_delay_sec
    try:
        while True:
            pubsub = None
            try:
                pubsub = redis_client.pubsub()
                await pubsub.subscribe(*PUBSUB_CHANNELS)
                logger.info(f"WebSocket Redis Pub/Sub listener subscribed to {PUBSUB_CHANNELS}")
                delay = reconnect_delay_sec
                while True:
                    msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                    if msg is not None:
                        payload = _decode_pubsub_message(msg)
                        if payload is not None:
                            broadcast_event(payload)
                    else:
                        await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                logger.info("WebSocket Redis Pub/Sub listener stopping")
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "WebSocket Redis Pub/Sub connection lost (%s); reconnecting in %.1fs",
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2.0, max_backoff_sec)
            finally:
                if pubsub is not None:
                    try:
                        await pubsub.unsubscribe(*PUBSUB_CHANNELS)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("Pub/Sub unsubscribe cleanup error: %s", exc)
                    try:
                        await pubsub.aclose()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("Pub/Sub close cleanup error: %s", exc)
    except asyncio.CancelledError:
        pass


def ensure_pubsub_listener(app: Any) -> None:
    """Start the shared Redis Pub/Sub listener once when a Redis client is available."""
    global _listener_task
    if _listener_task is not None and not _listener_task.done():
        return
    redis_client = getattr(app.state, "redis", None)
    if redis_client is None or not hasattr(redis_client, "pubsub"):
        return
    _listener_task = asyncio.create_task(_redis_pubsub_loop(redis_client))


async def stop_pubsub_listener() -> None:
    """Stop the shared Redis Pub/Sub listener on application shutdown."""
    global _listener_task
    if _listener_task is not None and not _listener_task.done():
        _listener_task.cancel()
        try:
            await _listener_task
        except asyncio.CancelledError:
            pass
    _listener_task = None


@router.websocket("/ws/live-feed")
async def live_feed(websocket: WebSocket):
    """Stream real-time anomaly, guardrail, incident, and healing alerts via Redis Pub/Sub."""
    await websocket.accept()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=CLIENT_QUEUE_MAXSIZE)
    _client_queues.add(queue)
    ensure_pubsub_listener(websocket.app)
    logger.info(f"WebSocket connected. Total clients: {len(_client_queues)}")

    try:
        while True:
            event = await queue.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected. Remaining clients: {len(_client_queues) - 1}")
    finally:
        _client_queues.discard(queue)
