"""Unit tests for WebSocket live-feed, DB helpers, and FastAPI lifespan."""
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import WebSocketDisconnect

from api.db import create_tables, get_db
from api.main import app, lifespan
from api.routers.ws import live_feed


def _make_mock_pool(conn: AsyncMock) -> MagicMock:
    acquire_ctx = MagicMock()
    acquire_ctx.__aenter__ = AsyncMock(return_value=conn)
    acquire_ctx.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire.return_value = acquire_ctx
    pool.close = AsyncMock()
    return pool


@pytest.mark.asyncio
async def test_create_tables_and_get_db():
    conn = AsyncMock()
    pool = _make_mock_pool(conn)

    await create_tables(pool)
    conn.execute.assert_awaited_once()

    request = MagicMock()
    request.app.state.db_pool = pool
    gen = get_db(request)
    yielded = await anext(gen)
    assert yielded is conn
    with pytest.raises(StopAsyncIteration):
        await anext(gen)


@pytest.mark.asyncio
async def test_lifespan_initializes_and_closes_resources():
    conn = AsyncMock()
    pool = _make_mock_pool(conn)
    redis_client = AsyncMock()

    with (
        patch("api.main.asyncpg.create_pool", AsyncMock(return_value=pool)),
        patch("api.main.aioredis.from_url", return_value=redis_client),
    ):
        async with lifespan(app):
            assert app.state.db_pool is pool
            assert app.state.redis is redis_client

    pool.close.assert_awaited_once()
    redis_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_websocket_live_feed_streams_new_events_and_disconnects():
    conn = AsyncMock()
    conn.fetchrow.return_value = {"max_id": 5}
    conn.fetch.return_value = [
        {
            "id": 6,
            "service_id": "svc-01",
            "timestamp": datetime(2026, 1, 1, tzinfo=UTC),
            "event_type": "metric",
            "anomaly_score": 0.91,
            "model_version": "threshold_v1",
            "details": '{"value": 95}',
        }
    ]
    pool = _make_mock_pool(conn)

    websocket = MagicMock()
    websocket.accept = AsyncMock()
    websocket.send_json = AsyncMock()
    websocket.app.state.db_pool = pool

    with patch("api.routers.ws.asyncio.sleep", AsyncMock(side_effect=WebSocketDisconnect())):
        await live_feed(websocket)

    websocket.accept.assert_awaited_once()
    websocket.send_json.assert_awaited_once()
    sent_payload = websocket.send_json.await_args.args[0]
    assert sent_payload["id"] == 6
    assert sent_payload["details"] == {"value": 95}
