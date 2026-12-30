"""Unit tests for Redis Pub/Sub WebSocket live-feed, DB helpers, and FastAPI lifespan."""
import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import asyncpg
import pytest
from fastapi import WebSocketDisconnect

from api.db import _enable_timescaledb, create_tables, get_db
from api.main import app, lifespan
from api.routers.ws import (
    CLIENT_QUEUE_MAXSIZE,
    _client_queues,
    _decode_pubsub_message,
    _redis_pubsub_loop,
    broadcast_event,
    live_feed,
    stop_pubsub_listener,
)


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
async def test_enable_timescaledb_paths_and_connection_drop_fallback():
    # Plain PostgreSQL (no timescaledb in shared_preload_libraries) skips cleanly
    conn_plain = AsyncMock()
    conn_plain.fetchval = AsyncMock(return_value="")
    await _enable_timescaledb(_make_mock_pool(conn_plain))
    conn_plain.execute.assert_not_awaited()

    # TimescaleDB available: enables extension, hypertables, compression, retention
    conn_ts = AsyncMock()
    conn_ts.fetchval = AsyncMock(side_effect=["timescaledb", 1, None, None, False])
    tx_ctx = MagicMock()
    tx_ctx.__aenter__ = AsyncMock(return_value=None)
    tx_ctx.__aexit__ = AsyncMock(return_value=False)
    conn_ts.transaction = MagicMock(return_value=tx_ctx)
    await _enable_timescaledb(_make_mock_pool(conn_ts))
    assert any(
        "CREATE EXTENSION IF NOT EXISTS timescaledb" in call.args[0]
        for call in conn_ts.execute.await_args_list
    )
    assert any(
        "create_hypertable('metrics_history'" in call.args[0]
        for call in conn_ts.execute.await_args_list
    )
    assert any(
        "timescaledb.compress" in call.args[0]
        for call in conn_ts.execute.await_args_list
    )

    # Dropped backend connection logs warning and does not crash API startup
    conn_drop = AsyncMock()
    conn_drop.fetchval = AsyncMock(side_effect=["timescaledb", 1])
    conn_drop.execute = AsyncMock(
        side_effect=asyncpg.ConnectionDoesNotExistError("connection closed")
    )
    await _enable_timescaledb(_make_mock_pool(conn_drop))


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
async def test_websocket_redis_pubsub_fanout_and_bounded_queue():
    payload = {
        "id": 6,
        "service_id": "svc-01",
        "timestamp": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
        "event_type": "guardrail",
        "anomaly_score": 0.94,
        "model_version": "distilbert_guardrail_int8",
        "details": {"label": "prompt_injection"},
    }
    pubsub = AsyncMock()
    calls = 0

    async def _fake_get_message(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"type": "message", "channel": "sentinel:guardrails", "data": json.dumps(payload)}
        await asyncio.sleep(0.05)
        return None

    pubsub.get_message = AsyncMock(side_effect=_fake_get_message)
    redis_client = MagicMock()
    redis_client.pubsub.return_value = pubsub

    websocket = MagicMock()
    websocket.accept = AsyncMock()
    websocket.send_json = AsyncMock(side_effect=[None, WebSocketDisconnect()])
    websocket.app.state.redis = redis_client

    task = asyncio.create_task(live_feed(websocket))
    await asyncio.sleep(0.05)
    # Push second message directly so send_json triggers WebSocketDisconnect cleanly
    broadcast_event({"id": 7, "event_type": "metric"})
    await task
    await stop_pubsub_listener()

    websocket.accept.assert_awaited_once()
    sent_payload = websocket.send_json.await_args_list[0].args[0]
    assert sent_payload["id"] == 6
    assert sent_payload["channel"] == "sentinel:guardrails"
    assert len(_client_queues) == 0


def test_decode_pubsub_message_and_slow_client_eviction():
    assert _decode_pubsub_message({"type": "subscribe", "data": 1}) is None
    assert _decode_pubsub_message({"type": "message", "data": "not-json"}) is None
    decoded = _decode_pubsub_message(
        {"type": "message", "channel": b"sentinel:anomalies", "data": b'{"id": 1}'}
    )
    assert decoded == {"id": 1, "channel": "sentinel:anomalies"}

    q: asyncio.Queue = asyncio.Queue(maxsize=CLIENT_QUEUE_MAXSIZE)
    _client_queues.add(q)
    try:
        for idx in range(CLIENT_QUEUE_MAXSIZE + 5):
            broadcast_event({"seq": idx})
        assert q.qsize() == CLIENT_QUEUE_MAXSIZE
        assert q.get_nowait()["seq"] == 5
    finally:
        _client_queues.discard(q)


@pytest.mark.asyncio
async def test_redis_pubsub_loop_reconnects_after_redis_restart():
    pubsub_1 = AsyncMock()
    pubsub_1.get_message = AsyncMock(side_effect=ConnectionError("redis restarted"))

    pubsub_2 = AsyncMock()
    pubsub_2.get_message = AsyncMock(
        side_effect=[
            {"type": "message", "channel": "sentinel:incidents", "data": '{"id": 42}'},
            asyncio.CancelledError(),
        ]
    )

    redis_client = MagicMock()
    redis_client.pubsub.side_effect = [pubsub_1, pubsub_2]

    q: asyncio.Queue = asyncio.Queue(maxsize=CLIENT_QUEUE_MAXSIZE)
    _client_queues.add(q)
    try:
        task = asyncio.create_task(_redis_pubsub_loop(redis_client, reconnect_delay_sec=0.01))
        event = await asyncio.wait_for(q.get(), timeout=1.0)
        await task
        assert event == {"id": 42, "channel": "sentinel:incidents"}
        assert redis_client.pubsub.call_count == 2
        pubsub_1.aclose.assert_awaited_once()
        pubsub_2.aclose.assert_awaited_once()
    finally:
        _client_queues.discard(q)
