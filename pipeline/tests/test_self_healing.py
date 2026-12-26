"""Unit tests for the Month 8 Closed-Loop Self-Healing Engine and safety guardrails."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

from pipeline.consumers.self_healing_engine import (
    REDIS_CB_KEY,
    REDIS_MODE_KEY,
    ensure_tables,
    handle_incident,
    rollback_action,
    select_playbook,
)


def _make_mock_pool(action_id: int = 55, total_services: int = 10):
    conn = AsyncMock()
    conn.fetchval.side_effect = lambda query, *args: (
        total_services if "COUNT(*)" in query else action_id
    )
    acquire_ctx = MagicMock()
    acquire_ctx.__aenter__ = AsyncMock(return_value=conn)
    acquire_ctx.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire.return_value = acquire_ctx
    return pool, conn


def _make_fake_redis(mode: str = "shadow", cb_open: bool = False):
    redis = AsyncMock()
    store: dict[str, str] = {REDIS_MODE_KEY: mode}
    if cb_open:
        store[REDIS_CB_KEY] = "open"
    active_set: set[str] = set()
    recent_zset: dict[str, float] = {}

    async def _get(key):
        return store.get(key)

    async def _set(key, val, ex=None, nx=False):
        if nx and key in store:
            return False
        store[key] = val
        return True

    async def _setex(key, ttl, val):
        store[key] = val

    async def _delete(*keys):
        for k in keys:
            store.pop(k, None)

    async def _exists(key):
        return 1 if key in store else 0

    async def _sadd(key, val):
        active_set.add(val)

    async def _srem(key, val):
        active_set.discard(val)

    async def _smembers(key):
        return set(active_set)

    async def _zadd(key, mapping):
        recent_zset.update(mapping)

    async def _zremrangebyscore(key, min_s, max_s):
        for mk, mv in list(recent_zset.items()):
            if min_s <= mv <= max_s:
                recent_zset.pop(mk, None)

    async def _zcard(key):
        return len(recent_zset)

    redis.get.side_effect = _get
    redis.set.side_effect = _set
    redis.setex.side_effect = _setex
    redis.delete.side_effect = _delete
    redis.exists.side_effect = _exists
    redis.sadd.side_effect = _sadd
    redis.srem.side_effect = _srem
    redis.smembers.side_effect = _smembers
    redis.zadd.side_effect = _zadd
    redis.zremrangebyscore.side_effect = _zremrangebyscore
    redis.zcard.side_effect = _zcard
    redis._store = store
    redis._active_set = active_set
    return redis


def test_select_playbook_maps_all_incident_kinds():
    assert select_playbook({"incident_kind": "agent_loop_resource_exhaustion", "service_id": "s1"}).action == "break_agent_loop"
    assert select_playbook({"incident_kind": "provider_timeout_latency", "service_id": "s1"}).action == "model_fallback"
    assert select_playbook({"incident_kind": "pii_leak_exposure", "service_id": "s1"}).action == "enable_strict_pii_mask"
    assert select_playbook({"incident_kind": "prompt_injection_attack", "service_id": "s1", "tenant_id": "t1"}).action == "tighten_rate_limit"
    assert select_playbook({"incident_kind": "metric_anomaly_burst", "service_id": "s1"}).action == "scale_hint"
    assert select_playbook({"incident_kind": "unknown_kind", "service_id": "s1"}) is None


def test_shadow_mode_proposes_without_mutating_control_keys():
    pool, conn = _make_mock_pool(action_id=12)
    redis = _make_fake_redis(mode="shadow")
    producer = MagicMock()
    incident = {
        "id": 2,
        "service_id": "svc-agent",
        "tenant_id": "tenant-acme",
        "incident_kind": "agent_loop_resource_exhaustion",
        "severity": "P1",
        "peak_score": 0.96,
    }

    async def _run():
        await ensure_tables(pool)
        conn.execute.assert_awaited_once()
        return await handle_incident(incident, pool=pool, redis=redis, producer=producer, now_ts=1000.0)

    out = asyncio.run(_run())
    assert out is not None
    assert out["mode"] == "shadow"
    assert out["status"] == "proposed"
    assert out["executed"] is False
    assert "control:svc-agent:max_steps" not in redis._store
    producer.produce.assert_called_once()
    redis.publish.assert_awaited_once()


def test_active_mode_executes_then_cooldown_blocks_duplicate():
    pool, _ = _make_mock_pool(action_id=34, total_services=10)
    redis = _make_fake_redis(mode="active")
    producer = MagicMock()
    incident = {
        "id": 5,
        "service_id": "svc-agent",
        "incident_kind": "agent_loop_resource_exhaustion",
        "severity": "P1",
        "peak_score": 1.0,
    }

    async def _run():
        first = await handle_incident(incident, pool=pool, redis=redis, producer=producer, now_ts=1000.0)
        second = await handle_incident(incident, pool=pool, redis=redis, producer=producer, now_ts=1010.0)
        return first, second

    first, second = asyncio.run(_run())
    assert first["status"] == "executed"
    assert first["executed"] is True
    assert redis._store["control:svc-agent:max_steps"] == "4"
    assert second["status"] == "skipped_cooldown"
    assert second["executed"] is False


def test_blast_radius_circuit_breaker_and_rollback():
    # 5 total services with 20% cap -> 1 service allowed (1/5=20%), 2nd trips breaker (2/5=40%)
    pool, conn = _make_mock_pool(action_id=88, total_services=5)
    redis = _make_fake_redis(mode="active")
    producer = MagicMock()

    async def _run():
        a1 = await handle_incident(
            {"id": 1, "service_id": "svc-1", "incident_kind": "provider_timeout_latency", "severity": "P1"},
            pool=pool,
            redis=redis,
            producer=producer,
            now_ts=1000.0,
        )
        a2 = await handle_incident(
            {"id": 2, "service_id": "svc-2", "incident_kind": "provider_timeout_latency", "severity": "P1"},
            pool=pool,
            redis=redis,
            producer=producer,
            now_ts=1005.0,
        )
        await rollback_action(pool, redis, 88, "control:svc-1:active_model", "svc-1")
        return a1, a2

    a1, a2 = asyncio.run(_run())
    assert a1["status"] == "executed"
    assert a2["status"] == "blocked_circuit_breaker"
    assert redis._store[REDIS_CB_KEY] == "open"
    assert "control:svc-1:active_model" not in redis._store
    assert "heal:active:svc-1" not in redis._store
    assert "svc-1" not in redis._active_set
    conn.execute.assert_awaited()


def test_shadow_mode_deduplicates_repeated_proposals():
    pool, _ = _make_mock_pool(action_id=14)
    redis = _make_fake_redis(mode="shadow")
    producer = MagicMock()
    incident = {
        "id": 9,
        "service_id": "svc-agent",
        "incident_kind": "agent_loop_resource_exhaustion",
        "severity": "P1",
        "peak_score": 0.95,
    }

    async def _run():
        first = await handle_incident(incident, pool=pool, redis=redis, producer=producer, now_ts=1000.0)
        dup = await handle_incident(incident, pool=pool, redis=redis, producer=producer, now_ts=1010.0)
        return first, dup

    first, dup = asyncio.run(_run())
    assert first is not None and first["status"] == "proposed"
    assert dup is None
    assert producer.produce.call_count == 1
    assert redis.publish.await_count == 1


def test_expired_active_service_is_pruned_before_blast_radius_check():
    # After svc-1's TTL key expires, svc-2 must execute cleanly without tripping 20% cap
    pool, _ = _make_mock_pool(action_id=91, total_services=5)
    redis = _make_fake_redis(mode="active")
    producer = MagicMock()

    async def _run():
        a1 = await handle_incident(
            {"id": 1, "service_id": "svc-1", "incident_kind": "provider_timeout_latency", "severity": "P1"},
            pool=pool,
            redis=redis,
            producer=producer,
            now_ts=1000.0,
        )
        # Simulate TTL expiry of control + heal:active keys for svc-1
        redis._store.pop("control:svc-1:active_model", None)
        redis._store.pop("heal:active:svc-1", None)
        a2 = await handle_incident(
            {"id": 2, "service_id": "svc-2", "incident_kind": "provider_timeout_latency", "severity": "P1"},
            pool=pool,
            redis=redis,
            producer=producer,
            now_ts=1400.0,
        )
        return a1, a2

    a1, a2 = asyncio.run(_run())
    assert a1["status"] == "executed"
    assert a2["status"] == "executed"
    assert "svc-1" not in redis._active_set
    assert "svc-2" in redis._active_set
    assert REDIS_CB_KEY not in redis._store
