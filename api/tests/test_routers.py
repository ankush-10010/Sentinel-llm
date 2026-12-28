"""Integration-style router tests using mocked asyncpg connections."""
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient

from api.db import get_db
from api.main import app


@pytest.fixture
def mock_db():
    """Override get_db dependency with a mock asyncpg connection."""
    conn = AsyncMock()

    async def _override():
        yield conn

    app.dependency_overrides[get_db] = _override
    yield conn
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_list_services(client: AsyncClient, mock_db):
    now = datetime.now(UTC).isoformat()
    mock_db.fetch.return_value = [
        {"id": "svc-01", "name": "svc-01", "first_seen": now, "last_seen": now}
    ]
    response = await client.get("/api/v1/services/")
    assert response.status_code == 200
    assert response.json()[0]["id"] == "svc-01"


@pytest.mark.asyncio
async def test_get_service_found_and_not_found(client: AsyncClient, mock_db):
    mock_db.fetchrow.return_value = {"id": "svc-01", "name": "svc-01"}
    ok_resp = await client.get("/api/v1/services/svc-01")
    assert ok_resp.status_code == 200
    assert ok_resp.json()["id"] == "svc-01"

    mock_db.fetchrow.return_value = None
    missing_resp = await client.get("/api/v1/services/missing")
    assert missing_resp.status_code == 404


@pytest.mark.asyncio
async def test_get_metrics_chronological_and_latest(client: AsyncClient, mock_db):
    mock_db.fetch.return_value = [
        {"service_id": "svc-01", "timestamp": "2026-01-01T00:02:00Z", "cpu_percent": 30.0},
        {"service_id": "svc-01", "timestamp": "2026-01-01T00:01:00Z", "cpu_percent": 20.0},
    ]
    resp = await client.get("/api/v1/metrics/svc-01?limit=10")
    assert resp.status_code == 200
    body = resp.json()
    assert [row["cpu_percent"] for row in body] == [20.0, 30.0]

    mock_db.fetch.return_value = [
        {"service_id": "svc-01", "timestamp": "2026-01-01T00:02:00Z", "cpu_percent": 30.0}
    ]
    latest_resp = await client.get("/api/v1/metrics/")
    assert latest_resp.status_code == 200
    assert len(latest_resp.json()) == 1


@pytest.mark.asyncio
async def test_list_and_acknowledge_anomalies(client: AsyncClient, mock_db):
    mock_db.fetch.return_value = [
        {"id": 1, "service_id": "svc-01", "anomaly_score": 0.92, "acknowledged": False}
    ]
    resp = await client.get("/api/v1/anomalies/?service_id=svc-01&unacked_only=true")
    assert resp.status_code == 200
    assert resp.json()[0]["id"] == 1

    mock_db.fetchrow.return_value = {"id": 1}
    ack_ok = await client.post("/api/v1/anomalies/1/acknowledge")
    assert ack_ok.status_code == 200
    assert ack_ok.json() == {"id": 1, "acknowledged": True}

    mock_db.fetchrow.return_value = None
    ack_missing = await client.post("/api/v1/anomalies/999/acknowledge")
    assert ack_missing.status_code == 404


@pytest.mark.asyncio
async def test_ab_test_endpoints(client: AsyncClient, mock_db):
    mock_db.fetch.return_value = [
        {"model_version": "isolation_forest_v1", "total_events": 100, "anomalies_detected": 4}
    ]
    res = await client.get("/api/v1/ab-test/results")
    assert res.status_code == 200
    assert res.json()[0]["model_version"] == "isolation_forest_v1"

    mock_db.fetch.return_value = [
        {"bucket": "2026-01-01T00:00:00Z", "model_version": "lstm_v1", "events": 25}
    ]
    timeline = await client.get("/api/v1/ab-test/timeline?bucket_minutes=5")
    assert timeline.status_code == 200
    assert timeline.json()[0]["events"] == 25


@pytest.mark.asyncio
async def test_guardrails_endpoints(client: AsyncClient, mock_db):
    mock_db.fetch.return_value = [
        {
            "id": 1,
            "service_id": "svc-01",
            "label": "prompt_injection",
            "confidence": 0.96,
            "stage": "prefilter",
            "acknowledged": False,
        }
    ]
    resp = await client.get(
        "/api/v1/guardrails/?service_id=svc-01&label=prompt_injection&unacked_only=true"
    )
    assert resp.status_code == 200
    assert resp.json()[0]["label"] == "prompt_injection"

    mock_db.fetch.return_value = [
        {"label": "prompt_injection", "stage": "prefilter", "total_events": 4, "avg_confidence": 0.95}
    ]
    stats = await client.get("/api/v1/guardrails/stats")
    assert stats.status_code == 200
    assert stats.json()[0]["total_events"] == 4

    mock_db.fetchrow.return_value = {"id": 1}
    ack_ok = await client.post("/api/v1/guardrails/1/acknowledge")
    assert ack_ok.status_code == 200
    assert ack_ok.json() == {"id": 1, "acknowledged": True}

    mock_db.fetchrow.return_value = None
    ack_missing = await client.post("/api/v1/guardrails/999/acknowledge")
    assert ack_missing.status_code == 404


@pytest.mark.asyncio
async def test_incidents_endpoints(client: AsyncClient, mock_db):
    mock_db.fetch.return_value = [
        {
            "id": 10,
            "service_id": "svc-01",
            "incident_kind": "agent_loop_resource_exhaustion",
            "severity": "P1",
            "status": "open",
            "event_count": 3,
        }
    ]
    resp = await client.get(
        "/api/v1/incidents/?service_id=svc-01&severity=p1&status=open"
    )
    assert resp.status_code == 200
    assert resp.json()[0]["severity"] == "P1"

    mock_db.fetch.return_value = [
        {
            "severity": "P1",
            "status": "open",
            "incident_kind": "agent_loop_resource_exhaustion",
            "total_incidents": 2,
            "total_correlated_events": 6,
        }
    ]
    stats = await client.get("/api/v1/incidents/stats")
    assert stats.status_code == 200
    assert stats.json()[0]["total_incidents"] == 2

    mock_db.fetchrow.return_value = {"id": 10, "severity": "P1", "status": "open"}
    one = await client.get("/api/v1/incidents/10")
    assert one.status_code == 200
    assert one.json()["id"] == 10

    mock_db.fetchrow.return_value = None
    missing = await client.get("/api/v1/incidents/999")
    assert missing.status_code == 404

    mock_db.fetchrow.return_value = {"id": 10, "status": "acknowledged"}
    ack_ok = await client.post("/api/v1/incidents/10/acknowledge")
    assert ack_ok.status_code == 200
    assert ack_ok.json()["status"] == "acknowledged"

    mock_db.fetchrow.return_value = None
    ack_missing = await client.post("/api/v1/incidents/999/acknowledge")
    assert ack_missing.status_code == 404

    mock_db.fetchrow.return_value = {"id": 10, "status": "resolved"}
    res_ok = await client.post("/api/v1/incidents/10/resolve")
    assert res_ok.status_code == 200
    assert res_ok.json()["status"] == "resolved"

    mock_db.fetchrow.return_value = None
    res_missing = await client.post("/api/v1/incidents/999/resolve")
    assert res_missing.status_code == 404


@pytest.mark.asyncio
async def test_healing_endpoints(client: AsyncClient, mock_db):
    redis = AsyncMock()
    redis.get.side_effect = lambda key: "shadow" if "mode" in key else None
    redis.smembers.return_value = {"svc-01"}
    redis.zcard.return_value = 1
    app.state.redis = redis

    mock_db.fetch.return_value = [
        {
            "id": 1,
            "service_id": "svc-01",
            "action": "break_agent_loop",
            "mode": "shadow",
            "status": "proposed",
            "executed": False,
        }
    ]
    actions = await client.get("/api/v1/healing/actions?service_id=svc-01&mode=shadow&status=proposed")
    assert actions.status_code == 200
    assert actions.json()[0]["action"] == "break_agent_loop"

    mock_db.fetch.return_value = [{"mode": "shadow", "status": "proposed", "total": 3}]
    status = await client.get("/api/v1/healing/status")
    assert status.status_code == 200
    assert status.json()["mode"] == "shadow"
    assert status.json()["circuit_breaker_open"] is False
    assert status.json()["active_mitigations"] == ["svc-01"]

    # Expired active service is pruned from status response and Redis set
    redis.smembers.return_value = {"svc-active", "svc-expired"}
    redis.exists.side_effect = lambda key: 1 if key.endswith("svc-active") else 0
    pruned_status = await client.get("/api/v1/healing/status")
    assert pruned_status.status_code == 200
    assert pruned_status.json()["active_mitigations"] == ["svc-active"]
    redis.srem.assert_awaited_with("sentinel:healing:active_services", "svc-expired")

    mode_resp = await client.post("/api/v1/healing/mode", json={"mode": "active"})
    assert mode_resp.status_code == 200
    assert mode_resp.json() == {"mode": "active"}

    reset_resp = await client.post("/api/v1/healing/circuit-breaker/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["reset"] is True

    mock_db.fetchrow.return_value = {
        "id": 1,
        "service_id": "svc-01",
        "control_key": "control:svc-01:max_steps",
        "status": "rolled_back",
    }
    rb_ok = await client.post("/api/v1/healing/actions/1/rollback")
    assert rb_ok.status_code == 200
    assert rb_ok.json()["status"] == "rolled_back"

    mock_db.fetchrow.return_value = None
    rb_missing = await client.post("/api/v1/healing/actions/999/rollback")
    assert rb_missing.status_code == 404


@pytest.mark.asyncio
async def test_list_logs_endpoint(client: AsyncClient, mock_db):
    mock_db.fetch.return_value = [
        {
            "id": 1,
            "service_id": "svc-01",
            "level": "WARN",
            "log_line": "Prompt injection blocked",
            "trace_id": "tr-abc",
        }
    ]
    resp = await client.get("/api/v1/logs/?service_id=svc-01&level=warn&trace_id=tr-abc")
    assert resp.status_code == 200
    assert resp.json()[0]["trace_id"] == "tr-abc"


@pytest.mark.asyncio
async def test_metrics_and_traceparent_headers(client: AsyncClient, mock_db):
    incoming_tid = "0123456789abcdef0123456789abcdef"
    health = await client.get(
        "/health", headers={"traceparent": f"00-{incoming_tid}-1111111111111111-01"}
    )
    assert health.status_code == 200
    assert health.headers.get("x-trace-id") == incoming_tid
    assert health.headers.get("traceparent", "").startswith(f"00-{incoming_tid}-")

    metrics_resp = await client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "sentinel_http_requests_total" in metrics_resp.text

    invalid = await client.get("/api/v1/ab-test/timeline?bucket_minutes=0")
    assert invalid.status_code == 422
    mock_db.fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_feedback_endpoints(client: AsyncClient, mock_db):
    now = datetime.now(UTC).isoformat()
    mock_db.fetchrow.return_value = {
        "id": 1,
        "event_type": "guardrail",
        "event_id": 42,
        "service_id": "svc-01",
        "predicted_label": "pii_leak",
        "is_false_positive": True,
        "notes": "harmless log line",
        "created_at": now,
    }
    post_resp = await client.post(
        "/api/v1/feedback/",
        json={
            "event_type": "guardrail",
            "event_id": 42,
            "service_id": "svc-01",
            "predicted_label": "pii_leak",
            "is_false_positive": True,
            "notes": "harmless log line",
        },
    )
    assert post_resp.status_code == 200
    assert post_resp.json()["is_false_positive"] is True

    mock_db.fetch.return_value = [mock_db.fetchrow.return_value]
    list_all = await client.get("/api/v1/feedback/")
    assert list_all.status_code == 200
    assert len(list_all.json()) == 1

    list_filtered = await client.get("/api/v1/feedback/?event_type=guardrail")
    assert list_filtered.status_code == 200
    assert list_filtered.json()[0]["event_id"] == 42

    exp = await client.get("/api/v1/feedback/export?event_type=guardrail")
    assert exp.status_code == 200
    assert '"predicted_label": "pii_leak"' in exp.text
