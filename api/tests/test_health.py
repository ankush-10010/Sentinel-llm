"""Tests for health check and OpenAPI schema."""
import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_returns_ok(client: AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "sentinelai-api"


@pytest.mark.asyncio
async def test_swagger_ui_accessible(client: AsyncClient):
    response = await client.get("/docs")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


@pytest.mark.asyncio
async def test_openapi_schema_structure(client: AsyncClient):
    response = await client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "SentinelAI API"
    assert schema["info"]["version"] == "1.0.0"
    # Ensure key endpoints are in the schema
    paths = schema["paths"]
    assert "/health" in paths
    assert "/api/v1/anomalies/" in paths
    assert "/api/v1/services/" in paths
    assert "/api/v1/ab-test/results" in paths


@pytest.mark.asyncio
async def test_redoc_accessible(client: AsyncClient):
    response = await client.get("/redoc")
    assert response.status_code == 200
