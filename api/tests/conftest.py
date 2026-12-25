"""pytest configuration and shared fixtures."""
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from api.main import app


@pytest_asyncio.fixture
async def client():
    """
    AsyncClient backed by the FastAPI ASGI app.
    Uses ASGITransport — no real HTTP, no network needed.
    """
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        yield ac
