from fastapi import APIRouter, Depends, Query
import asyncpg
from api.db import get_db

router = APIRouter(prefix="/services", tags=["Services"])


@router.get("/", summary="List all monitored services")
async def list_services(db: asyncpg.Connection = Depends(get_db)):
    rows = await db.fetch(
        "SELECT id, name, first_seen, last_seen FROM services ORDER BY last_seen DESC"
    )
    return [dict(r) for r in rows]


@router.get("/{service_id}", summary="Get a single service")
async def get_service(service_id: str, db: asyncpg.Connection = Depends(get_db)):
    row = await db.fetchrow(
        "SELECT * FROM services WHERE id = $1", service_id
    )
    if not row:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Service not found")
    return dict(row)
