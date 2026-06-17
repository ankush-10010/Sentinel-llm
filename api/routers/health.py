from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Liveness probe for Kubernetes")
async def health():
    return {"status": "ok", "service": "sentinelai-api"}
