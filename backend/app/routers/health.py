"""`GET /health` — liveness plus which artifacts actually loaded."""

from __future__ import annotations

from fastapi import APIRouter

from ..config import API_VERSION, DISCLAIMER
from ..schemas import HealthResponse, ModelStatus
from ..services.registry import registry

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    status = registry.status()
    any_loaded = any(m["loaded"] for m in status.values())
    all_loaded = all(m["loaded"] for m in status.values())

    return HealthResponse(
        status="ok" if all_loaded else ("degraded" if any_loaded else "unavailable"),
        version=API_VERSION,
        device=registry.device,
        artifacts_dir=str(registry.artifacts_dir),
        models={k: ModelStatus(**v) for k, v in status.items()},
        disclaimer=DISCLAIMER,
    )
