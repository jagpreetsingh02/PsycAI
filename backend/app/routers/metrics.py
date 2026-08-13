"""`GET /metrics` — the metrics + meta JSONs, for a model-card page."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from ..services.registry import registry

router = APIRouter(tags=["system"])


@router.get("/metrics")
def metrics() -> dict[str, Any]:
    """Serve every metrics/meta JSON collected at startup."""
    if not registry.metrics:
        raise HTTPException(503, "No metrics files were loaded from artifacts/.")
    return registry.metrics
