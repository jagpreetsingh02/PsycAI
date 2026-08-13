"""`GET /metrics` — serve the metrics JSONs for a model-card page.

Stubbed (501) for now. The registry already reads every metrics/meta JSON into
`registry.metrics` at startup, so this becomes a passthrough.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["system"])


@router.get("/metrics", status_code=501)
def metrics() -> None:
    """Not implemented yet — serve the metrics JSONs for the model card."""
    raise HTTPException(
        status_code=501,
        detail=(
            "Not implemented yet. /metrics will serve the metrics and meta "
            "JSONs already collected in registry.metrics "
            "(tabular, face, speech, fusion)."
        ),
    )
