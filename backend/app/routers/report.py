"""`POST /report` — Groq clinician-style narrative. Stubbed (501) for now."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=["report"])


class ReportRequest(BaseModel):
    """Structured evidence gathered from the prediction endpoints."""

    evidence: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Assembled prediction output — class probabilities, D/A/S scores, "
            "modality weights, and any face/speech expert votes."
        ),
    )


@router.post("/report", status_code=501)
def report(payload: ReportRequest) -> None:
    """Not implemented yet — structured evidence -> Groq narrative."""
    raise HTTPException(
        status_code=501,
        detail=(
            "Not implemented yet. /report will summarise the supplied evidence "
            "as a screening-support narrative via Groq. Set GROQ_API_KEY in "
            "backend/.env before wiring this up."
        ),
    )
