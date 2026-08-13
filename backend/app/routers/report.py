"""`POST /report` — Groq clinician-style narrative over an evidence bundle."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..schemas import ReportRequest, ReportResponse
from ..services.groq_client import GroqUnavailable, generate_clinical_report

router = APIRouter(tags=["report"])


@router.post("/report", response_model=ReportResponse)
def report(payload: ReportRequest) -> ReportResponse:
    """Structured evidence -> a short screening-support narrative.

    Returns 503 when GROQ_API_KEY is unset or the Groq call fails; the rest of
    the API stays usable without a key.
    """
    try:
        result = generate_clinical_report(
            payload.assessment.model_dump(),
            payload.evidence.model_dump(),
        )
    except GroqUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ReportResponse(**result)
