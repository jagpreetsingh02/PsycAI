"""The Groq proxy: `/api/chat`, `/api/tooltip`, `/api/report-summary`.

"Proxy" is the operative word — the browser never sees the Groq key, never
chooses the model, and never supplies a system prompt. Each handler takes a
narrow, validated payload, and `services.groq_client` prepends the guide
persona server-side.

Guards, in order of how they fire:

* pydantic caps every string length and list length before a handler runs;
* only `user`/`assistant` roles survive validation, so a client cannot inject a
  second system prompt through the transcript;
* a per-IP sliding window limits how often the upstream can be called at all;
* Groq failures and a missing key both surface as 503, leaving the rest of the
  API usable without a key.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ..config import DISCLAIMER
from ..services.feature_catalog import describe, known_features
from ..services.groq_client import (
    GroqUnavailable,
    guide_chat,
    guide_report_summary,
    guide_tooltip,
)
from ..services.registry import registry

router = APIRouter(tags=["guide"])


# ---------------------------------------------------------------- rate limit

# Requests per IP per window. In-process and therefore per-worker — enough to
# stop a runaway client or a hot render loop from burning the Groq quota, which
# is the threat this app actually has. A multi-worker deployment would need a
# shared store.
RATE_LIMIT = 20
RATE_WINDOW_S = 60.0

_hits: dict[str, deque[float]] = defaultdict(deque)


def _rate_limit(request: Request) -> None:
    """Sliding-window limiter keyed on the caller's IP. Raises 429."""
    key = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _hits[key]

    while window and now - window[0] > RATE_WINDOW_S:
        window.popleft()

    if len(window) >= RATE_LIMIT:
        retry_after = int(RATE_WINDOW_S - (now - window[0])) + 1
        raise HTTPException(
            429,
            f"Too many guide requests. Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )

    window.append(now)


# ------------------------------------------------------------------ schemas


class ChatTurn(BaseModel):
    """One transcript turn. `system` is deliberately not an allowed role."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatContext(BaseModel):
    """Where the user is and, on the results page, what they are looking at."""

    stage: str | None = Field(None, max_length=40)
    status: str | None = Field(None, max_length=40)
    confidence: float | None = None
    scores: dict[str, float] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "messages": [{"role": "user", "content": "What is HRV?"}],
                    "context": {"stage": "digital"},
                }
            ]
        }
    )

    messages: list[ChatTurn] = Field(..., min_length=1, max_length=20)
    context: ChatContext | None = None


class ChatResponse(BaseModel):
    reply: str
    model: str | None = None
    disclaimer: str


class TooltipRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"feature": "HRV_Index", "value": 55.4}]
        }
    )

    feature: str = Field(..., max_length=64, description="One of the 18 feature names.")
    value: float | None = Field(None, description="The user's current value, if any.")


class TooltipResponse(BaseModel):
    feature: str
    label: str
    unit: str
    modality: str
    explanation: str
    model: str | None = None


class SummaryParameter(BaseModel):
    """One parameter as the results dashboard sees it."""

    name: str = Field(..., max_length=64)
    value: float
    shap: float = 0.0
    source: str | None = Field(None, max_length=32)


class SummaryAssessment(BaseModel):
    mental_health_status: str = Field(..., max_length=40)
    class_probabilities: dict[str, float] = Field(default_factory=dict)
    severity_scores: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = None


class SummaryEvidence(BaseModel):
    modality_weights: dict[str, float] = Field(default_factory=dict)
    coverage: float | None = None


class ReportSummaryRequest(BaseModel):
    assessment: SummaryAssessment
    evidence: SummaryEvidence = Field(default_factory=SummaryEvidence)
    parameters: list[SummaryParameter] = Field(default_factory=list, max_length=18)


class ReportSummaryResponse(BaseModel):
    narrative: str
    key_findings: list[str] = Field(default_factory=list)
    recommendation: str = ""
    disclaimer: str
    model: str | None = None


# ------------------------------------------------------------------ handlers


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """The mascot guide's conversational reply."""
    _rate_limit(request)
    try:
        result = guide_chat(
            [t.model_dump() for t in payload.messages],
            payload.context.model_dump() if payload.context else None,
        )
    except GroqUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return ChatResponse(**result)


@router.post("/tooltip", response_model=TooltipResponse)
def tooltip(payload: TooltipRequest, request: Request) -> TooltipResponse:
    """A plain-language explanation of one parameter, for its "i" button."""
    _rate_limit(request)
    try:
        feature = describe(payload.feature, registry.fusion_meta)
    except KeyError as exc:
        raise HTTPException(
            404,
            f"Unknown feature {payload.feature!r}. Expected one of: "
            f"{', '.join(known_features())}",
        ) from exc

    try:
        result = guide_tooltip(feature, payload.value)
    except GroqUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return TooltipResponse(**result)


@router.post("/report-summary", response_model=ReportSummaryResponse)
def report_summary(payload: ReportSummaryRequest, request: Request) -> ReportSummaryResponse:
    """The empathetic, user-facing read of a finished assessment."""
    _rate_limit(request)

    # Enrich each parameter with its plain-language label before it reaches the
    # prompt, so the narrative can name markers the way the user sees them.
    parameters: list[dict[str, Any]] = []
    for p in payload.parameters:
        entry: dict[str, Any] = p.model_dump()
        try:
            entry.update(describe(p.name, registry.fusion_meta))
        except KeyError:
            # Not one of the 18 — pass it through unlabelled rather than 400ing
            # a whole summary over one stray row.
            entry.setdefault("label", p.name)
            entry.setdefault("unit", "")
        parameters.append(entry)

    try:
        result = guide_report_summary(
            payload.assessment.model_dump(),
            payload.evidence.model_dump(),
            parameters,
        )
    except GroqUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc

    result.setdefault("disclaimer", DISCLAIMER)
    return ReportSummaryResponse(**result)
