"""Prediction endpoints.

Live: `/predict/tabular`, `/predict/fusion`.
Stubbed (501): `/predict/face`, `/predict/speech`.
"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..config import DISCLAIMER
from ..schemas import FeatureRequest, FusionPrediction, TabularPrediction
from ..services.inference import predict_face, predict_fusion, predict_speech, predict_tabular
from ..services.preprocessing import MissingFeatures
from ..services.registry import registry

router = APIRouter(prefix="/predict", tags=["predict"])


def _require(model_key: str) -> None:
    """503 with the load error when the needed artifact is not available."""
    if not registry.status()[model_key]["loaded"]:
        detail = registry.errors.get(model_key, "artifact not loaded")
        raise HTTPException(
            status_code=503,
            detail=f"{model_key} model unavailable: {detail}",
        )


def _bad_features(exc: MissingFeatures) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "error": "missing required features",
            "missing": exc.missing,
            "expected": exc.expected,
        },
    )


@router.post("/tabular", response_model=TabularPrediction)
def tabular(payload: FeatureRequest) -> TabularPrediction:
    """18 features -> class probabilities + Depression/Anxiety/Stress (GBM baseline)."""
    _require("tabular")
    try:
        result = predict_tabular(registry, payload.features)
    except MissingFeatures as exc:
        raise _bad_features(exc) from exc
    return TabularPrediction(**result, disclaimer=DISCLAIMER)


@router.post("/fusion", response_model=FusionPrediction)
def fusion(payload: FeatureRequest) -> FusionPrediction:
    """18 features -> class probabilities, D/A/S, and per-modality gate weights.

    Optional image/wav corroboration from the face and speech experts is not
    wired up yet; those experts are trained on unlinked datasets and will be
    attached as `expert_votes` evidence, never as inputs to the fusion net.
    """
    _require("fusion")
    try:
        result = predict_fusion(registry, payload.features)
    except MissingFeatures as exc:
        raise _bad_features(exc) from exc
    return FusionPrediction(**result, disclaimer=DISCLAIMER)


@router.post("/face")
async def face(file: UploadFile = File(...)):
    """Image -> emotion + facial stress level + confidence."""
    _require("face")
    raw = await file.read()
    if not raw:
        raise HTTPException(422, "No image data received.")
    try:
        return {**predict_face(registry, raw), "disclaimer": DISCLAIMER}
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not read image: {type(exc).__name__}: {exc}") from exc


@router.post("/speech")
async def speech(file: UploadFile = File(...)):
    """Wav -> emotion + speech stress level + confidence."""
    _require("speech")
    raw = await file.read()
    if not raw:
        raise HTTPException(422, "No audio data received.")
    try:
        return {**predict_speech(registry, raw), "disclaimer": DISCLAIMER}
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not read audio: {type(exc).__name__}: {exc}") from exc
