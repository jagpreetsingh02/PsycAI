"""Prediction endpoints.

Live: `/predict/tabular`, `/predict/fusion`.
Stubbed (501): `/predict/face`, `/predict/speech`.
"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..config import DISCLAIMER
from ..schemas import FeatureRequest, FusionPrediction, TabularPrediction
from ..services.inference import predict_fusion, predict_tabular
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


@router.post("/face", status_code=501)
async def face(file: UploadFile = File(...)) -> None:
    """Not implemented yet — image -> emotion + facial stress + confidence."""
    raise HTTPException(
        status_code=501,
        detail=(
            "Not implemented yet. /predict/face will return emotion, mapped "
            "facial stress level and confidence from face_effb0_best.pth. The "
            "model and its preprocessing (preprocess_image) are already loaded "
            "and ready to wire up."
        ),
    )


@router.post("/speech", status_code=501)
async def speech(file: UploadFile = File(...)) -> None:
    """Not implemented yet — wav -> emotion + speech stress + confidence."""
    raise HTTPException(
        status_code=501,
        detail=(
            "Not implemented yet. /predict/speech will return emotion, mapped "
            "speech stress level and confidence from speech_cnn_best.pth. The "
            "model and its preprocessing (preprocess_audio) are ready; note "
            "librosa must be installed for audio decoding."
        ),
    )
