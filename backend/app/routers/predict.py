"""Prediction endpoints — the tabular classifier and the two media experts.

`/predict/fusion` is gone for good: that model scored 20% macro-F1, below the
25% random baseline.

`/predict/tabular` is back, now over the **retrained 21-feature** classifier
(the original 18 markers + Depression/Anxiety/Stress). Read the note on
`/demo/feature-shap` below before quoting its accuracy at anyone.
"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..config import DISCLAIMER
from ..schemas import FeatureRequest
from ..services.inference import predict_face, predict_speech, predict_tabular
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


@router.post("/tabular")
def tabular(payload: FeatureRequest):
    """21 features (18 markers + D/A/S) -> class probabilities + D/A/S regressions."""
    _require("tabular")
    try:
        result = predict_tabular(registry, payload.full_features())
    except MissingFeatures as exc:
        raise _bad_features(exc) from exc
    return {**result, "disclaimer": DISCLAIMER}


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


# --------------------------------------------------------------------------
# Demo-only: the GBM over the 18 synthetic features. Kept for the SHAP
# visualisation, clearly labelled, and deliberately NOT on /predict.
# --------------------------------------------------------------------------

demo_router = APIRouter(prefix="/demo", tags=["demo"])

# The old wording ("features are synthetic noise") is no longer accurate now
# that D/A/S are in the feature set: those three DO carry signal. What is worth
# warning about is the opposite — the model looks strong largely because it can
# read the severity scores the user typed in.
DEMO_WARNING = (
    "The 18 behavioural markers are synthetic noise (audit: max inter-feature "
    "correlation 0.044, all |rho| < 0.05 vs target). Any apparent accuracy here "
    "comes from Depression/Anxiety/Stress, which the user supplied — the model "
    "is largely re-deriving the label from the scores, not inferring it from "
    "behaviour. Use for SHAP visualisation, not as evidence of predictive power."
)


@demo_router.post("/feature-shap")
def feature_shap(payload: FeatureRequest):
    """18 features -> GBM output + SHAP contributions. Demonstration only."""
    _require("tabular")
    full = payload.full_features()
    try:
        result = predict_tabular(registry, full)
    except MissingFeatures as exc:
        raise _bad_features(exc) from exc

    try:
        from ..services.inference import shap_contributions

        values = shap_contributions(registry, full, result["predicted_class"])
    except Exception as exc:  # noqa: BLE001 - the demo still renders without SHAP
        values = []
        result["shap_error"] = f"{type(exc).__name__}: {exc}"

    return {
        **result,
        "shap": values,
        "top_shap": values[:8],
        "warning": DEMO_WARNING,
        "disclaimer": DISCLAIMER,
    }
