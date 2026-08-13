"""Explainability endpoints — both stubbed (501) for now."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..schemas import FeatureRequest

router = APIRouter(prefix="/explain", tags=["explain"])


@router.post("/shap", status_code=501)
def shap(payload: FeatureRequest) -> None:
    """Not implemented yet — features -> per-feature SHAP contributions (GBM)."""
    raise HTTPException(
        status_code=501,
        detail=(
            "Not implemented yet. /explain/shap will return per-feature SHAP "
            "contributions from the loaded GBM classifier via "
            "shap.TreeExplainer. Requires the `shap` package."
        ),
    )


@router.post("/gradcam", status_code=501)
async def gradcam(file: UploadFile = File(...)) -> None:
    """Not implemented yet — image -> base64 Grad-CAM heatmap overlay."""
    raise HTTPException(
        status_code=501,
        detail=(
            "Not implemented yet. /explain/gradcam will hook "
            "model.features[-1] on the loaded EfficientNet-B0 (see "
            "app.models.face.gradcam_target_layer) and return a base64 "
            "heatmap overlay."
        ),
    )
