"""Explainability endpoints.

`/explain/shap` is live. `/explain/gradcam` is live when a face image is
supplied — it hooks `model.features[-1]`, exactly the layer the training script
used.
"""

from __future__ import annotations

import base64
import io
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..schemas import FeatureRequest
from ..services.preprocessing import MissingFeatures, preprocess_image
from ..services.inference import shap_contributions
from ..services.registry import registry

router = APIRouter(prefix="/explain", tags=["explain"])


@router.post("/shap")
def shap(payload: FeatureRequest) -> dict[str, Any]:
    """Features -> per-feature SHAP contributions from the GBM."""
    if registry.tabular is None:
        raise HTTPException(503, "Tabular model unavailable.")
    try:
        values = shap_contributions(registry, payload.features)
    except MissingFeatures as exc:
        raise HTTPException(
            422,
            {"error": "missing required features", "missing": exc.missing, "expected": exc.expected},
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"SHAP failed: {type(exc).__name__}: {exc}") from exc
    return {"shap": values, "top_shap": values[:8]}


@router.post("/gradcam")
async def gradcam(file: UploadFile = File(...)) -> dict[str, Any]:
    """Image -> base64 Grad-CAM heatmap overlay on the face expert."""
    import cv2
    import numpy as np
    import torch

    if registry.face_model is None:
        raise HTTPException(503, "Face model unavailable.")

    raw = await file.read()
    if not raw:
        raise HTTPException(422, "No image data received.")

    model, meta, labels = registry.face_model, registry.face_meta, registry.face_labels
    x = preprocess_image(raw, meta).to(registry.device)

    feats: dict[str, torch.Tensor] = {}
    grads: dict[str, torch.Tensor] = {}
    layer = model.features[-1]  # same layer the training script hooked
    h1 = layer.register_forward_hook(lambda m, i, o: feats.__setitem__("v", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    try:
        out = model(x)
        cls = int(out.argmax(1).item())
        model.zero_grad()
        out[0, cls].backward()
        w = grads["v"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * feats["v"]).sum(1)).squeeze().detach().cpu().numpy()
    finally:
        h1.remove()
        h2.remove()

    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # Overlay the heatmap on the original image.
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    size = int(meta["img_size"])
    arr = cv2.resize(arr, (size, size))
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (size, size))), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(arr, 0.55, heat, 0.45, 0)
    ok, buf = cv2.imencode(".png", overlay)
    if not ok:
        raise HTTPException(500, "Could not encode the Grad-CAM overlay.")

    return {
        "gradcam": base64.b64encode(buf.tobytes()).decode(),
        "emotion": labels[cls],
        "target_layer": "features[-1]",
    }
