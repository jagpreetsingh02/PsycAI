"""Inference for the two live prediction paths.

Keeps the routers thin: they validate and shape the HTTP layer, this module
runs the models. Both paths read their feature order, class order and target
names from the artifact they belong to — never from a constant.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .preprocessing import vectorize_features
from .registry import ModelRegistry


def predict_tabular(reg: ModelRegistry, features: dict[str, float]) -> dict[str, Any]:
    """GBM baseline — class probabilities plus the three severity scores."""
    bundle = reg.tabular
    assert bundle is not None  # guarded by the router

    feature_names = bundle["features"]
    class_order = bundle["class_order"]

    row = vectorize_features(features, feature_names)
    scaled = bundle["scaler"].transform(row)

    proba = bundle["classifier"].predict_proba(scaled)[0]
    # Map through classes_ rather than assuming positional alignment: the
    # classifier was fitted on integer labels that index into class_order.
    class_probs = {
        class_order[int(cls)]: round(float(p), 6)
        for cls, p in zip(bundle["classifier"].classes_, proba)
    }
    # Re-key in the canonical class_order for stable, predictable output.
    class_probs = {c: class_probs.get(c, 0.0) for c in class_order}

    predicted = max(class_probs, key=class_probs.__getitem__)
    scores = {
        target: round(float(model.predict(scaled)[0]), 3)
        for target, model in bundle["regressors"].items()
    }

    return {
        "class_probs": class_probs,
        "predicted_class": predicted,
        "confidence": class_probs[predicted],
        "scores": scores,
        "model_backend": bundle.get("backend", "unknown"),
    }


def predict_fusion(reg: ModelRegistry, features: dict[str, float]) -> dict[str, Any]:
    """Fusion net — class probabilities, severity scores, and gate weights."""
    import torch

    meta = reg.fusion_meta
    model = reg.fusion_model
    assert meta is not None and model is not None  # guarded by the router

    row = vectorize_features(features, meta["features"])
    scaled = reg.feature_scaler.transform(row).astype("float32")
    x = torch.tensor(scaled, device=reg.device)

    with torch.no_grad():
        logits, reg_pred, gate = model(x, return_gate=True)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        # Targets were standardised during training, so invert before returning.
        scores_raw = reg.target_scaler.inverse_transform(reg_pred.cpu().numpy())[0]
        gate_w = gate[0].cpu().numpy()

    class_probs = {
        c: round(float(p), 6) for c, p in zip(meta["class_order"], probs)
    }
    predicted = max(class_probs, key=class_probs.__getitem__)

    return {
        "class_probs": class_probs,
        "predicted_class": predicted,
        "confidence": class_probs[predicted],
        "scores": {
            t: round(float(v), 3)
            for t, v in zip(meta["reg_targets"], scores_raw)
        },
        "modality_weights": {
            g: round(float(w), 6) for g, w in zip(meta["groups"].keys(), gate_w)
        },
        "expert_votes": {},
    }
