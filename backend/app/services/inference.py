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


def predict_face(reg: ModelRegistry, image_bytes: bytes) -> dict[str, Any]:
    """Face expert — emotion, mapped stress level, confidence, full softmax."""
    import torch

    from ..utils.mappings import emotion_to_stress
    from .preprocessing import preprocess_image

    meta, model, labels = reg.face_meta, reg.face_model, reg.face_labels
    assert meta is not None and model is not None and labels is not None

    x = preprocess_image(image_bytes, meta).to(reg.device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()

    idx = int(probs.argmax())
    emotion = labels[idx]
    return {
        "emotion": emotion,
        "stress_level": emotion_to_stress(meta, emotion),
        "confidence": round(float(probs[idx]), 6),
        "probs": {l: round(float(p), 6) for l, p in zip(labels, probs)},
    }


def predict_speech(reg: ModelRegistry, wav_bytes: bytes) -> dict[str, Any]:
    """Speech expert — emotion, mapped stress level, confidence, full softmax."""
    import torch

    from ..utils.mappings import emotion_to_stress
    from .preprocessing import preprocess_audio

    meta, model, labels = reg.speech_meta, reg.speech_model, reg.speech_labels
    assert meta is not None and model is not None and labels is not None

    x = preprocess_audio(wav_bytes, meta).to(reg.device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()

    idx = int(probs.argmax())
    emotion = labels[idx]
    return {
        "emotion": emotion,
        "stress_level": emotion_to_stress(meta, emotion),
        "confidence": round(float(probs[idx]), 6),
        "probs": {l: round(float(p), 6) for l, p in zip(labels, probs)},
    }


def _native_lgbm_contribs(classifier, scaled: "np.ndarray", n_features: int):
    """Exact TreeSHAP straight from the LightGBM booster, or None if not LightGBM.

    Preferred over the `shap` package purely for footprint: importing `shap`
    drags in matplotlib, numba and llvmlite, which on top of torch and the four
    loaded models pushed the container past a 512MB cap and got the process
    OOM-killed mid-request. The booster computes the same TreeSHAP values with
    no extra import at all.

    LightGBM returns (n_samples, n_classes * (n_features + 1)), laid out class
    major with each class's per-feature contributions followed by its expected
    value; that trailing column is dropped here.
    """
    booster = getattr(classifier, "booster_", None)
    if booster is None:
        return None

    raw = np.asarray(booster.predict(scaled, pred_contrib=True))
    per_class = n_features + 1
    if raw.ndim != 2 or raw.shape[1] % per_class:
        return None  # unexpected layout — let the caller fall back
    n_classes = raw.shape[1] // per_class
    return raw.reshape(raw.shape[0], n_classes, per_class)[:, :, :n_features]


def shap_contributions(
    reg: ModelRegistry, features: dict[str, float], predicted_class: str | None = None
) -> list[dict[str, Any]]:
    """Per-feature SHAP contributions from the GBM, for the predicted class."""
    bundle = reg.tabular
    assert bundle is not None

    names = bundle["features"]
    class_order = bundle["class_order"]
    row = vectorize_features(features, names)
    scaled = bundle["scaler"].transform(row)

    values = _native_lgbm_contribs(bundle["classifier"], scaled, len(names))
    if values is not None:
        # (n, n_classes, n_features) -> the predicted class's row.
        col = class_order.index(predicted_class) if predicted_class in class_order else None
        values = values[0, col] if col is not None else np.abs(values[0]).mean(axis=0)
    else:
        # sklearn HistGradientBoosting artifacts still need the shap package.
        import shap

        values = np.asarray(shap.TreeExplainer(bundle["classifier"]).shap_values(scaled))
        # LightGBM multiclass gives (n, n_features, n_classes); older/binary
        # layouts can differ, so collapse defensively rather than assume one.
        if values.ndim == 3:
            col = class_order.index(predicted_class) if predicted_class in class_order else None
            values = values[0, :, col] if col is not None else np.abs(values[0]).mean(axis=1)
        else:
            values = values[0]

    out = [
        {"feature": n, "value": round(float(v), 6), "input": round(float(features[n]), 4)}
        for n, v in zip(names, values)
    ]
    out.sort(key=lambda d: abs(d["value"]), reverse=True)
    return out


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
