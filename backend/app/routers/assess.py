"""`POST /assess` — the orchestrator behind the wizard's final step.

Takes whatever the wizard collected, assembles the 18-vector in
`fusion_meta.json` order (imputing anything absent with the training mean), runs
the fusion net and the GBM baseline, computes SHAP, folds in the face/speech
expert votes, and asks Groq for a narrative. One request, the whole payload.

Confidence is explicitly discounted when modalities were skipped: a screening
built on imputed means is weaker evidence than one built on measurements, and
the response says so rather than hiding it.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..config import DISCLAIMER
from ..services.extraction import impute_missing
from ..services.groq_client import GroqUnavailable, generate_clinical_report
from ..services.inference import predict_fusion, predict_tabular, shap_contributions
from ..services.registry import registry

router = APIRouter(tags=["assess"])


class AssessRequest(BaseModel):
    features: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Features collected in the wizard: the two self-report sliders, the "
            "seven digital/physiological values, and the measured "
            "Typing_Speed_WPM."
        ),
    )
    vision: dict[str, Any] | None = Field(
        None, description="The /extract/vision response, verbatim."
    )
    audio: dict[str, Any] | None = Field(
        None, description="The /extract/audio response, verbatim."
    )
    include_report: bool = True


def _merge(source: dict[str, Any] | None) -> tuple[dict[str, float], dict[str, Any]]:
    """Pull {name: value} and {name: provenance} out of an extraction payload."""
    values: dict[str, float] = {}
    provenance: dict[str, Any] = {}
    for name, entry in ((source or {}).get("features") or {}).items():
        if isinstance(entry, dict) and "value" in entry:
            values[name] = float(entry["value"])
            provenance[name] = entry
        elif isinstance(entry, (int, float)):
            values[name] = float(entry)
            provenance[name] = {"value": float(entry), "source": "measured"}
    return values, provenance


@router.post("/assess")
def assess(payload: AssessRequest) -> dict[str, Any]:
    if registry.fusion_meta is None or registry.fusion_model is None:
        raise HTTPException(503, "Fusion model unavailable; cannot assess.")

    feature_order = registry.fusion_meta["features"]

    # ---- assemble the 18-vector ----------------------------------------
    collected = {k: float(v) for k, v in payload.features.items()}
    vision_values, vision_prov = _merge(payload.vision)
    audio_values, audio_prov = _merge(payload.audio)

    provided = {**collected, **vision_values, **audio_values}
    row, imputed = impute_missing(provided, feature_order)

    provenance: dict[str, Any] = {}
    for name in feature_order:
        if name in vision_prov:
            provenance[name] = {**vision_prov[name], "modality": "facial"}
        elif name in audio_prov:
            provenance[name] = {**audio_prov[name], "modality": "acoustic"}
        elif name in collected:
            provenance[name] = {
                "value": round(row[name], 4),
                "source": "measured" if name == "Typing_Speed_WPM" else "self_reported",
                "detail": "Measured by the in-app typing test."
                if name == "Typing_Speed_WPM"
                else "Entered in the wizard.",
                "modality": _group_of(name, registry.fusion_meta["groups"]),
            }
        else:
            provenance[name] = {
                "value": round(row[name], 4),
                "source": "imputed",
                "detail": "Not provided — filled with the training-set mean.",
                "modality": _group_of(name, registry.fusion_meta["groups"]),
            }

    # ---- run the models -------------------------------------------------
    fusion = predict_fusion(registry, row)
    try:
        tabular = predict_tabular(registry, row)
    except Exception:  # noqa: BLE001 - GBM is corroboration, not the headline
        tabular = None

    try:
        shap_values = shap_contributions(registry, row, fusion["predicted_class"])
    except Exception as exc:  # noqa: BLE001
        shap_values = []
        shap_error = f"{type(exc).__name__}: {exc}"
    else:
        shap_error = None

    # ---- expert votes ---------------------------------------------------
    experts: dict[str, Any] = {}
    if payload.vision and payload.vision.get("expert"):
        experts["facial_expert"] = payload.vision["expert"]
    if payload.audio and payload.audio.get("expert"):
        experts["speech_expert"] = payload.audio["expert"]

    # ---- honest confidence discount -------------------------------------
    modalities_present = {
        "facial": bool(vision_values),
        "acoustic": bool(audio_values),
        "behavioral": any(
            n in collected for n in registry.fusion_meta["groups"]["behavioral"]
        ),
        "physiological": any(
            n in collected for n in registry.fusion_meta["groups"]["physiological"]
        ),
    }
    coverage = sum(modalities_present.values()) / len(modalities_present)
    raw_conf = fusion["confidence"]
    adjusted = round(raw_conf * (0.6 + 0.4 * coverage), 6)

    payload_out: dict[str, Any] = {
        "primary_assessment": {
            "mental_health_status": fusion["predicted_class"],
            "class_probabilities": fusion["class_probs"],
            "severity_scores": fusion["scores"],
            "confidence": raw_conf,
            "confidence_adjusted": adjusted,
        },
        "evidence_streams": {
            "modality_weights": fusion["modality_weights"],
            "modalities_present": modalities_present,
            "coverage": round(coverage, 3),
            **experts,
        },
        "explainability": {
            "shap": shap_values,
            "top_shap": shap_values[:8],
            "shap_error": shap_error,
        },
        "feature_provenance": provenance,
        "features": {k: round(v, 4) for k, v in row.items()},
        "imputed_features": imputed,
        "baseline_tabular": tabular,
        "notes": ((payload.vision or {}).get("notes") or [])
        + ((payload.audio or {}).get("notes") or []),
        "report": None,
        "report_error": None,
        "disclaimer": DISCLAIMER,
    }

    if payload.include_report:
        try:
            payload_out["report"] = generate_clinical_report(
                {
                    "mental_health_status": fusion["predicted_class"],
                    "class_probabilities": fusion["class_probs"],
                    "severity_scores": fusion["scores"],
                },
                {
                    "modality_weights": fusion["modality_weights"],
                    "facial_expert": experts.get("facial_expert"),
                    "speech_expert": experts.get("speech_expert"),
                    "top_markers": [s["feature"] for s in shap_values[:3]],
                },
            )
        except GroqUnavailable as exc:
            payload_out["report_error"] = str(exc)

    return payload_out


def _group_of(name: str, groups: dict[str, list[str]]) -> str | None:
    for group, cols in groups.items():
        if name in cols:
            return group
    return None
