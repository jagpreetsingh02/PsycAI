"""`POST /assess` — the orchestrator behind the wizard's final step.

Architecture after the data audit:

1. **Retrained 21-feature classifier** (18 markers + D/A/S) decides the status.
   The vector is built in `tabular_models.pkl["features"]` order.
2. **Threshold classifier** over the D+A+S composite runs alongside as a
   cross-check — DASS-style scoring, no learning. When the two disagree, that
   disagreement is surfaced rather than hidden.
3. **Face expert** (EfficientNet-B0) and **speech expert** (SpeechCNN) vote from
   raw media. Trained on separate, unlinked datasets, so they corroborate —
   they never move the status.
4. **Confidence fusion** turns each expert's softmax confidence into a modality
   weight. No trained gate network.

The audit showed the 18 behavioural features are synthetic noise; the signal in
the retrained model comes from D/A/S, which the user supplies. See the
`classifier_caveat` field in the response — the accuracy is largely the model
re-deriving the label from the scores.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..config import DISCLAIMER
from ..models.confidence_fusion import fuse_experts
from ..services.extraction import impute_missing
from ..services.feature_catalog import FEATURE_GROUPS
from ..services.groq_client import GroqUnavailable, generate_clinical_report
from ..services.inference import predict_tabular, shap_contributions
from ..services.registry import registry

router = APIRouter(tags=["assess"])


class AssessRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "depression_score": 19.1,
                    "anxiety_score": 16.8,
                    "stress_score": 23.2,
                    "context_features": {"Sleep_Quality": 3, "Heart_Rate_BPM": 88},
                }
            ]
        }
    }

    depression_score: float = Field(..., ge=0, le=34, description="0-34")
    anxiety_score: float = Field(..., ge=0, le=24, description="0-24")
    stress_score: float = Field(..., ge=0, le=39, description="0-39")

    context_features: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "The 10 behavioural/physiological values. Contextual evidence only "
            "— they do not influence the classification."
        ),
    )
    vision: dict[str, Any] | None = Field(
        None, description="The /extract/vision response, verbatim."
    )
    audio: dict[str, Any] | None = Field(
        None, description="The /extract/audio response, verbatim."
    )
    include_report: bool = True


# The gate reports its weights over evidence *sources* — the self-report anchor,
# the face expert, the speech expert — while feature_catalog groups features by
# sensor *family*. Both vocabularies are meaningful, but a feature has to be
# tagged in the gate's terms or the UI cannot join a marker to the weight it
# contributed to. Without this, the same marker landed in a different bucket
# depending only on whether it was supplied or imputed.
CANONICAL_MODALITY = {
    "behavioral": "behavioral_physiological",
    "physiological": "behavioral_physiological",
    "behavioral_physiological": "behavioral_physiological",
    "acoustic": "speech",
    "speech": "speech",
    "facial": "facial",
}


def _canonical_modality(group: str | None) -> str | None:
    """Map a sensor family onto the evidence source the gate weights."""
    return CANONICAL_MODALITY.get(group, group)


def _provenance(source: dict[str, Any] | None, modality: str) -> dict[str, Any]:
    """Lift {name: {value, source, ...}} out of an extraction payload."""
    out: dict[str, Any] = {}
    for name, entry in ((source or {}).get("features") or {}).items():
        if isinstance(entry, dict) and "value" in entry:
            out[name] = {**entry, "modality": modality}
        elif isinstance(entry, (int, float)):
            out[name] = {"value": float(entry), "source": "measured", "modality": modality}
    return out


@router.post("/assess")
def assess(payload: AssessRequest) -> dict[str, Any]:
    if registry.threshold is None:
        raise HTTPException(503, "Threshold classifier unavailable; cannot assess.")

    # 1. Threshold classifier — the DASS-style cross-check.
    threshold_result = registry.threshold.predict(
        depression=payload.depression_score,
        anxiety=payload.anxiety_score,
        stress=payload.stress_score,
    )

    # 2. Contextual markers, with provenance. Collected first so the 21-vector
    #    can be assembled from them.
    provenance: dict[str, Any] = {}
    provenance.update(_provenance(payload.vision, "facial"))
    provenance.update(_provenance(payload.audio, "speech"))
    for name, value in payload.context_features.items():
        provenance[name] = {
            "value": value,
            "source": "measured" if name == "Typing_Speed_WPM" else "self_reported",
            "detail": (
                "Measured by the in-app typing test."
                if name == "Typing_Speed_WPM"
                else "Entered in the wizard."
            ),
            "modality": "behavioral_physiological",
        }

    # 3. Retrained 21-feature classifier. The vector is built in the order the
    #    bundle stores, which is what the scaler and classifier were fitted on.
    tabular_result: dict[str, Any] | None = None
    tabular_error: str | None = None
    shap_values: list[dict[str, Any]] = []
    imputed: list[str] = []

    if registry.tabular is not None:
        supplied = {name: float(p["value"]) for name, p in provenance.items()}
        supplied.update(
            {
                "Depression_Score": payload.depression_score,
                "Anxiety_Score": payload.anxiety_score,
                "Stress_Score": payload.stress_score,
            }
        )
        row, imputed = impute_missing(supplied, registry.tabular["features"])
        for name in imputed:
            provenance.setdefault(
                name,
                {
                    "value": round(row[name], 4),
                    "source": "imputed",
                    "detail": "Not provided — filled with the training mean.",
                    "modality": _canonical_modality(_group_of(name)),
                },
            )
        try:
            tabular_result = predict_tabular(registry, row)
            shap_values = shap_contributions(registry, row, tabular_result["predicted_class"])
        except Exception as exc:  # noqa: BLE001 - fall back to the threshold
            tabular_error = f"{type(exc).__name__}: {exc}"
            tabular_result = None

    # 4. The classifier decides the status when it is available; the threshold
    #    classifier is the fallback and, either way, the cross-check.
    threshold_only = dict(threshold_result)
    if tabular_result is not None:
        threshold_result = {
            **threshold_result,
            "mental_health_status": tabular_result["predicted_class"],
            "class_probabilities": tabular_result["class_probs"],
        }

    # 5. Expert votes, taken from the extraction payloads the wizard already has.
    face_result = (payload.vision or {}).get("expert")
    speech_result = (payload.audio or {}).get("expert")

    # 6. Confidence fusion.
    fused = fuse_experts(threshold_result, face_result, speech_result)

    # 7. Narrative.
    report: dict[str, Any] | None = None
    report_error: str | None = None
    if payload.include_report:
        try:
            report = generate_clinical_report(
                {
                    "mental_health_status": fused["mental_health_status"],
                    "class_probabilities": fused["class_probabilities"],
                    "severity_scores": fused["severity_scores"],
                },
                {
                    "modality_weights": fused["modality_weights"],
                    "facial_expert": fused["evidence_streams"].get("facial_expert"),
                    "speech_expert": fused["evidence_streams"].get("speech_expert"),
                    "top_markers": list(provenance)[:3],
                },
            )
        except GroqUnavailable as exc:
            report_error = str(exc)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "primary_assessment": {
            "mental_health_status": fused["mental_health_status"],
            "class_probabilities": fused["class_probabilities"],
            "severity_scores": fused["severity_scores"],
            "composite_score": fused["composite_score"],
            "composite_max": fused.get("composite_max"),
            "thresholds": fused.get("thresholds"),
            "method": "composite_threshold",
        },
        "classifier": {
            "method": "gbm_21_feature" if tabular_result else "composite_threshold",
            "error": tabular_error,
            "caveat": (
                "The 18 behavioural markers are synthetic noise (audit: max inter-feature correlation 0.044, all |rho| < 0.05 vs target). The retrained classifier scores well largely because Depression/Anxiety/Stress are in its input and the user supplied them - it is substantially re-deriving the label from the scores rather than inferring it from behaviour. The threshold cross-check below makes the same calculation explicitly."
            ),
        },
        "threshold_crosscheck": {
            "mental_health_status": threshold_only["mental_health_status"],
            "class_probabilities": threshold_only["class_probabilities"],
            "composite_score": threshold_only["composite_score"],
            "agrees": (
                threshold_only["mental_health_status"] == fused["mental_health_status"]
            ),
        },
        "regressed_scores": (tabular_result or {}).get("scores"),
        "imputed_features": imputed,
        "evidence_streams": fused["evidence_streams"],
        "modality_weights": fused["modality_weights"],
        "corroboration": fused["corroboration"],
        "corroboration_note": fused["corroboration_note"],
        "context_features": provenance,
        "explainability": {
            "gradcam_heatmap": None,
            "shap": shap_values,
            "top_shap": shap_values[:8],
            "note": (
                "SHAP is over the 21-feature classifier. Expect Depression/"
                "Anxiety/Stress to dominate — they are user-supplied, so treat "
                "their attribution as bookkeeping rather than insight. Grad-CAM "
                "explains the face expert; call /explain/gradcam with the image."
            ),
        },
        "notes": ((payload.vision or {}).get("notes") or [])
        + ((payload.audio or {}).get("notes") or []),
        "report": report,
        "report_error": report_error,
        "disclaimer": DISCLAIMER,
    }


def _group_of(name: str) -> str | None:
    """Modality group for a feature name, from the catalogue."""
    for group, cols in FEATURE_GROUPS.items():
        if name in cols:
            return group
    return None
