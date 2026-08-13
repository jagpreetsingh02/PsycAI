"""Late fusion by expert confidence weighting.

No trained network. Each modality's weight is its own expert's softmax
confidence, normalised across whatever was actually provided. This is still
multimodal fusion — it is just done at inference from models that work, rather
than through a gate network trained on noise.

The face and speech experts are trained on separate, unlinked datasets, so they
can only ever *corroborate* the threshold result. They never move the status.
`corroboration` reports whether they independently landed on the same level.
"""

from __future__ import annotations

from typing import Any

# The threshold classifier is the anchor: it is the only stream that determines
# the status, so it always carries the largest single weight.
ANCHOR_WEIGHT = 1.0
ANCHOR_KEY = "behavioral_physiological"


def fuse_experts(
    threshold_result: dict[str, Any],
    face_result: dict[str, Any] | None = None,
    speech_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine the threshold classifier with any available expert votes."""
    final: dict[str, Any] = {
        "mental_health_status": threshold_result["mental_health_status"],
        "class_probabilities": threshold_result["class_probabilities"],
        "severity_scores": threshold_result["component_scores"],
        "composite_score": threshold_result["composite_score"],
        "composite_max": threshold_result.get("composite_max"),
        "thresholds": threshold_result.get("thresholds"),
    }

    contributions: dict[str, float] = {ANCHOR_KEY: ANCHOR_WEIGHT}
    evidence: dict[str, Any] = {}

    if face_result and not face_result.get("error"):
        conf = float(face_result.get("confidence", 0.5))
        contributions["facial"] = conf
        evidence["facial_expert"] = {
            "emotion": face_result.get("emotion"),
            "confidence": round(conf, 3),
            "stress_level": face_result.get("stress_level"),
        }

    if speech_result and not speech_result.get("error"):
        conf = float(speech_result.get("confidence", 0.5))
        contributions["speech"] = conf
        evidence["speech_expert"] = {
            "emotion": speech_result.get("emotion"),
            "confidence": round(conf, 3),
            "stress_level": speech_result.get("stress_level"),
        }

    total = sum(contributions.values()) or 1.0
    modality_weights = {k: round(v / total, 3) for k, v in contributions.items()}

    status = threshold_result["mental_health_status"]
    corroboration = [
        name
        for name, expert in (
            ("facial", evidence.get("facial_expert")),
            ("speech", evidence.get("speech_expert")),
        )
        if expert and expert.get("stress_level") == status
    ]

    final["modality_weights"] = modality_weights
    final["evidence_streams"] = evidence
    final["corroboration"] = corroboration
    final["corroboration_note"] = (
        f"{len(corroboration)} of {len(evidence)} expert(s) corroborate the assessment"
        if evidence
        else "No auxiliary experts provided"
    )
    return final
