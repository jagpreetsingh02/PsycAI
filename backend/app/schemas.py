"""Pydantic v2 request/response schemas for the PsycAI API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# A complete 18-feature row, used as the OpenAPI example for both tabular and
# fusion requests. The source CSV is not shipped with the repo, so these values
# are the real training-set feature means recovered from `feature_scaler.mean_`
# in fusion_scalers.pkl — a genuine, in-distribution row rather than invented
# numbers. Key order matches the artifacts' feature list.
EXAMPLE_FEATURES: dict[str, float] = {
    "Sleep_Quality": 2.9931,
    "Social_Engagement": 2.9562,
    "Daily_App_Usage_Min": 251.2153,
    "Typing_Speed_WPM": 53.3431,
    "Session_Frequency": 10.0534,
    "Idle_Time_Min": 92.1334,
    "Facial_Emotion_Variance": 0.5496,
    "Eye_Blink_Rate": 21.9506,
    "Smile_Intensity": 0.4977,
    "Head_Motion_Index": 0.5006,
    "MFCC_Mean": -0.1645,
    "MFCC_Variance": 15.3838,
    "Pitch_Mean": 190.7478,
    "Speech_Rate": 4.0034,
    "Heart_Rate_BPM": 86.8456,
    "HRV_Index": 55.4389,
    "Skin_Temperature": 34.5003,
    "GSR_Level": 2.5238,
}


class FeatureRequest(BaseModel):
    """The 18 numerical features, keyed by name.

    Keys are validated against the feature list carried by each artifact, so
    ordering in the request body does not matter.
    """

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"features": EXAMPLE_FEATURES}]}
    )

    features: dict[str, float] = Field(
        ...,
        description=(
            "All 18 features by name. The exact list required is reported by "
            "GET /health under `tabular.features` / `fusion.features`."
        ),
    )


class TabularPrediction(BaseModel):
    """GBM baseline: class probabilities plus the three severity scores."""

    class_probs: dict[str, float] = Field(
        ..., description="Probability per class, ordered by the model's class_order."
    )
    predicted_class: str = Field(..., description="Highest-probability class.")
    confidence: float = Field(..., description="Probability of the predicted class.")
    scores: dict[str, float] = Field(
        ...,
        description="Depression (0-34), Anxiety (0-24) and Stress (0-39) estimates.",
    )
    model_backend: str = Field(..., description="Gradient-boosting backend used.")
    disclaimer: str


class FusionPrediction(BaseModel):
    """Fusion network: class probabilities, scores, and the gate weights."""

    class_probs: dict[str, float]
    predicted_class: str
    confidence: float
    scores: dict[str, float]
    modality_weights: dict[str, float] = Field(
        ...,
        description=(
            "Per-modality attention gate weights (softmax over modality tokens, "
            "sums to 1). This is the fusion model's own explanation of which "
            "feature group drove the prediction."
        ),
    )
    expert_votes: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Corroborating face/speech expert votes when media is supplied. "
            "These experts are trained on unlinked datasets and are evidence "
            "alongside the prediction, never inputs to it."
        ),
    )
    disclaimer: str


class ReportAssessment(BaseModel):
    """The prediction half of the evidence bundle sent to /report."""

    mental_health_status: str
    class_probabilities: dict[str, float] = Field(default_factory=dict)
    severity_scores: dict[str, float] = Field(
        default_factory=dict,
        description="Keyed by reg_target name, e.g. Depression_Score.",
    )


class ReportEvidence(BaseModel):
    """The explanatory half: gate weights, expert votes, top features."""

    modality_weights: dict[str, float] = Field(default_factory=dict)
    facial_expert: dict[str, Any] | None = None
    speech_expert: dict[str, Any] | None = None
    top_markers: list[str] = Field(default_factory=list)


class ReportRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "assessment": {
                        "mental_health_status": "Mild_Stress",
                        "class_probabilities": {
                            "Healthy": 0.307,
                            "Mild_Stress": 0.466,
                            "Moderate_Stress": 0.226,
                            "Severe_Stress": 0.0003,
                        },
                        "severity_scores": {
                            "Depression_Score": 19.41,
                            "Anxiety_Score": 10.58,
                            "Stress_Score": 18.71,
                        },
                    },
                    "evidence": {
                        "modality_weights": {
                            "behavioral": 0.375,
                            "facial": 0.238,
                            "acoustic": 0.159,
                            "physiological": 0.228,
                        },
                        "top_markers": ["Sleep_Quality", "HRV_Index", "GSR_Level"],
                    },
                }
            ]
        }
    )

    assessment: ReportAssessment
    evidence: ReportEvidence = Field(default_factory=ReportEvidence)


class ReportResponse(BaseModel):
    narrative: str
    key_findings: list[str] = Field(default_factory=list)
    recommendation: str = ""
    disclaimer: str
    model: str | None = None


class ModelStatus(BaseModel):
    """Load state of a single artifact group, reported by /health."""

    loaded: bool
    detail: str | None = None
    features: list[str] | None = None
    class_order: list[str] | None = None
    labels: list[str] | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    device: str
    artifacts_dir: str
    models: dict[str, ModelStatus]
    disclaimer: str


class ErrorResponse(BaseModel):
    detail: str
