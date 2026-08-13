"""Pydantic v2 request/response schemas for the PsycAI API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# The 18 behavioural/physiological markers. The three severity scores are NOT
# in here — they are separate required fields on the request, because the user
# supplies them directly rather than them being observed. The classifier
# consumes all 21 together.
#
# Values are the real training-set means recovered from the tabular scaler, so
# the example is a genuine in-distribution row rather than invented numbers.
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
    """The 18 behavioural markers plus the three severity scores.

    The retrained classifier takes 21 features: the original 18 plus
    Depression/Anxiety/Stress. The scores arrive as their own required fields
    rather than inside `features`, because they are user-entered rather than
    observed, and keeping that boundary visible in the schema stops them from
    being mistaken for measurements.

    Keys inside `features` are matched by name, so their order does not matter —
    the vector is assembled in the order stored in `tabular_models.pkl`.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "features": EXAMPLE_FEATURES,
                    "depression_score": 19.1,
                    "anxiety_score": 16.8,
                    "stress_score": 23.2,
                }
            ]
        }
    )

    features: dict[str, float] = Field(
        ...,
        description=(
            "The 18 behavioural/physiological markers by name. The full 21-name "
            "list the model expects is reported by GET /health under "
            "`tabular.features`."
        ),
    )
    depression_score: float = Field(..., ge=0, le=34, description="0-34")
    anxiety_score: float = Field(..., ge=0, le=24, description="0-24")
    stress_score: float = Field(..., ge=0, le=39, description="0-39")

    def full_features(self) -> dict[str, float]:
        """The 18 markers merged with the three scores, keyed by model name."""
        return {
            **self.features,
            "Depression_Score": self.depression_score,
            "Anxiety_Score": self.anxiety_score,
            "Stress_Score": self.stress_score,
        }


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
