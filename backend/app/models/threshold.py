"""Threshold classifier: Mental_Health_Status from the D+A+S composite.

Clinically grounded — DASS-21 methodology: combine the subscale scores, then bin
against fixed cut-offs. It is deliberately *not* a learned model.

The weights and cut-offs are not guesses: they were recovered exactly from the
training table by linear-programming search (`ml/investigate_signal.py`). The
rule `Depression + 0.75*Anxiety + 0.75*Stress` with cuts 37.5 / 50 / 67.5
reproduces the published label on 3999/4000 rows, and the one mismatch sits
precisely on a cut. This IS the generator's labelling rule, so no learned
classifier can beat it — the 21-feature GBM only approximates it.

Why: a data audit showed the 18 tabular input features are synthetic noise
(11/18 uniform, max inter-feature correlation 0.044, all |rho| < 0.05 against
the target, RF 5-fold macro-F1 0.19 — below the 0.25 random baseline). The
regression targets, by contrast, do correlate with the label (rho 0.35-0.67).
So the classification is computed from the targets that carry real structure.

Read this before wiring it into a UI: because the scores are supplied rather
than predicted, this transforms a number the user gave you — it does not infer
anything from behaviour. Present it as a scoring instrument, never as a
prediction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class ThresholdClassifier:
    """Bin a Depression+Anxiety+Stress composite into a 4-level status."""

    def __init__(self, config_path: str | Path) -> None:
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.thresholds: list[float] = cfg["thresholds"]
        self.class_order: list[str] = cfg["class_order"]
        # Weighted composite. Older configs had no weights and used the plain
        # sum; default to that only so an old artifact still loads.
        w = cfg.get("weights") or {}
        self.weights: dict[str, float] = {
            "Depression_Score": float(w.get("Depression_Score", 1.0)),
            "Anxiety_Score": float(w.get("Anxiety_Score", 1.0)),
            "Stress_Score": float(w.get("Stress_Score", 1.0)),
        }
        self.score_ranges: dict[str, list[float]] = cfg.get("score_ranges", {})
        self.composite_max: float = cfg.get(
            "composite_max", sum(r[1] for r in self.score_ranges.values()) or 97
        )
        self.softness: float = cfg.get("softness", 0.05)
        self.note: str = cfg.get("note", "")

    def predict(self, depression: float, anxiety: float, stress: float) -> dict[str, Any]:
        w = self.weights
        composite = (
            float(depression) * w["Depression_Score"]
            + float(anxiety) * w["Anxiety_Score"]
            + float(stress) * w["Stress_Score"]
        )
        t1, t2, t3 = self.thresholds

        # Strict `<`, not `<=`. The recovered class ranges are
        # Healthy [.., 37.50] / Mild [37.50, 49.75] / Moderate [50.00, 67.25] /
        # Severe [67.50, ..] — a score landing exactly on a cut belongs to the
        # HIGHER band. Using `<=` here mislabels every on-cut row and costs
        # ~1.3% accuracy against the published labels.
        if composite < t1:
            idx = 0
        elif composite < t2:
            idx = 1
        elif composite < t3:
            idx = 2
        else:
            idx = 3

        # Soft probabilities from how far the composite sits OUTSIDE each band.
        # The selected band scores distance 0, so it always ranks highest.
        #
        # This deliberately differs from the naive formulation
        # `dist = max(0, t1 - composite)` for the open-ended bands: that is
        # inverted — it returns 0 whenever the composite is above t1, which is
        # true for every mid-range score, so Healthy and Severe_Stress both
        # pinned to the maximum and outranked the actual verdict. Measuring
        # distance outside the band fixes it and keeps the ranking consistent
        # with `mental_health_status`.
        #
        # These express proximity to a boundary. They are NOT model
        # likelihoods; the payload labels them as such.
        boundaries = [-np.inf, t1, t2, t3, np.inf]
        probs = np.zeros(len(self.class_order))
        for i in range(len(self.class_order)):
            lo, hi = boundaries[i], boundaries[i + 1]
            if composite <= lo:
                dist = lo - composite       # below this band
            elif composite > hi:
                dist = composite - hi       # above this band
            else:
                dist = 0.0                  # inside this band
            probs[i] = np.exp(-self.softness * dist)
        probs = probs / probs.sum()

        return {
            "mental_health_status": self.class_order[idx],
            "class_probabilities": {
                c: round(float(p), 4) for c, p in zip(self.class_order, probs)
            },
            "composite_score": round(composite, 2),
            "composite_max": self.composite_max,
            "thresholds": self.thresholds,
            "weights": self.weights,
            # Each score's signed contribution to the composite — the whole
            # explanation for a linear rule, no SHAP approximation needed.
            "contributions": {
                "Depression_Score": round(float(depression) * w["Depression_Score"], 3),
                "Anxiety_Score": round(float(anxiety) * w["Anxiety_Score"], 3),
                "Stress_Score": round(float(stress) * w["Stress_Score"], 3),
            },
            "component_scores": {
                "Depression_Score": round(float(depression), 2),
                "Anxiety_Score": round(float(anxiety), 2),
                "Stress_Score": round(float(stress), 2),
            },
            "method": "composite_threshold",
        }
