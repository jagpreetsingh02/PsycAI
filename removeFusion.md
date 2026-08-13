# Claude Code Prompt — Remove Fusion Model, Rewire to Threshold + Confidence Architecture

Read `CLAUDE.md` first for full context. We've completed a data audit that
changes the architecture. Execute everything below in order.

---

## CONTEXT (why this is happening)

A statistical diagnostic proved the 18 tabular input features are **synthetic
noise** — 11/18 uniformly distributed, max inter-feature correlation 0.044,
all Spearman |ρ| < 0.05 vs the target, Random Forest 5-fold macro-F1 = 0.19
(below random guessing at 0.25). No model architecture can predict
Mental_Health_Status from these features.

**However**, the regression targets (Depression_Score, Anxiety_Score,
Stress_Score) DO correlate with Mental_Health_Status (ρ = 0.35–0.67). So the
labels are valid — only the input features are noise.

The trained fusion model (`GroupedFusion`, `fusion_mtl.pth`) scores 20%
macro-F1, worse than random. It must be fully removed — not demoted, removed.

The new valid architecture is:
1. **Face expert** (EfficientNet-B0, 66% F1) → emotion → stress vote + Grad-CAM
2. **Speech expert** (SpeechCNN, 63% F1) → emotion → stress vote
3. **Threshold classifier** on D+A+S composite → Mental_Health_Status (DASS-style)
4. **Confidence fusion at inference** → modality contribution weights from expert
   confidences (no trained gate network needed)

---

## STEP 1: DELETE FUSION ARTIFACTS

Remove these files entirely:
- `ml/train_multitask_fusion.py`
- `ml/artifacts/fusion_mtl.pth`
- `ml/artifacts/fusion_scalers.pkl`
- `ml/artifacts/fusion_meta.json`
- `backend/artifacts/fusion_mtl.pth`
- `backend/artifacts/fusion_scalers.pkl`
- `backend/artifacts/fusion_meta.json`
- `backend/app/models/fusion.py` (if it exists)

If any of these don't exist yet, skip them silently.

---

## STEP 2: ADD THRESHOLD CLASSIFIER

Create `backend/artifacts/threshold_classifier.json` with this content
(the thresholds will be refined when `train_tabular_revised.py` runs — use
these reasonable defaults for now):

```json
{
  "method": "composite_threshold",
  "thresholds": [30, 50, 70],
  "composite_formula": "Depression_Score + Anxiety_Score + Stress_Score",
  "class_order": ["Healthy", "Mild_Stress", "Moderate_Stress", "Severe_Stress"],
  "note": "Threshold classifier on D+A+S composite; clinically grounded (DASS-style scoring). Thresholds learned from training data."
}
```

Create `backend/app/models/threshold.py`:

```python
"""
Threshold classifier: Mental_Health_Status from D+A+S composite score.
Clinically grounded — matches DASS-21 methodology.
The 18 input features are synthetic noise (proven by data audit);
this classifier uses the regression targets that DO have real structure.
"""
import json, os, numpy as np

class ThresholdClassifier:
    def __init__(self, config_path: str):
        with open(config_path) as f:
            cfg = json.load(f)
        self.thresholds = cfg["thresholds"]  # [t1, t2, t3]
        self.class_order = cfg["class_order"]  # 4 classes

    def predict(self, depression: float, anxiety: float, stress: float) -> dict:
        composite = depression + anxiety + stress
        t1, t2, t3 = self.thresholds

        if composite <= t1:
            idx = 0
        elif composite <= t2:
            idx = 1
        elif composite <= t3:
            idx = 2
        else:
            idx = 3

        status = self.class_order[idx]

        # Compute soft probabilities (distance-based)
        boundaries = [-np.inf, t1, t2, t3, np.inf]
        probs = np.zeros(4)
        for i in range(4):
            lo, hi = boundaries[i], boundaries[i + 1]
            if lo == -np.inf:
                dist = max(0, t1 - composite)
            elif hi == np.inf:
                dist = max(0, composite - t3)
            else:
                center = (lo + hi) / 2
                dist = abs(composite - center)
            probs[i] = np.exp(-0.05 * dist)  # soft assignment
        probs = probs / probs.sum()

        return {
            "mental_health_status": status,
            "class_probabilities": {c: round(float(p), 4) for c, p in zip(self.class_order, probs)},
            "composite_score": round(float(composite), 2),
            "component_scores": {
                "depression": round(float(depression), 2),
                "anxiety": round(float(anxiety), 2),
                "stress": round(float(stress), 2)
            }
        }
```

---

## STEP 3: ADD CONFIDENCE FUSION (replaces the trained gate network)

Create `backend/app/models/confidence_fusion.py`:

```python
"""
Late fusion via expert confidence weighting.
No trained network — weights come from each expert's softmax confidence.
This IS multimodal fusion, just done honestly at inference rather than
via a network trained on noise.
"""

def fuse_experts(
    threshold_result: dict,
    face_result: dict | None = None,
    speech_result: dict | None = None,
) -> dict:
    """
    Combine threshold classifier + face expert + speech expert.
    Returns final assessment + modality contribution weights.
    """
    # Start with threshold classifier as the anchor
    final = {
        "mental_health_status": threshold_result["mental_health_status"],
        "class_probabilities": threshold_result["class_probabilities"],
        "severity_scores": threshold_result["component_scores"],
        "composite_score": threshold_result["composite_score"],
    }

    # Collect modality contributions weighted by confidence
    contributions = {}
    evidence = {}

    # Threshold classifier always contributes
    contributions["behavioral_physiological"] = 1.0  # baseline weight

    if face_result:
        face_conf = face_result.get("emotion_confidence", 0.5)
        contributions["facial"] = face_conf
        evidence["facial_expert"] = {
            "emotion": face_result.get("emotion"),
            "confidence": round(face_conf, 3),
            "stress_level": face_result.get("facial_stress"),
        }

    if speech_result:
        speech_conf = speech_result.get("emotion_confidence", 0.5)
        contributions["speech"] = speech_conf
        evidence["speech_expert"] = {
            "emotion": speech_result.get("emotion"),
            "confidence": round(speech_conf, 3),
            "stress_level": speech_result.get("speech_stress"),
        }

    # Normalize contributions to percentages
    total = sum(contributions.values())
    modality_weights = {k: round(v / total, 3) for k, v in contributions.items()}

    # Check corroboration — do experts agree with threshold classifier?
    status = threshold_result["mental_health_status"]
    corroboration = []
    if face_result and face_result.get("facial_stress") == status:
        corroboration.append("facial")
    if speech_result and speech_result.get("speech_stress") == status:
        corroboration.append("speech")

    final["modality_weights"] = modality_weights
    final["evidence_streams"] = evidence
    final["corroboration"] = corroboration
    final["corroboration_note"] = (
        f"{len(corroboration)} of {len(evidence)} expert(s) corroborate the assessment"
        if evidence else "No auxiliary experts provided"
    )

    return final
```

---

## STEP 4: REWIRE THE /assess ENDPOINT

Replace the existing `/predict/fusion` endpoint (or the `/assess` orchestrator
if it exists) with this logic in `backend/app/routers/predict.py`:

```python
@router.post("/assess")
async def assess(req: AssessRequest):
    """
    Full multimodal assessment orchestrator.
    1. Takes D/A/S scores (from user input or extraction)
    2. Optionally takes face image + speech audio
    3. Runs threshold classifier + face/speech experts
    4. Fuses via confidence weighting
    5. Generates Groq narrative
    6. Returns the full payload
    """
    # 1. Threshold classifier (always runs)
    threshold_result = threshold_clf.predict(
        depression=req.depression_score,
        anxiety=req.anxiety_score,
        stress=req.stress_score
    )

    # 2. Face expert (optional)
    face_result = None
    if req.image:
        face_result = face_model.predict(req.image)  # existing face endpoint logic

    # 3. Speech expert (optional)
    speech_result = None
    if req.audio:
        speech_result = speech_model.predict(req.audio)  # existing speech endpoint logic

    # 4. Confidence fusion
    fused = fuse_experts(threshold_result, face_result, speech_result)

    # 5. Groq narrative (optional, if GROQ_API_KEY set)
    report = None
    if groq_client:
        report = groq_client.generate_clinical_report(fused, face_result, speech_result)

    # 6. Package full response
    return {
        "timestamp": datetime.utcnow().isoformat(),
        "primary_assessment": {
            "mental_health_status": fused["mental_health_status"],
            "class_probabilities": fused["class_probabilities"],
            "severity_scores": fused["severity_scores"],
            "composite_score": fused["composite_score"],
        },
        "evidence_streams": fused["evidence_streams"],
        "modality_weights": fused["modality_weights"],
        "corroboration": fused["corroboration"],
        "corroboration_note": fused["corroboration_note"],
        "explainability": {
            "gradcam_heatmap": face_result.get("gradcam_heatmap") if face_result else None,
        },
        "report": report,
        "disclaimer": "This assessment is screening-level support only and not a clinical diagnosis.",
    }
```

**Remove** the `/predict/fusion` endpoint entirely. Keep `/predict/tabular` only
if you still want the best-effort feature model for a SHAP demo — if so, rename
it to `/demo/feature-shap` and add a note in its response:
`"warning": "Features are synthetic noise; this endpoint exists for SHAP visualization demo only"`.
If you don't need it, delete it.

---

## STEP 5: UPDATE STARTUP MODEL LOADING

In `backend/app/main.py`, on startup:
- **Load** `threshold_classifier.json` → `ThresholdClassifier` instance
- **Load** face model (`face_effb0_best.pth` + `face_meta.json`) — unchanged
- **Load** speech model (`speech_cnn_best.pth` + `speech_meta.json`) — unchanged
- **Load** tabular GBM (`tabular_models.pkl`) ONLY if keeping the SHAP demo
- **DO NOT** load `fusion_mtl.pth`, `fusion_scalers.pkl`, or `fusion_meta.json`
  — they no longer exist
- **DO NOT** import or reference `GroupedFusion` anywhere

---

## STEP 6: UPDATE CLAUDE.md

In `CLAUDE.md`, make these changes:

1. Remove the entire `fusion_mtl.pth`, `fusion_scalers.pkl`, `fusion_meta.json`
   rows from the artifacts table.
2. Add a new row:
   `| threshold_classifier.json | D+A+S composite thresholds, class_order | train_tabular_revised.py |`
3. Replace the "9 trained artifacts" count with "6 artifacts" (3 for tabular +
   threshold, 2 for face, 2 for speech — minus the 3 fusion files).
4. In the API contract section, remove `/predict/fusion`. Add `/assess` with
   description: "18 features + optional image/wav → final class, D/A/S,
   modality_weights (confidence-based), evidence, Groq narrative".
5. Add a new section:

```markdown
## Data Audit Finding
The 18 tabular input features are synthetic noise (11/18 uniform, max
inter-feature correlation 0.044, all |ρ| < 0.05 vs target). The regression
targets (D/A/S) DO correlate with Mental_Health_Status (ρ = 0.35–0.67).
Classification is done via a DASS-style threshold on D+A+S composite.
The face and speech models are real results on real benchmarks.
```

6. In the "Do NOT" list, add:
   - `do not claim the 18 features predict mental health status`
   - `do not load or reference fusion_mtl.pth — it has been removed`

---

## STEP 7: UPDATE FRONTEND WIZARD

The wizard Step 2 (Digital/Wearable logs) previously fed the 18 features to
`/predict/fusion`. Now it feeds D/A/S scores + the 10 non-media features to
`/assess`. Update the form:

- The **Depression, Anxiety, Stress score fields** (previously regression
  targets, now primary inputs to the threshold classifier) should be prominent
  in Step 1 or Step 2 — sliders with visible ranges (D: 0–34, A: 0–24, S: 0–39).
- The 10 behavioral/physiological features are still collected but are treated as
  **contextual evidence** shown in the Evidence panel, not as model inputs.
  They still appear in the feature table and any SHAP demo, but they do not
  drive the classification.
- The remaining 8 features (4 facial + 4 acoustic) are still extracted from
  media in Steps 3–4.

Update the final "Run Assessment" button to call `/assess` with:
```json
{
  "depression_score": 19.1,
  "anxiety_score": 16.8,
  "stress_score": 23.2,
  "image": "base64-or-null",
  "audio": "base64-or-null",
  "context_features": {
    "Sleep_Quality": 3,
    "Heart_Rate_BPM": 88,
    "...": "..."
  }
}
```

---

## STEP 8: VERIFY

After all changes:
1. Confirm fusion files are gone from `backend/artifacts/` and `ml/artifacts/`
2. Confirm no import of `GroupedFusion` or `fusion` model loading anywhere
3. Start the backend — it should load face, speech, threshold only
4. Hit `/health` — should report 3 models loaded (face, speech, threshold)
5. Hit `/assess` with sample D/A/S scores — should return a full payload with
   `mental_health_status`, `class_probabilities`, `severity_scores`,
   `modality_weights`, and `disclaimer`
6. Hit `/assess` with D/A/S + a sample image — should also return face emotion,
   Grad-CAM, and corroboration info
7. Confirm `/predict/fusion` returns 404 (endpoint removed)

---

## SUMMARY OF WHAT CHANGED AND WHY

| Before | After | Why |
| --- | --- | --- |
| Trained fusion model (GroupedFusion) | Removed entirely | Scores 20% macro-F1 (below random); trained on noise |
| 9 artifacts | 6 artifacts + threshold_classifier.json | Cleaner, fewer failure points |
| `/predict/fusion` | `/assess` | Orchestrates real models only |
| Gate weights from trained network | Confidence weights from working experts | Honest, no noise dependency |
| 18 features → model → class | D+A+S → threshold → class | Features are noise; targets have signal |
| SHAP on fusion model | SHAP on GBM (demo only, if kept) | Optional; clearly labeled as demo |