# PsycAI — Project Guide for Claude Code

## What this is
PsycAI is an **explainable multimodal mental-health screening** tool — a
**decision-support** aid, **not** a medical diagnosis. It integrates facial
expression, speech emotion, and behavioral/acoustic/physiological signals to:
1. classify mental-health status into 4 levels,
2. estimate Depression / Anxiety / Stress severity scores,
3. explain every prediction, per modality.

Built by a 2-person team for a healthcare hackathon. Always frame output as
screening support, never diagnosis, and keep a visible ethics/privacy note in
any UI.

## The three objectives
1. **Classification** — `Mental_Health_Status` ∈ {Healthy, Mild_Stress,
   Moderate_Stress, Severe_Stress}. Headline metric: **Macro-F1** (classes are
   imbalanced).
2. **Regression** — Depression (0–34), Anxiety (0–24), Stress (0–39).
3. **Explainability** — per-modality contribution via SHAP (tabular),
   Grad-CAM (face), fusion gate weights (modality bar), and a Groq narrative.

## Critical data reality — read before touching models
The three datasets are **UNLINKED**: there is no shared participant ID, so a
face, a voice clip, and a numeric row are **not** the same person.
- The **4000-row numerical table is the scored core** — it holds the real
  targets, and its 18 features are already grouped by modality.
- The **face and speech models are auxiliary experts** trained on emotion
  labels, then mapped to a stress level via the organizers' tables.
- **Fusion happens at inference**, never by training on fabricated pairs.
Never claim per-sample multimodal training. The advanced fusion model does
cross-attention **between the 18 features' modality groups** — that IS
legitimately trainable on the numerical table.

Modality feature groups (18 total):
- **behavioral**: Sleep_Quality, Social_Engagement, Daily_App_Usage_Min,
  Typing_Speed_WPM, Session_Frequency, Idle_Time_Min
- **facial**: Facial_Emotion_Variance, Eye_Blink_Rate, Smile_Intensity, Head_Motion_Index
- **acoustic**: MFCC_Mean, MFCC_Variance, Pitch_Mean, Speech_Rate
- **physiological**: Heart_Rate_BPM, HRV_Index, Skin_Temperature, GSR_Level

## Trained artifacts (source of truth: `ml/artifacts/`, copied to `backend/artifacts/`)
| File | Contents | Architecture defined in |
| --- | --- | --- |
| `tabular_models.pkl` | joblib dict: `classifier`, `regressors` (dict of 3), `scaler`, `features` (18), `class_order`, `backend` | `train_tabular.py` |
| `tabular_metrics.json` | full classification + regression metrics | — |
| `face_effb0_best.pth` | torchvision `efficientnet_b0`, `classifier[1]` = Linear(→7) | `train_face_effnet.py` |
| `face_meta.json` | `classes`, `index_to_emotion`, `emotion_to_stress`, `img_size`, `normalize`{mean,std} | — |
| `speech_cnn_best.pth` | `SpeechCNN` state_dict (4 conv blocks 1→32→64→128→128, head 128→64→8) | `train_speech_cnn.py` |
| `speech_meta.json` | `emotions`, `index_to_emotion`, `emotion_to_stress`, `sr`, `duration`, `n_mels`, `n_fft`, `hop`, `max_frames` | — |
| `fusion_mtl.pth` | `GroupedFusion` state_dict (grouped cross-attention + gate + cls/reg heads) | `train_multitask_fusion.py` |
| `fusion_scalers.pkl` | joblib dict: `feature_scaler`, `target_scaler` | `train_multitask_fusion.py` |
| `fusion_meta.json` | `features`, `groups`, `class_order`, `reg_targets`, `d_model`, `heads` | — |

The four `train_*.py` scripts live in `ml/` — read them to reconstruct the
exact model classes. Loading a `state_dict` into a mismatched architecture will
fail, so match layer shapes precisely.

## Conventions — do not violate
- `artifacts/` is the source of truth. The **backend loads from
  `backend/artifacts/` (a copy) and NEVER imports from `ml/`.**
- **Load all mappings and preprocessing params FROM the `*_meta.json` files** —
  `emotion_to_stress`, image normalize mean/std, `sr`/`n_mels`/`n_fft`/`hop`/
  `max_frames`, feature list, `class_order`. Never hard-code them; this is what
  keeps the API from drifting from the trained models.
- Reconstruct face / speech / fusion architectures exactly as in the training
  scripts.
- Device-agnostic (cuda → mps → cpu); backend defaults to CPU and `map_location`.
- Models load **once on startup**, not per request.
- Decision-support framing everywhere; no diagnostic language.

## Tech stack
- **ml**: PyTorch, torchvision, librosa, scikit-learn, LightGBM, shap, joblib
- **backend**: FastAPI, pydantic v2, uvicorn, python-dotenv, groq, pillow, numpy
- **frontend** (later): React + Vite + Tailwind + Motion (motion.dev)

## Repo structure
```
psyc-ai/
├── ml/            training scripts, notebooks, src/, artifacts/, reports/
├── backend/       FastAPI app (app/, artifacts/, requirements.txt, .env)
├── frontend/      React (added later)
├── docs/          problem statement, dataset desc, metrics, plan, model card
├── CLAUDE.md      this file
├── .gitignore
└── README.md
```

## Backend API contract
- `GET  /health` — liveness + which models loaded
- `POST /predict/tabular` — 18 features → class probs (over class_order) + D/A/S (GBM baseline)
- `POST /predict/face` — image → emotion + facial stress + confidence
- `POST /predict/speech` — wav → emotion + speech stress + confidence
- `POST /predict/fusion` — 18 features (+ optional image/wav) → final class,
  D/A/S, and **modality_weights** (from the fusion gate); include face/speech
  expert votes as corroborating evidence when provided
- `POST /explain/shap` — features → per-feature SHAP contributions (GBM)
- `POST /explain/gradcam` — image → base64 heatmap overlay
- `POST /report` — structured evidence → Groq clinician-style narrative
- `GET  /metrics` — serve the metrics JSONs for a model-card page

### Groq proxy (the guide) — `app/routers/guide.py`
User-facing language, all behind the same server-side persona. The browser
never holds the key, names a model, or supplies a system prompt.
- `POST /api/chat` — mascot guide conversation (user/assistant turns + UI context)
- `POST /api/tooltip` — one of the 18 feature names → plain-language explanation
- `POST /api/report-summary` — assessment + evidence + top parameters →
  empathetic, user-facing summary (distinct from `/report`, which writes for a
  clinician)

Each is mounted at both `/x` and `/api/x`: the Vite dev proxy strips `/api`, so
the browser's `/api/chat` lands on `/chat`, while the alias keeps the literal
paths reachable when the backend is called directly. Guards: pydantic length
caps, `system` rejected as a transcript role, and a per-IP sliding-window rate
limit. Missing key or upstream failure → 503; limit exhausted → 429. Callers
fall back to static copy rather than surfacing an error.

## Build order (backend, incremental — test each before the next)
scaffold + load artifacts on startup → `/health` + `/predict/tabular` →
`/predict/fusion` → `/predict/face` + `/explain/gradcam` → `/predict/speech` →
`/explain/shap` → `/report` → `/metrics`.

## Do NOT
- join datasets by index or claim paired multimodal training
- hard-code emotion→stress maps or preprocessing params
- import `ml/` code into the backend
- present outputs as diagnosis
- use browser localStorage/sessionStorage in the (later) frontend artifacts