# PsycAI Backend

FastAPI service over the four trained PsycAI artifacts. Models load **once at
startup** from `backend/artifacts/` on CPU with `map_location`; the backend
never imports from `ml/`.

> Screening support only — not a medical diagnosis. Every prediction response
> carries a `disclaimer` field; keep it visible in any UI.

## Status

Every endpoint is live.

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | GET | liveness + which models loaded |
| `/assess` | POST | **orchestrator** — assembles the 18-vector, runs fusion + GBM + SHAP, folds in expert votes, returns the whole payload |
| `/extract/vision` | POST | image or frame burst → 4 facial features + face expert |
| `/extract/audio` | POST | wav → 4 acoustic features + speech expert |
| `/predict/tabular` | POST | 18 features → class probs + D/A/S (GBM) |
| `/predict/fusion` | POST | 18 features → class probs, D/A/S, modality weights |
| `/predict/face` | POST | image → emotion + facial stress + confidence |
| `/predict/speech` | POST | wav → emotion + speech stress + confidence |
| `/explain/shap` | POST | features → per-feature SHAP contributions |
| `/explain/gradcam` | POST | image → base64 Grad-CAM overlay |
| `/report` | POST | evidence → Groq narrative (503 without `GROQ_API_KEY`) |
| `/metrics` | GET | the metrics + meta JSONs for a model-card page |

## The MediaPipe model bundle

`/extract/vision` needs a Face Landmarker bundle that is **not** in the repo's
artifacts (it is Google's, not ours):

```bash
mkdir -p backend/vendor
curl -sSL -o backend/vendor/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

**MediaPipe 1.0 removed the legacy `mp.solutions` API**, so this uses the Tasks
API (`vision.FaceLandmarker`). That is an upgrade rather than a workaround: the
bundle returns 478 landmarks, 52 blendshapes (`eyeBlinkLeft`, `mouthSmileLeft`,
…) and a 4×4 facial transformation matrix. The matrix is the metric head pose,
so it replaces the `cv2.solvePnP` step in the spec — same quantity, no camera
intrinsics to guess.

## Feature provenance — read this before trusting a number

`/extract/*` and `/assess` tag every feature with how it was obtained:

| `source` | Meaning |
| --- | --- |
| `measured` | Computed from the media or the in-app typing test |
| `static_proxy` | Derived from a still frame where a rate cannot exist — a single image gives eye *openness*, never blinks per minute |
| `self_reported` | Entered by the user in the wizard |
| `imputed` | Not supplied; filled with the training-set mean |

`/assess` also returns `coverage` and `confidence_adjusted`: skipping both media
steps discounts confidence by 20% and lists all eight imputed features.

### The calibration caveat

The 18-feature training table is **synthetic**. Its `MFCC_Mean` column has mean
−0.16 / sd 28.9, which is not the scale real librosa MFCCs come out on; the same
holds for the other acoustic and facial columns. `extraction.py` therefore maps
each real measurement onto the training column's distribution
(`_to_training_scale`) instead of feeding raw values to a model that has never
seen them, and flags every such value `calibrated: true`. Without a labelled
recording set there is no way to fit an honest mapping — **this is a demo-grade
bridge, not a validated one**, and it should not be presented as a measurement
pipeline with clinical meaning.

## Setup

```bash
cd /Users/jagpreet/Documents/Vibe_Coding/PsycAI

python3 -m venv --system-site-packages .venv     # reuses the system torch install
.venv/bin/python -m pip install -r backend/requirements.txt

brew install libomp                              # macOS only — LightGBM needs it

cp backend/.env.example backend/.env             # then fill in GROQ_API_KEY
```

### macOS: the OpenMP conflict

torch ships its own `libomp.dylib` and the LightGBM wheel links Homebrew's, so
two OpenMP runtimes can end up in one process — which **segfaults** (exit 139)
or **deadlocks at startup** depending on import order. `app/__init__.py` handles
this by setting `OMP_NUM_THREADS=1` and importing `lightgbm` before `torch`;
you do not need to do anything. The models are small enough that single-threaded
CPU inference is not a bottleneck.

To restore multithreading, force a single OpenMP image at process start:

```bash
DYLD_LIBRARY_PATH="$(.venv/bin/python -c 'import torch,os;print(os.path.dirname(torch.__file__)+"/lib")')" \
  OMP_NUM_THREADS=4 .venv/bin/python -m uvicorn app.main:app
```

`DYLD_LIBRARY_PATH` is read by dyld at exec, so it cannot be set from Python.
Raising `OMP_NUM_THREADS` *without* it will re-introduce the deadlock.

## Run

```bash
cd /Users/jagpreet/Documents/Vibe_Coding/PsycAI/backend
../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive docs: <http://127.0.0.1:8000/docs>

## Test

### Health

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

`status` is `ok` when all four groups loaded, `degraded` if some failed (the
per-model `detail` carries the load error), `unavailable` if none did.

### `/predict/tabular`

The 18 features below are the **training-set feature means**, recovered from
`feature_scaler.mean_` in `fusion_scalers.pkl` (the source CSV is not in the
repo) — a genuine, in-distribution row.

```bash
curl -s -X POST http://127.0.0.1:8000/predict/tabular \
  -H 'Content-Type: application/json' \
  -d '{
    "features": {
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
      "GSR_Level": 2.5238
    }
  }' | python3 -m json.tool
```

Expected:

```json
{
  "class_probs": {
    "Healthy": 0.278245,
    "Mild_Stress": 0.363529,
    "Moderate_Stress": 0.352797,
    "Severe_Stress": 0.00543
  },
  "predicted_class": "Mild_Stress",
  "confidence": 0.363529,
  "scores": {
    "Depression_Score": 18.907,
    "Anxiety_Score": 13.342,
    "Stress_Score": 21.762
  },
  "model_backend": "lightgbm"
}
```

### `/predict/fusion`

Same body, different route — adds `modality_weights` from the fusion gate:

```bash
curl -s -X POST http://127.0.0.1:8000/predict/fusion \
  -H 'Content-Type: application/json' \
  -d @- <<'JSON' | python3 -m json.tool
{"features":{"Sleep_Quality":2.9931,"Social_Engagement":2.9562,"Daily_App_Usage_Min":251.2153,
"Typing_Speed_WPM":53.3431,"Session_Frequency":10.0534,"Idle_Time_Min":92.1334,
"Facial_Emotion_Variance":0.5496,"Eye_Blink_Rate":21.9506,"Smile_Intensity":0.4977,
"Head_Motion_Index":0.5006,"MFCC_Mean":-0.1645,"MFCC_Variance":15.3838,"Pitch_Mean":190.7478,
"Speech_Rate":4.0034,"Heart_Rate_BPM":86.8456,"HRV_Index":55.4389,"Skin_Temperature":34.5003,
"GSR_Level":2.5238}}
JSON
```

`modality_weights` is a softmax over the four modality tokens and sums to 1:

```json
"modality_weights": {
  "behavioral": 0.375382,
  "facial": 0.237686,
  "acoustic": 0.158934,
  "physiological": 0.227998
}
```

### Error handling

An incomplete feature set returns **422** naming exactly what is missing:

```bash
curl -s -X POST http://127.0.0.1:8000/predict/tabular \
  -H 'Content-Type: application/json' \
  -d '{"features":{"Sleep_Quality":3.0}}' | python3 -m json.tool
```

If an artifact fails to load, its route returns **503** with the load error
rather than the whole service failing to start.

## Layout

```
backend/
├── app/
│   ├── __init__.py          OpenMP/import-order guard (macOS) — keep first
│   ├── main.py              app factory, CORS, lifespan (loads models once)
│   ├── config.py            paths, device, CORS origins, .env
│   ├── schemas.py           pydantic v2 request/response models
│   ├── models/              architectures rebuilt to match the state_dicts
│   │   ├── fusion.py        GroupedFusion
│   │   ├── speech.py        SpeechCNN
│   │   └── face.py          EfficientNet-B0 + Grad-CAM target layer
│   ├── routers/             health, predict, explain, report, metrics
│   ├── services/
│   │   ├── registry.py      loads every artifact once at startup
│   │   ├── preprocessing.py shared feature/image/audio preprocessing
│   │   └── inference.py     tabular + fusion inference
│   └── utils/
│       └── mappings.py      reads the *_meta.json sidecars
├── artifacts/               9 files — copy of ml/artifacts/
├── requirements.txt
└── .env.example
```

## Conventions

- **No hard-coded model parameters.** Feature lists, `class_order`,
  `emotion_to_stress`, image normalize mean/std, and every audio parameter are
  read from the `*_meta.json` sidecars via `app/utils/mappings.py`. Retraining
  and shipping new meta files is enough to keep the API in step.
- **Architectures are reconstructed to match**, and every `load_state_dict` uses
  `strict=True` so any drift from the training scripts fails loudly at startup.
- The face model's `classes` are title-cased (`"Angry"`) while its
  `emotion_to_stress` keys are lower-case (`"angry"`); `mappings.stress_lookup`
  casefolds keys to bridge that.

## Known warnings

The `.pkl` bundles were written with scikit-learn 1.6.1 and load here under
1.9.0, which logs `InconsistentVersionWarning` at startup. Predictions were
verified correct, but pinning `scikit-learn==1.6.1` removes the warning and the
risk if a wheel is available for your Python version.
