# PsycAI — Engineering Context

Orientation for anyone (human or agent) picking this repo up cold. Read
[CLAUDE.md](CLAUDE.md) first for the product framing and the hard rules; this
file covers how the system actually fits together, what is real, what is a
demo-grade bridge, and the traps that will cost you an afternoon.

---

## 1. What this is in one paragraph

An explainable multimodal mental-health **screening support** tool. A user walks
a 4-step wizard (self-report → device signals + typing test → face → voice); the
backend extracts 8 features from the media, combines them with 10 collected
values into an 18-feature vector, runs a grouped cross-attention fusion network
plus a gradient-boosting baseline, and returns a class, three severity scores,
per-modality gate weights, SHAP attributions, and a Groq-written narrative —
with the provenance of every single number attached.

**It is not a diagnostic tool and must never be presented as one.**

---

## 2. Run it

```bash
./start.sh            # both services, Ctrl+C stops everything
./start.sh backend    # or one at a time
./start.sh frontend
```

First run creates `.venv`, installs both dependency sets, `brew install libomp`,
and downloads the MediaPipe bundle. Then:

- app → <http://localhost:5173> — **not** `127.0.0.1:5173`, see §7
- api → <http://127.0.0.1:8000/docs>

---

## 3. Layout

```
PsycAI/
├── ml/              4 training scripts + artifacts/ (source of truth)
├── backend/         FastAPI. Loads from backend/artifacts/, never imports ml/
│   ├── app/
│   │   ├── __init__.py        OpenMP guard — READ §7 BEFORE TOUCHING
│   │   ├── main.py            lifespan loads all models once
│   │   ├── config.py          paths, device, CORS, .env, SEVERITY_MAX
│   │   ├── schemas.py         pydantic v2
│   │   ├── models/            architectures rebuilt to match the state_dicts
│   │   ├── routers/           health, predict, extract, assess, explain, report, metrics
│   │   ├── services/
│   │   │   ├── registry.py    loads every artifact at startup
│   │   │   ├── extraction.py  MediaPipe + librosa feature extraction
│   │   │   ├── inference.py   tabular / fusion / face / speech / SHAP
│   │   │   ├── preprocessing.py
│   │   │   └── groq_client.py
│   │   └── utils/mappings.py  the ONLY place *_meta.json is read
│   ├── artifacts/   9 trained files (versioned — small, and load-bearing)
│   └── vendor/      face_landmarker.task (Google's, downloaded)
├── frontend/        React 19 + Vite 7 + Tailwind v4 + Motion
└── start.sh
```

---

## 4. The data reality — read before trusting any number

Three facts that shape every design decision here:

1. **The three datasets are unlinked.** A face, a voice clip and a numeric row
   are not the same person. Fusion happens at inference; the face and speech
   models are auxiliary experts whose votes are *corroborating evidence*, never
   inputs to the fusion network. Do not "join" them.
2. **The 18-feature table is synthetic.** Its `MFCC_Mean` column has mean −0.16
   / sd 28.9 — nothing like real librosa MFCCs. See §5.
3. **The trained models are close to chance.** From `tabular_metrics.json`:
   macro-F1 **0.254**, accuracy 0.364, **ROC-AUC 0.498** on a 4-class problem.
   `Severe_Stress` has precision/recall/F1 all exactly **0.0** — the GBM never
   predicts it, so that emoji is effectively unreachable. The fusion net's best
   macro-F1 is **0.207**, worse than the baseline.

   The engineering is sound; the signal underneath it is not. Any claim about
   clinical usefulness is unsupported by these numbers.

---

## 5. The calibration bridge (the biggest caveat in the codebase)

`extraction.py` recovers **real** measurements — EAR blink rate, head pose,
MFCCs, F0, onset rate. But feeding them raw to a model trained on a synthetic
table would be pure out-of-distribution garbage.

So `_to_training_scale(name, z)` maps each measurement onto the training
column's distribution (`mean + z*sd`, clipped to ±3σ) using the fitted
`feature_scaler`. Everything mapped this way is flagged `calibrated: true`.

**The mapping constants are estimates, not fitted.** There is no labelled
recording set to fit them against. This is a demo-grade bridge that keeps values
in range; it is not a validated measurement pipeline. If you get real labelled
recordings, fit this properly and delete this section.

---

## 6. Feature provenance — the honesty contract

Every feature carries how it was obtained. This is not decoration; the UI
renders it and the `/assess` response discounts confidence on it.

| `source` | Meaning | UI label |
| --- | --- | --- |
| `measured` | From media or the in-app typing test | measured (green) |
| `static_proxy` | A rate that cannot exist in a still frame | **estimated** (amber) |
| `self_reported` | Entered in the wizard | self-reported |
| `imputed` | Not supplied; filled with the training mean | imputed (grey) |

Concretely: a single photo cannot yield a blink *rate*, only eye openness — the
backend returns `static_proxy` and the UI says "estimated". A 4-second webcam
burst yields a real blinks-per-minute and says "measured".

`/assess` returns `coverage` and `confidence_adjusted`: skipping both media
steps discounts confidence by 20% and lists all 8 imputed features.

**Never weaken this.** It is the main thing keeping the product honest.

---

## 7. Traps that will cost you hours

### 7.1 The OpenMP conflict (macOS) — do not reorder imports

torch ships its own `libomp.dylib`; the LightGBM wheel links Homebrew's. Two
OpenMP runtimes in one process gives you **either**:

- a **segfault** (exit 139) on the first LightGBM call, if torch imported first, **or**
- a **deadlock** during `torch.load`, if LightGBM imported first.

Both were reproduced here. The fix lives in `backend/app/__init__.py`: set
`OMP_NUM_THREADS=1` *before* any OpenMP runtime initialises, then import
`lightgbm` before torch. `KMP_DUPLICATE_LIB_OK=TRUE` does **not** fix it.

To restore multithreading, point the process at torch's copy at exec time:

```bash
DYLD_LIBRARY_PATH="$(python -c 'import torch,os;print(os.path.dirname(torch.__file__)+"/lib")')" \
  OMP_NUM_THREADS=4 uvicorn app.main:app
```

`DYLD_LIBRARY_PATH` is read by dyld at exec and cannot be set from Python.

### 7.2 MediaPipe 1.0 removed `mp.solutions`

Every tutorial you will find uses `mp.solutions.face_mesh`. It does not exist in
1.0. Use the Tasks API (`mediapipe.tasks.python.vision.FaceLandmarker`) with
`vendor/face_landmarker.task`. It gives 478 landmarks, 52 blendshapes and a 4×4
facial transformation matrix — that matrix **is** the metric head pose, so it
replaces `cv2.solvePnP` with no camera-intrinsics guess.

### 7.3 Vite binds to `localhost`, not `127.0.0.1`

Vite 7 binds `::1`. `curl 127.0.0.1:5173` gets connection refused. Use
`localhost`.

### 7.4 MediaRecorder output is not readable by librosa

Browsers record webm/opus; libsndfile cannot decode it. `frontend/src/lib/wav.js`
decodes via `AudioContext` and re-encodes 16-bit mono PCM WAV at 16 kHz before
upload. Do not remove this.

### 7.5 sklearn version skew

The `.pkl` bundles were written with scikit-learn 1.6.1 and load under 1.9.0,
which logs `InconsistentVersionWarning` at startup. Predictions were verified
correct, but pinning 1.6.1 removes the risk.

### 7.6 `start.sh` and bash 3.2

macOS ships bash 3.2 — no negative array indices (`${arr[-1]}`). The script also
needs `set -m` so `npm run dev` can be killed as a process group; without it
`vite` survives and holds port 5173.

---

## 8. API surface

| Endpoint | Method | Notes |
| --- | --- | --- |
| `/health` | GET | which models loaded; the authoritative feature list |
| `/assess` | POST | **the orchestrator the wizard calls** |
| `/extract/vision` | POST | multipart `files` (1..n) + optional `duration_s` |
| `/extract/audio` | POST | multipart `file` (wav) |
| `/predict/tabular` \| `/predict/fusion` | POST | `{features: {...18}}` |
| `/predict/face` \| `/predict/speech` | POST | multipart `file` |
| `/explain/shap` | POST | per-feature contributions |
| `/explain/gradcam` | POST | base64 overlay, hooks `features[-1]` |
| `/report` | POST | Groq narrative; **503** without `GROQ_API_KEY` |
| `/metrics` | GET | the metrics + meta JSONs |

`/assess` is the important one. It assembles the 18-vector in
`fusion_meta.json` order, imputes what is missing, runs fusion + GBM + SHAP,
attaches expert votes, discounts confidence by coverage, and calls Groq. The
frontend results page renders **only** from this payload.

Response shape:

```jsonc
{
  "primary_assessment": { "mental_health_status", "class_probabilities",
                          "severity_scores", "confidence", "confidence_adjusted" },
  "evidence_streams":   { "modality_weights", "modalities_present", "coverage",
                          "facial_expert", "speech_expert" },
  "explainability":     { "shap": [...], "top_shap": [...], "shap_error" },
  "feature_provenance": { "<Feature>": { value, source, detail, modality } },
  "features":           { "<Feature>": number },   // the final 18-vector
  "imputed_features":   ["..."],
  "baseline_tabular":   { ... },
  "report":             { narrative, key_findings, recommendation, disclaimer } | null,
  "report_error":       "..." | null,
  "disclaimer":         "..."
}
```

---

## 9. Frontend map

`App.jsx` holds a 3-view state machine: `hero → assess (Wizard) → results`. No
router yet. **No `localStorage`/`sessionStorage` anywhere** — a CLAUDE.md rule.

| File | Role |
| --- | --- |
| `pages/Wizard.jsx` | 4 steps; calls `/extract/*` per media step, `/assess` at the end |
| `components/steps/Step1SelfReport.jsx` | two 1–5 sliders |
| `components/steps/Step2Digital.jsx` | 7 wearable fields + mock Sync + typing test |
| `components/steps/Step3Vision.jsx` | upload **or** webcam (single frame / 4 s burst) |
| `components/steps/Step4Audio.jsx` | upload **or** mic |
| `hooks/useTypingTest.js` | measures WPM from keystrokes — never user-entered |
| `hooks/useMediaCapture.js` | `useWebcam` / `useMicrophone`, readable permission errors |
| `components/EvidenceTrigger.jsx` | reusable popover; any metric → its real parameters + SHAP |
| `components/Mascot.jsx` | the guide — docked female avatar, per-step line, "How it works" tour, chat via `/api/chat` |
| `components/InfoButton.jsx` | the parameter "i" button; explanation via `/api/tooltip`, static fallback |
| `components/ParameterDashboard.jsx` | all 18 parameters by modality — value, provenance, SHAP influence |
| `components/NarrativeSummary.jsx` | the user-facing read of the result, via `/api/report-summary` |
| `components/HeroSlideshow.jsx` | **the only place mock data is allowed** — labelled "Demo data"; follows the guide during the tour |

Design tokens (`src/index.css`, `@theme`) are lifted from `PsycAI Hero.html`:
Newsreader display, IBM Plex Sans body, IBM Plex Mono for every number, navy
`#33366E`, amber `#D98A3D`, canvas `#F7F8FB`. Status colours deliberately use
the hero's muted clinical ramp, not Tailwind's neon defaults.

`Typing_Speed_WPM` is clamped to **[5, 200]** before submission — the training
column is mean ~53 / sd ~20, so an unclamped outlier lands tens of sigma out and
dominates the prediction.

---

## 10. Verified working

End-to-end in headless Chrome (hero → 4 steps with live webcam + mic → results →
popovers), zero console errors:

- 12-frame / 4.0 s burst → all four facial features `measured`, face expert
  `Neutral → Healthy (87%)`
- mic → `MFCC_Mean`, `MFCC_Variance`, `Pitch_Mean`, `Speech_Rate` all `measured`
- `/assess` → verdict, gauges, gate weights, SHAP, provenance for all 18
- pitch path independently validated: `pyin` recovered **150.3 Hz** from a
  150 Hz synthetic tone
- a clip with no voiced frames correctly returned 3/4 features + a note, and the
  missing one was imputed

---

## 11. Known gaps

- **Grad-CAM is not wired into the UI.** `/explain/gradcam` works; nothing calls it.
- **No router** — results cannot be deep-linked or shared.
- **`/report` needs `GROQ_API_KEY`** in `backend/.env`; otherwise 503 (handled).
- **No tests.** Verification so far is manual + the Playwright script; there is
  no committed suite.
- **Calibration constants are unfitted** (§5).
- **`Severe_Stress` is unreachable** in practice (§4).
