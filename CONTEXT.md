# PsycAI — Engineering Context

Orientation for anyone (human or agent) picking this repo up cold. Read
[CLAUDE.md](CLAUDE.md) first for the product framing and the hard rules; this
file covers how the system actually fits together, what is real, what is a
demo-grade bridge, and the traps that will cost you an afternoon.

---

## 1. What this is in one paragraph

An explainable multimodal mental-health **screening support** tool. A user walks
a 4-step wizard (severity scores + self-report → device signals + typing test →
face → voice). The status comes from a DASS-style threshold on the
Depression+Anxiety+Stress composite; the face and speech CNNs vote from raw
media and are folded in by confidence weighting. Every number carries its
provenance.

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
├── ml/              3 training scripts, artifacts/, reports/DATA_AUDIT.md
├── backend/         FastAPI. Loads from backend/artifacts/, never imports ml/
│   ├── app/
│   │   ├── __init__.py        OpenMP guard — READ §7 BEFORE TOUCHING
│   │   ├── main.py            lifespan loads all models once
│   │   ├── config.py          paths, device, CORS, .env, SEVERITY_MAX
│   │   ├── schemas.py         pydantic v2
│   │   ├── models/            face, speech, threshold, confidence_fusion
│   │   ├── routers/           health, assess, extract, predict, explain, report, metrics, guide
│   │   ├── services/
│   │   │   ├── registry.py    loads every artifact at startup
│   │   │   ├── extraction.py  MediaPipe + librosa feature extraction
│   │   │   ├── inference.py   tabular / fusion / face / speech / SHAP
│   │   │   ├── preprocessing.py
│   │   │   └── groq_client.py
│   │   └── utils/mappings.py  the ONLY place *_meta.json is read
│   ├── artifacts/   6 files + threshold_classifier.json (versioned)
│   └── vendor/      face_landmarker.task (Google's, downloaded)
├── frontend/        React 19 + Vite 7 + Tailwind v4 + Motion
└── start.sh
```

---

## 4. The data audit — the reason this architecture exists

A statistical diagnostic on the 18 tabular features found:

- **11 of 18 uniformly distributed**, max inter-feature correlation **0.044**
- all Spearman **|ρ| < 0.05** against `Mental_Health_Status`
- Random Forest 5-fold macro-F1 **0.19** — below the 0.25 random baseline

They are synthetic noise. No architecture can predict the label from them.

**But the labels are fine.** The regression targets (D/A/S) correlate with
`Mental_Health_Status` at ρ = 0.35–0.67. So the classification is computed from
the targets that carry real structure, via a threshold.

Consequences, all already implemented:

1. **The fusion model is gone.** `GroupedFusion` scored 20% macro-F1 — worse
   than guessing. Removed, not demoted. `fusion_mtl.pth`, `fusion_scalers.pkl`,
   `fusion_meta.json`, `models/fusion.py` and `train_multitask_fusion.py` are
   all deleted. Do not reintroduce them.
2. **The 18 features are contextual evidence only.** They are collected,
   displayed and labelled — they never influence the status.
3. **The GBM was retrained on 21 features** (the 18 + D/A/S) and is back as the
   primary classifier on `/predict/tabular` and `/assess`. Its bundle carries
   **two feature spaces** — see §5.1. Its accuracy is real but circular: D/A/S
   are user-entered, so it largely re-derives the label from them. Measured on
   this build: sweeping D/A/S walks the prediction across all four classes
   (conf 1.000 at both extremes), while sweeping Heart_Rate_BPM 50→180 never
   changes the class. The threshold classifier runs alongside as an explicit
   cross-check, and `threshold_crosscheck.agrees` reports when they diverge.
4. **The face and speech experts are real.** 66% and 63% macro-F1 on real
   benchmarks, and they are what makes this genuinely multimodal.

### The framing trap

The threshold classifier bins numbers the **user supplied**. It does not infer
severity from behaviour — it scores a questionnaire, exactly as DASS-21 does.
That is legitimate and clinically grounded, but it means the UI must never
describe the result as a prediction *about* the user derived from their face,
voice or typing. Those streams corroborate; they do not decide. The copy in
`Step1SelfReport.jsx` and `ModalityBar.jsx` states this explicitly — keep it.

## 5.1 The tabular bundle has TWO feature spaces

This will bite you. `tabular_models.pkl` contains:

| key | n | used by |
| --- | --- | --- |
| `features` + `scaler` | **21** | `classifier` — 18 markers + D/A/S |
| `reg_features` + `reg_scaler` | **18** | `regressors` — they *predict* D/A/S, so those three cannot be inputs |

Feeding the 21-vector to the regressors is an immediate
`_check_n_features` 500. `predict_tabular()` builds both vectors and applies
each scaler to its own. If you retrain, keep those four keys in the bundle.

## 5. Extracted values are raw

`extraction.py` recovers real measurements — EAR blink rate, head pose, MFCCs,
F0, onset rate — and reports them in **real units** (`blinks/min`, `Hz`,
`words/s`), carried in each feature's `unit` field.

An earlier version mapped them onto the synthetic training distribution so the
fusion net stayed in-distribution. With that model gone there is nothing to keep
in-distribution, so the mapping was deleted: pitch now reports the true
**150.3 Hz** for a 150 Hz tone rather than a rescaled 170. If you ever feed
these to a model trained on the synthetic table, you will need to re-derive a
mapping — and you should not, because that table is noise.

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

### 7.3 Vite's default binds IPv6 only — fixed, do not revert

Vite 7 binds `::1` by default, so `http://127.0.0.1:5173` is refused while
`http://localhost:5173` works — which presents as "site can't be reached"
depending on which address you type. `vite.config.js` sets `host: true` (all
interfaces, incl. the LAN IP for phone testing) and `strictPort: true` so a
busy port fails loudly instead of silently moving to 5174.

### 7.7 start.sh owns its children

The foreground script kills both services on exit — that is what makes Ctrl+C
clean, but it also means anything that reaps the launching shell takes the
services with it. Use `./start.sh detach` to run in a separate session
(`start_new_session` via python; macOS has no `setsid`), then `./start.sh stop`.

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
| `/assess` | POST | **the orchestrator** — threshold + confidence fusion |
| `/extract/vision` | POST | multipart `files` (1..n) + optional `duration_s` |
| `/extract/audio` | POST | multipart `file` (wav) |
| `/predict/tabular` | POST | 21-feature classifier. `features` (18) **plus required** `depression_score`/`anxiety_score`/`stress_score` |
| `/demo/feature-shap` | POST | same inputs, plus SHAP. Returns a `warning` about where the accuracy comes from |
| `/predict/face` \| `/predict/speech` | POST | multipart `file` |
| `/explain/shap` | POST | per-feature contributions |
| `/explain/gradcam` | POST | base64 overlay, hooks `features[-1]` |
| `/report` | POST | Groq narrative; **503** without `GROQ_API_KEY` |
| `/metrics` | GET | the metrics + meta JSONs |

`/assess` is the important one. It bins the D+A+S composite, runs the face and
speech experts, fuses them by confidence, records the contextual markers, and
calls Groq. The frontend results page renders **only** from this payload.

Response shape:

```jsonc
{
  "timestamp": "...",
  "primary_assessment": { "mental_health_status", "class_probabilities",
                          "severity_scores", "composite_score", "composite_max",
                          "thresholds", "method": "composite_threshold" },
  "evidence_streams":   { "facial_expert", "speech_expert" },   // may be empty
  "modality_weights":   { "behavioral_physiological", "facial", "speech" },
  "corroboration":      ["facial"],            // experts agreeing with the status
  "corroboration_note": "1 of 2 expert(s) corroborate the assessment",
  "context_features":   { "<Feature>": { value, source, unit, detail, modality } },
  "classifier":         { "method": "gbm_21_feature", "error": null, "caveat": "..." },
  "threshold_crosscheck": { "mental_health_status", "class_probabilities",
                            "composite_score", "agrees": true|false },
  "regressed_scores":   { "Depression_Score", "Anxiety_Score", "Stress_Score" },
  "imputed_features":   ["..."],
  "explainability":     { "gradcam_heatmap": null, "shap": [...], "top_shap": [...], "note": "..." },
  "report":             { narrative, key_findings, recommendation, disclaimer } | null,
  "report_error":       "..." | null,
  "disclaimer":         "..."
}
```

`class_probabilities` come from the 21-feature classifier when it is available;
`threshold_crosscheck.class_probabilities` are **proximity to a band boundary**,
not likelihoods. `api/client.js` normalises this payload into the shape the
components read (`feature_provenance`, `evidence_streams.modality_weights`,
empty `explainability.shap`) so a rename does not ripple through the UI.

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
- **Thresholds `[30, 50, 70]` are defaults**, not learned. `train_tabular_revised.py`
  is expected to refine them from the training data; until it runs, the band
  boundaries are reasonable guesses on a 0–97 composite.
- **SHAP is dominated by D/A/S** and always will be — they are user-entered, so
  their attribution is bookkeeping, not insight. The evidence views render it
  anyway because the behavioural rows below it are still informative to look at.
- **Media features are on a different scale than training.** Extraction reports
  raw units (MFCC_Variance ~12000) while the synthetic training column has mean
  15.4 / sd 8.4. LightGBM is tree-based so these land past the last split rather
  than exploding, but they are far out of distribution — another reason not to
  read the behavioural attributions too hard.
