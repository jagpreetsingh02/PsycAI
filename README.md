# PsycAI

Explainable multimodal mental-health **screening support** — facial expression,
speech emotion, and behavioral / acoustic / physiological signals combined into:

1. a 4-level mental-health status classification,
2. Depression / Anxiety / Stress severity estimates,
3. a per-modality explanation for every prediction.

> **Decision support, not diagnosis.** PsycAI is a screening aid. It does not
> diagnose any medical or psychiatric condition, and its output must never be
> presented as one.

## Repo layout

```
PsycAI/
├── ml/                training scripts, notebooks, src/, artifacts/, reports/
│   ├── artifacts/     trained weights + metadata (source of truth)
│   ├── notebooks/
│   ├── reports/
│   └── src/models/
├── backend/           FastAPI app
│   ├── app/           models/, routers/, services/, utils/
│   └── artifacts/     copy of ml/artifacts/ — the backend loads from here
├── frontend/          React + Vite (added later)
├── docs/              problem statement, dataset description, metrics, notes
├── CLAUDE.md          project guide
├── .gitignore
└── README.md
```

## Artifacts

`ml/artifacts/` is the source of truth; `backend/artifacts/` is a copy, and the
backend loads only from that copy — it never imports from `ml/`. Keep the two
directories in sync when models are retrained. All mappings and preprocessing
parameters are read from the `*_meta.json` files, never hard-coded.

## Status

Training complete (tabular, face, speech, fusion).

**Backend** ([backend/README.md](backend/README.md)) — live: `/health`,
`/predict/tabular`, `/predict/fusion`, `/report`. Stubbed (501):
`/predict/face`, `/predict/speech`, `/explain/shap`, `/explain/gradcam`,
`/metrics`. All four artifact groups load at startup.

**Frontend** ([frontend/README.md](frontend/README.md)) — hero, assessment form,
and the three-stage results flow, wired to the live endpoints.

## Run

```bash
./start.sh              # both services; Ctrl+C stops everything
./start.sh backend      # backend only
./start.sh frontend     # frontend only
./start.sh --setup      # force dependency reinstall, then start
```

The first run creates `.venv`, installs `backend/requirements.txt` and
`frontend/node_modules`, installs `libomp` via Homebrew (LightGBM needs it on
macOS), and downloads the 3.6 MB MediaPipe face-landmarker bundle. It also
clears anything stale on ports 8000/5173 and waits for `/health` before starting
the frontend.

- app — <http://localhost:5173> (Vite binds to `localhost`, **not** `127.0.0.1`)
- api — <http://127.0.0.1:8000/docs>

Ports are overridable with `PSYCAI_BACKEND_PORT` / `PSYCAI_FRONTEND_PORT`.

To run either half by hand:

```bash
cd backend && ../.venv/bin/python -m uvicorn app.main:app --port 8000
cd frontend && npm install && npm run dev
```

See [CLAUDE.md](CLAUDE.md) for the full project guide, data caveats, and API contract.
