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

Training complete (tabular, face, speech, fusion). Backend and frontend to follow.

See [CLAUDE.md](CLAUDE.md) for the full project guide, data caveats, and API contract.
# PsycAI
