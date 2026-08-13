# PsycAI Frontend

React + Vite + Tailwind v4 + Motion. The design system is lifted from
`PsycAI Hero.html` — Newsreader display serif, IBM Plex Sans body, IBM Plex Mono
for every number, navy `#33366E` with an amber `#D98A3D` accent on a `#F7F8FB`
canvas.

## Run

The backend must be running first (see [../backend/README.md](../backend/README.md)):

```bash
cd ../backend && ../.venv/bin/python -m uvicorn app.main:app --port 8000
```

Then:

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

Vite proxies `/api/*` to `http://127.0.0.1:8000`, so requests are same-origin in
dev and never hit CORS preflight. To point at a different backend, set
`VITE_API_BASE` in `frontend/.env.local` (see `.env.example`).

**Use `localhost:5173`, not `127.0.0.1:5173`** — Vite 7 binds the dev server to
`localhost`, which resolves to `::1`; the IPv4 loopback will refuse the
connection.

```bash
npm run build        # production build -> dist/
npm run preview
```

## Flow

`Hero → AssessmentForm → ResultsPage`, held in `App.jsx` state (no router yet,
and no `localStorage`/`sessionStorage` anywhere per CLAUDE.md).

The three result stages follow the UX spec:

| Stage | Component | Shows |
| --- | --- | --- |
| 1 | `ClassificationCard` | Pulsing status emoji, class, confidence, unlabelled probability bars |
| 2 | `SeverityGauges` | Three animated circular gauges — numbers only |
| 3 | `ModalityBar` + buttons | Gate weights, then Evidence / Report on demand |

`EvidencePanel` is a bottom sheet; `ReportModal` is a centred dialog. Both use
Motion's `AnimatePresence` so they animate out, and both close on backdrop click.

## Backend wiring

| Call | Endpoint | State |
| --- | --- | --- |
| Startup | `GET /health` | live — drives the nav's "4 / 4 models" pill and supplies the authoritative feature list + class order |
| Run screening | `POST /predict/fusion` **and** `POST /predict/tabular` | live — fired together via `Promise.allSettled`; fusion is the headline, the GBM corroborates in the Evidence sheet |
| Report button | `POST /report` | live, but 503 until `GROQ_API_KEY` is set |
| Evidence sheet | `POST /explain/shap`, `POST /explain/gradcam` | **501 stubs** — rendered as a dashed "pending" block, not an error |

Because the two predictions use `allSettled`, one model failing still renders a
result; only both failing surfaces an error.

## Design notes

- **Status colours are the hero's, not the spec's.** The UX spec asked for
  `#10b981 / #f59e0b / #ef6b3b / #dc2626`; those neon Tailwind defaults clash
  with the hero's muted editorial palette, so the app uses
  `#2F7D64 / #B7862B / #C46A3B / #B0453E` — same semantic ramp, same family as
  the rest of the page. All tokens live in `src/index.css` under `@theme`.
- **Gauge fills are clamped to [0, 1]** (`clamp01`). The regressors are
  unconstrained and can predict slightly outside a scale, which would otherwise
  overfill or invert the arc.
- **Motion is `motion/react`**, not `framer-motion` — Motion's current package,
  per CLAUDE.md's stack. The API is otherwise identical to the spec's snippets.
- `prefers-reduced-motion: reduce` disables every animation and transition
  globally, carried over from the hero's own motion contract.

## Known gaps

- No upload path for face/speech yet — those endpoints are still stubs, so
  `expert_votes` is always empty and Grad-CAM has no image to attribute.
- The Evidence sheet's SHAP block is a placeholder until `/explain/shap` ships.
- No routing; deep-linking to a result is not possible yet.
