"""Runtime configuration for the PsycAI backend.

Everything the app needs to boot: where the artifacts live, which torch device
to use, and the CORS origins for the Vite dev server. Secrets come from `.env`
(see `.env.example`); nothing here embeds a model parameter — those are read
from the `*_meta.json` files at load time.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# mediapipe imports matplotlib unconditionally (it's one of mediapipe's own
# dependencies, not ours). Left unset, matplotlib probes for a GUI backend
# (Qt/Tk) on import — extra native libraries this headless API never needs.
# Must be set before that first import happens anywhere in the process, so
# this sits at the top of the module FastAPI's entrypoint imports first.
os.environ.setdefault("MPLBACKEND", "Agg")

# backend/app/config.py -> backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent

# backend/.env wins, then the repo root. Loading both means a key placed at
# either level is picked up — `load_dotenv` never overwrites an already-set
# variable, so the more specific file takes precedence.
load_dotenv(BACKEND_DIR / ".env")
load_dotenv(BACKEND_DIR.parent / ".env")

# The backend reads only from its own copy of the artifacts. It never imports
# from, or reads out of, `ml/` — see CLAUDE.md "Conventions".
ARTIFACTS_DIR = Path(os.getenv("PSYCAI_ARTIFACTS_DIR", BACKEND_DIR / "artifacts"))

# Device is resolved cuda -> mps -> cpu, but the backend *defaults* to cpu.
# Set PSYCAI_DEVICE=auto to opt into accelerator selection.
DEVICE_PREFERENCE = os.getenv("PSYCAI_DEVICE", "cpu")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "PSYCAI_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if o.strip()
]

API_TITLE = "PsycAI API"
API_VERSION = "0.1.0"
API_DESCRIPTION = (
    "Explainable multimodal mental-health **screening support**. "
    "Every response is decision-support evidence, not a diagnosis."
)

# Repeated verbatim in responses so no consumer can mistake the output for a
# clinical result.
DISCLAIMER = (
    "Screening support only — not a medical diagnosis. "
    "Results are decision-support evidence for a qualified professional."
)

# Upper bound of each severity scale (CLAUDE.md "The three objectives"). These
# are properties of the scoring instrument, not of any trained model, so they
# are not in the meta sidecars. Used to render "19.1 / 34" style scores.
SEVERITY_MAX: dict[str, float] = {
    "Depression_Score": 34.0,
    "Anxiety_Score": 24.0,
    "Stress_Score": 39.0,
}


def resolve_device() -> str:
    """Resolve the torch device string, honouring PSYCAI_DEVICE."""
    pref = DEVICE_PREFERENCE.lower()
    if pref != "auto":
        return pref

    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
