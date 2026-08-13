"""FastAPI application entry point.

Artifacts load once in the lifespan handler, before the first request; every
handler then reads from the shared registry.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    CORS_ORIGINS,
    DISCLAIMER,
)
from .routers import assess, explain, extract, guide, health, metrics, predict, report
from .services.extraction import warm_landmarker
from .services.registry import registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
log = logging.getLogger("psycai")


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.load_all()
    loaded = [k for k, v in registry.status().items() if v["loaded"]]
    log.info("startup complete — models loaded: %s", ", ".join(loaded) or "none")
    try:
        warm_landmarker()
        log.info("  landmarker loaded")
    except Exception as exc:  # noqa: BLE001 - degrade, don't crash
        log.warning("  landmarker FAILED: %s", exc)
    yield
    log.info("shutdown")


app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(predict.router)
app.include_router(predict.demo_router)
app.include_router(extract.router)
app.include_router(assess.router)
app.include_router(explain.router)
app.include_router(report.router)
app.include_router(metrics.router)

# The guide endpoints are mounted twice on purpose. The Vite dev server proxies
# /api/* to the backend and strips the prefix, so the browser's /api/chat lands
# on /chat here; the /api alias makes the same routes reachable at the literal
# paths when the backend is called directly (curl, another origin, prod behind a
# path-preserving proxy). Same handlers, one OpenAPI entry.
app.include_router(guide.router)
app.include_router(guide.router, prefix="/api", include_in_schema=False)


@app.get("/", tags=["system"])
def root() -> dict[str, str]:
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health",
        "disclaimer": DISCLAIMER,
    }
