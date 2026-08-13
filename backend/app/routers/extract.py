"""`/extract/*` — media in, model-ready features out.

Both endpoints return the extracted features **with provenance**: every value
carries whether it was `measured` or a `static_proxy`, so the wizard can label
estimates honestly instead of presenting them as measurements.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..services.extraction import extract_audio, extract_vision
from ..services.inference import predict_face, predict_speech
from ..services.registry import registry

router = APIRouter(prefix="/extract", tags=["extract"])


@router.post("/vision")
async def vision(
    files: list[UploadFile] = File(..., description="One image, or a burst of frames."),
    duration_s: float | None = Form(
        None, description="Wall-clock seconds the burst spans. Required for a measured blink rate."
    ),
) -> dict[str, Any]:
    """Image or frame burst -> 4 facial features + face expert vote."""
    frames = [await f.read() for f in files]
    if not any(frames):
        raise HTTPException(422, "No image data received.")

    # The face expert both votes and supplies the softmax that
    # Facial_Emotion_Variance is derived from, so run it on the sharpest frame
    # available (the first).
    expert: dict[str, Any] | None = None
    emotion_probs = happy_prob = None
    if registry.face_model is not None:
        try:
            expert = predict_face(registry, frames[0])
            emotion_probs = list(expert["probs"].values())
            happy_prob = next(
                (p for label, p in expert["probs"].items() if label.casefold() == "happy"),
                None,
            )
        except Exception as exc:  # noqa: BLE001 - extraction still useful without it
            expert = {"error": f"{type(exc).__name__}: {exc}"}

    try:
        result = extract_vision(
            frames,
            duration_s=duration_s,
            emotion_probs=emotion_probs,
            happy_prob=happy_prob,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not read image: {type(exc).__name__}: {exc}") from exc
    result.expert = expert
    if not result.features:
        raise HTTPException(422, {"error": "No face detected.", "notes": result.notes})
    return result.as_dict()


@router.post("/audio")
async def audio(file: UploadFile = File(..., description="A wav clip.")) -> dict[str, Any]:
    """Wav -> 4 acoustic features + speech expert vote."""
    raw = await file.read()
    if not raw:
        raise HTTPException(422, "No audio data received.")

    if registry.speech_meta is None:
        raise HTTPException(503, "Speech model unavailable; cannot read audio parameters.")

    expert: dict[str, Any] | None = None
    if registry.speech_model is not None:
        try:
            expert = predict_speech(registry, raw)
        except Exception as exc:  # noqa: BLE001
            expert = {"error": f"{type(exc).__name__}: {exc}"}

    try:
        result = extract_audio(raw, registry.speech_meta)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not decode audio: {type(exc).__name__}: {exc}") from exc

    result.expert = expert
    if not result.features:
        raise HTTPException(422, {"error": "No usable audio.", "notes": result.notes})
    return result.as_dict()
