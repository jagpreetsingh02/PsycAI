"""Loaders for everything that lives in the `*_meta.json` sidecars.

Nothing in the backend may hard-code an emotion->stress table, a normalize
mean/std, an audio parameter, a feature list or a class order. This module is
the single place those values enter the process, so the API can never drift
away from the models that were actually trained.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_meta(path: Path) -> dict[str, Any]:
    """Read a `*_meta.json` sidecar."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def index_to_emotion(meta: dict[str, Any]) -> list[str]:
    """Emotion names ordered by class index, as an ordered list.

    `index_to_emotion` round-trips through JSON with string keys, so sort
    numerically rather than trusting dict order.
    """
    raw = meta.get("index_to_emotion")
    if raw:
        return [raw[k] for k in sorted(raw, key=lambda k: int(k))]
    # Fall back to whichever flat class list this meta file uses.
    for key in ("classes", "emotions"):
        if key in meta:
            return list(meta[key])
    raise KeyError("meta file has no index_to_emotion / classes / emotions")


def stress_lookup(meta: dict[str, Any]) -> dict[str, str]:
    """Case-normalised emotion -> stress-level map read from the meta file.

    The face model's `classes` are title-cased ("Angry") while its
    `emotion_to_stress` keys are lower-case ("angry"), so lookups are done on a
    casefolded key rather than the raw label.
    """
    return {k.casefold(): v for k, v in meta["emotion_to_stress"].items()}


def emotion_to_stress(meta: dict[str, Any], emotion: str) -> str | None:
    """Map one emotion label to its stress level, or None if unmapped."""
    return stress_lookup(meta).get(emotion.casefold())


def group_slices(groups: dict[str, list[str]]) -> dict[str, tuple[int, int]]:
    """Contiguous [start, end) column slice for each modality group.

    Mirrors the `sl` dict built in `train_multitask_fusion.py`: groups are laid
    out back-to-back in the order they appear in `fusion_meta.json["groups"]`,
    which is the same order the flat `features` list uses.
    """
    slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, cols in groups.items():
        slices[name] = (cursor, cursor + len(cols))
        cursor += len(cols)
    return slices
