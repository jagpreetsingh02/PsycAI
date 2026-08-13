"""Model registry — every artifact is loaded once, at startup.

Each artifact group loads independently: a missing or broken file is recorded
and reported by `/health` as `loaded: false` instead of taking the whole
process down, so the endpoints that do work stay available.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..config import ARTIFACTS_DIR, resolve_device
from ..models.face import build_face_model
from ..models.fusion import GroupedFusion
from ..models.speech import SpeechCNN
from ..utils.mappings import index_to_emotion, load_meta

log = logging.getLogger("psycai.registry")


class ModelRegistry:
    """Holds every loaded artifact for the lifetime of the process."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.device: str = "cpu"

        # tabular (GBM baseline)
        self.tabular: dict[str, Any] | None = None
        # fusion (grouped cross-attention MTL net)
        self.fusion_model: GroupedFusion | None = None
        self.fusion_meta: dict[str, Any] | None = None
        self.feature_scaler = None
        self.target_scaler = None
        # face / speech experts
        self.face_model = None
        self.face_meta: dict[str, Any] | None = None
        self.face_labels: list[str] | None = None
        self.speech_model = None
        self.speech_meta: dict[str, Any] | None = None
        self.speech_labels: list[str] | None = None
        # metrics JSONs for the model-card endpoint
        self.metrics: dict[str, Any] = {}

        self.errors: dict[str, str] = {}

    # ---------------------------------------------------------------- loading

    def load_all(self) -> None:
        self.device = resolve_device()
        log.info("loading artifacts from %s on device=%s", self.artifacts_dir, self.device)
        for name, loader in (
            ("tabular", self._load_tabular),
            ("fusion", self._load_fusion),
            ("face", self._load_face),
            ("speech", self._load_speech),
            ("metrics", self._load_metrics),
        ):
            try:
                loader()
                log.info("  %-8s loaded", name)
            except Exception as exc:  # noqa: BLE001 - degrade, don't crash
                self.errors[name] = f"{type(exc).__name__}: {exc}"
                log.warning("  %-8s FAILED: %s", name, self.errors[name])

    def _load_tabular(self) -> None:
        import joblib

        bundle = joblib.load(self.artifacts_dir / "tabular_models.pkl")
        required = {"classifier", "regressors", "scaler", "features", "class_order"}
        missing = required - bundle.keys()
        if missing:
            raise KeyError(f"tabular_models.pkl missing keys: {sorted(missing)}")
        self.tabular = bundle

    def _load_fusion(self) -> None:
        import joblib
        import torch

        meta = load_meta(self.artifacts_dir / "fusion_meta.json")
        scalers = joblib.load(self.artifacts_dir / "fusion_scalers.pkl")

        model = GroupedFusion(
            groups=meta["groups"],
            d_model=int(meta["d_model"]),
            heads=int(meta["heads"]),
            n_classes=len(meta["class_order"]),
            n_reg=len(meta["reg_targets"]),
        )
        state = torch.load(
            self.artifacts_dir / "fusion_mtl.pth",
            map_location=self.device,
            weights_only=True,
        )
        # strict=True: a shape or name mismatch means the reconstruction drifted
        # from the training script and must fail loudly.
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()

        self.fusion_model = model
        self.fusion_meta = meta
        self.feature_scaler = scalers["feature_scaler"]
        self.target_scaler = scalers["target_scaler"]

    def _load_face(self) -> None:
        import torch

        meta = load_meta(self.artifacts_dir / "face_meta.json")
        labels = index_to_emotion(meta)
        model = build_face_model(len(labels))
        state = torch.load(
            self.artifacts_dir / "face_effb0_best.pth",
            map_location=self.device,
            weights_only=True,
        )
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()

        self.face_model = model
        self.face_meta = meta
        self.face_labels = labels

    def _load_speech(self) -> None:
        import torch

        meta = load_meta(self.artifacts_dir / "speech_meta.json")
        labels = index_to_emotion(meta)
        model = SpeechCNN(len(labels))
        state = torch.load(
            self.artifacts_dir / "speech_cnn_best.pth",
            map_location=self.device,
            weights_only=True,
        )
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()

        self.speech_model = model
        self.speech_meta = meta
        self.speech_labels = labels

    def _load_metrics(self) -> None:
        """Collect every metrics/meta JSON for the model-card endpoint."""
        for key, filename in (
            ("tabular", "tabular_metrics.json"),
            ("face", "face_meta.json"),
            ("speech", "speech_meta.json"),
            ("fusion", "fusion_meta.json"),
        ):
            path = self.artifacts_dir / filename
            if path.exists():
                with open(path, "r", encoding="utf-8") as fh:
                    self.metrics[key] = json.load(fh)

    # ---------------------------------------------------------------- status

    def status(self) -> dict[str, dict[str, Any]]:
        """Per-model load state, as reported by `/health`."""
        return {
            "tabular": {
                "loaded": self.tabular is not None,
                "detail": self.errors.get("tabular"),
                "features": list(self.tabular["features"]) if self.tabular else None,
                "class_order": list(self.tabular["class_order"]) if self.tabular else None,
            },
            "fusion": {
                "loaded": self.fusion_model is not None,
                "detail": self.errors.get("fusion"),
                "features": list(self.fusion_meta["features"]) if self.fusion_meta else None,
                "class_order": (
                    list(self.fusion_meta["class_order"]) if self.fusion_meta else None
                ),
            },
            "face": {
                "loaded": self.face_model is not None,
                "detail": self.errors.get("face"),
                "labels": self.face_labels,
            },
            "speech": {
                "loaded": self.speech_model is not None,
                "detail": self.errors.get("speech"),
                "labels": self.speech_labels,
            },
        }


# Process-wide singleton, populated by the FastAPI lifespan handler.
registry = ModelRegistry()
