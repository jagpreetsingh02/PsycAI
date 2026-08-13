"""Shared preprocessing — the only place raw input becomes model input.

Every parameter used here (feature order, image size, normalize mean/std,
sample rate, mel settings, frame count) is passed in from a `*_meta.json` file.
Nothing is hard-coded, so retraining and shipping a new meta file is enough to
keep the API in step with the models.
"""

from __future__ import annotations

import io
from typing import Any, Mapping, Sequence

import numpy as np


class MissingFeatures(ValueError):
    """Raised when a request omits features the model requires."""

    def __init__(self, missing: Sequence[str], expected: Sequence[str]) -> None:
        self.missing = list(missing)
        self.expected = list(expected)
        super().__init__(f"missing required features: {', '.join(self.missing)}")


def vectorize_features(
    features: Mapping[str, float], feature_names: Sequence[str]
) -> np.ndarray:
    """Order a feature dict into the (1, n) row the model was trained on.

    Feature order matters and differs between artifacts — the tabular pickle
    carries the CSV column order while `fusion_meta.json` carries the
    modality-grouped order — so each caller passes its own model's list.
    Unknown extra keys are ignored; missing ones are an error.
    """
    missing = [name for name in feature_names if name not in features]
    if missing:
        raise MissingFeatures(missing, feature_names)
    row = [float(features[name]) for name in feature_names]
    return np.asarray([row], dtype=np.float64)


def preprocess_image(image_bytes: bytes, face_meta: dict[str, Any]):
    """Bytes -> (1, 3, H, W) float tensor, matching the training eval transform.

    `train_face_effnet.py` evaluates with Grayscale(3) -> Resize -> ToTensor ->
    Normalize; `img_size` and the normalize mean/std come from `face_meta.json`.
    """
    import torch
    from PIL import Image

    img_size = int(face_meta["img_size"])
    mean = face_meta["normalize"]["mean"]
    std = face_meta["normalize"]["std"]

    img = Image.open(io.BytesIO(image_bytes))
    # Grayscale(3): collapse to luminance, then repeat to 3 channels, exactly as
    # the training transform did for the FER2013 images.
    img = img.convert("L").convert("RGB").resize((img_size, img_size))

    arr = np.asarray(img, dtype=np.float32) / 255.0        # (H, W, 3)
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


def preprocess_audio(wav_bytes: bytes, speech_meta: dict[str, Any]):
    """Bytes -> (1, 1, n_mels, max_frames) float tensor.

    Reproduces `logmel()` from `train_speech_cnn.py`: load at `sr` mono, trim
    silence, pad/crop to `duration`, log-mel with `n_fft`/`hop`/`n_mels`, pad or
    crop to `max_frames`, then per-clip standardisation. `librosa` is imported
    lazily so the API can start without the audio stack installed.
    """
    import librosa
    import torch

    sr = int(speech_meta["sr"])
    duration = float(speech_meta["duration"])
    n_mels = int(speech_meta["n_mels"])
    n_fft = int(speech_meta["n_fft"])
    hop = int(speech_meta["hop"])
    max_frames = int(speech_meta["max_frames"])

    y, _ = librosa.load(io.BytesIO(wav_bytes), sr=sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)
    target_len = int(sr * duration)
    y = np.pad(y, (0, max(0, target_len - len(y))))[:target_len]

    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels
        ),
        ref=np.max,
    )
    if mel.shape[1] < max_frames:
        mel = np.pad(mel, ((0, 0), (0, max_frames - mel.shape[1])))
    mel = mel[:, :max_frames]
    mel = (mel - mel.mean()) / (mel.std() + 1e-8)

    return torch.from_numpy(mel.astype(np.float32))[None, None]


def softmax_dict(logits: np.ndarray, labels: Sequence[str]) -> dict[str, float]:
    """Softmax a 1-D logit vector into a label -> probability dict."""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    probs = exp / exp.sum()
    return {label: round(float(p), 6) for label, p in zip(labels, probs)}
