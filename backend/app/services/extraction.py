"""Multimodal feature extraction — media in, model features out.

Eight of the eighteen fusion features are recoverable from media:

    vision  Facial_Emotion_Variance, Eye_Blink_Rate, Smile_Intensity, Head_Motion_Index
    audio   MFCC_Mean, MFCC_Variance, Pitch_Mean, Speech_Rate

Everything here returns, alongside each value, a `source` flag saying how it was
obtained — `measured`, `static_proxy`, or `imputed`. The UI is required to
surface that distinction: a blink *rate* cannot be measured from one still
frame, and presenting a proxy as a measurement would be a lie about evidence.

VALUES ARE RAW
--------------
These eight features are **contextual evidence only** — since the fusion model
was removed, nothing consumes them as model input. They are therefore reported
in their real physical units (blinks/min, Hz, words/s) rather than mapped onto
the synthetic training distribution. The earlier calibration bridge existed
solely to keep the fusion net in-distribution; with that model gone, mapping
real measurements onto a synthetic scale would invent precision for no reason.

What still drives the assessment is the face/speech *experts* (CNNs over the raw
media, real benchmark scores) and the threshold classifier over D+A+S.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import ARTIFACTS_DIR

# MediaPipe Face Mesh landmark indices (478-point model).
# Each eye: [outer, upper-1, upper-2, inner, lower-2, lower-1] for the EAR ratio.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH_CORNERS = (61, 291)
FACE_EDGES = (234, 454)  # left / right cheek extremes
NOSE_TIP = 1

EAR_BLINK_THRESHOLD = 0.20  # eye considered closed below this
MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "vendor" / "face_landmarker.task"


@dataclass
class Feature:
    """One extracted value plus how it was obtained."""

    value: float
    source: str  # measured | static_proxy | imputed
    detail: str = ""
    name: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": round(float(self.value), 4),
            "source": self.source,
            "detail": self.detail,
            "unit": UNITS.get(self.name, ""),
        }


@dataclass
class ExtractionResult:
    features: dict[str, Feature] = field(default_factory=dict)
    expert: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    def feature_values(self) -> dict[str, float]:
        return {k: v.value for k, v in self.features.items()}

    def as_dict(self) -> dict[str, Any]:
        for key, feat in self.features.items():
            feat.name = key
        return {
            "features": {k: v.as_dict() for k, v in self.features.items()},
            "expert": self.expert,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------
# units
# --------------------------------------------------------------------------

# Real unit for each extracted feature, carried into the payload so the UI can
# render "22.4 blinks/min" instead of a bare number.
UNITS: dict[str, str] = {
    "Eye_Blink_Rate": "blinks/min",
    "Head_Motion_Index": "index 0-1",
    "Facial_Emotion_Variance": "entropy 0-1",
    "Smile_Intensity": "index 0-1",
    "MFCC_Mean": "dB",
    "MFCC_Variance": "dB^2",
    "Pitch_Mean": "Hz",
    "Speech_Rate": "words/s",
}


def feature_stats() -> dict[str, tuple[float, float]]:
    """(mean, sd) per feature from the tabular scaler.

    Only used by the SHAP demo endpoint, which still needs a complete 18-vector.
    The assessment path no longer imputes anything — a feature that was not
    collected is reported as absent rather than silently invented.
    """
    import joblib

    bundle = joblib.load(ARTIFACTS_DIR / "tabular_models.pkl")
    scaler = bundle["scaler"]
    return {
        name: (float(m), float(s))
        for name, m, s in zip(bundle["features"], scaler.mean_, scaler.scale_)
    }


def impute_missing(
    provided: dict[str, float], feature_order: Sequence[str]
) -> tuple[dict[str, float], list[str]]:
    """Fill absent features with the training mean — SHAP demo only."""
    stats = feature_stats()
    filled: dict[str, float] = {}
    imputed: list[str] = []
    for name in feature_order:
        if name in provided and provided[name] is not None:
            filled[name] = float(provided[name])
        else:
            filled[name] = stats.get(name, (0.0, 1.0))[0]
            imputed.append(name)
    return filled, imputed


# --------------------------------------------------------------------------
# vision
# --------------------------------------------------------------------------

_LANDMARKER = None


def _landmarker():
    """Lazily build the FaceLandmarker (IMAGE mode), reused across requests."""
    global _LANDMARKER
    if _LANDMARKER is None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"face_landmarker.task not found at {MODEL_PATH}. "
                "Download it with the command in backend/README.md."
            )
        _LANDMARKER = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )
    return _LANDMARKER


def warm_landmarker() -> None:
    """Build the FaceLandmarker now, at startup, instead of on the first request.

    Building it is what pulls in mediapipe's own matplotlib + opencv-contrib
    dependencies — mediapipe requires both unconditionally, regardless of
    what this app imports itself. Deferred lazily, that one-time import
    spike landed inside a live request that also needed room for the
    tabular model, LightGBM and a Groq call — enough to cross Render's
    512MB free-tier cap and get the process OOM-killed mid-request. Paying
    the cost once at boot, before the health check routes any traffic, is
    strictly better than paying it during a request that has to share the
    ceiling with everything else already running.
    """
    _landmarker()


def _decode(image_bytes: bytes) -> np.ndarray:
    import cv2

    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image — expected JPEG or PNG bytes.")
    return img


def _eye_aspect_ratio(pts: np.ndarray, idx: Sequence[int]) -> float:
    """Standard 6-point EAR: (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horizontal))


def _euler_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """Yaw / pitch / roll in degrees from MediaPipe's 4x4 pose matrix.

    MediaPipe already solves the metric head pose, so this replaces the
    cv2.solvePnP step: the matrix is the same quantity, computed against the
    canonical face model with no extra PnP solve or camera-intrinsics guess.
    """
    sy = math.sqrt(m[0, 0] ** 2 + m[1, 0] ** 2)
    if sy < 1e-6:
        return (
            math.degrees(math.atan2(-m[1, 2], m[1, 1])),
            math.degrees(math.atan2(-m[2, 0], sy)),
            0.0,
        )
    return (
        math.degrees(math.atan2(-m[2, 0], sy)),  # yaw
        math.degrees(math.atan2(m[2, 1], m[2, 2])),  # pitch
        math.degrees(math.atan2(m[1, 0], m[0, 0])),  # roll
    )


def _analyse_frame(img_bgr: np.ndarray) -> dict[str, Any] | None:
    """Landmarks, blendshapes and pose for a single frame."""
    import cv2
    import mediapipe as mp

    res = _landmarker().detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    )
    if not res.face_landmarks:
        return None

    h, w = img_bgr.shape[:2]
    pts = np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float64)
    blend = (
        {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
        if res.face_blendshapes
        else {}
    )
    yaw = pitch = roll = 0.0
    if res.facial_transformation_matrixes:
        yaw, pitch, roll = _euler_from_matrix(np.array(res.facial_transformation_matrixes[0]))

    ear = (
        _eye_aspect_ratio(pts, LEFT_EYE) + _eye_aspect_ratio(pts, RIGHT_EYE)
    ) / 2.0
    face_w = float(np.linalg.norm(pts[FACE_EDGES[0]] - pts[FACE_EDGES[1]])) or 1.0
    mouth_w = float(np.linalg.norm(pts[MOUTH_CORNERS[0]] - pts[MOUTH_CORNERS[1]]))

    return {
        "ear": ear,
        "blend": blend,
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "nose": pts[NOSE_TIP],
        "mouth_ratio": mouth_w / face_w,
    }


def extract_vision(
    frames: Sequence[bytes],
    duration_s: float | None = None,
    emotion_probs: Sequence[float] | None = None,
    happy_prob: float | None = None,
) -> ExtractionResult:
    """Extract the four facial features from one image or a frame burst.

    A single frame yields an *openness proxy* for blink rate, flagged
    `static_proxy`; a burst (>= 2 frames with a duration) yields a measured
    blinks-per-minute from EAR threshold crossings.
    """
    out = ExtractionResult()
    if not frames:
        out.notes.append("No frames supplied.")
        return out

    analysed = []
    for raw in frames:
        try:
            a = _analyse_frame(_decode(raw))
        except Exception as exc:  # noqa: BLE001
            out.notes.append(f"Frame skipped: {type(exc).__name__}: {exc}")
            continue
        if a:
            analysed.append(a)

    if not analysed:
        out.notes.append("No face detected in the supplied media.")
        return out

    multi = len(analysed) >= 2 and (duration_s or 0) > 0
    ears = np.array([a["ear"] for a in analysed])

    # ---- Eye_Blink_Rate -------------------------------------------------
    if multi:
        closed = ears < EAR_BLINK_THRESHOLD
        # count falling edges: open -> closed transitions
        blinks = int(np.sum(closed[1:] & ~closed[:-1])) + int(closed[0])
        rate = blinks / max(duration_s, 1e-3) * 60.0
        out.features["Eye_Blink_Rate"] = Feature(
            rate,
            "measured",
            f"{blinks} blink(s) over {duration_s:.1f}s = {rate:.1f}/min",
        )
    else:
        # One frame gives openness, never a rate. Map openness to a plausible
        # rate and say so — a wide-open eye implies an unremarkable blink rate.
        # Map openness onto a plausible resting rate (~17/min at fully open,
        # rising as the eye sits more closed). Flagged static_proxy: it is an
        # inference from one frame, not a count.
        openness = float(np.clip(ears.mean() / 0.30, 0.0, 1.5))
        openness_rate = round(17.0 + (0.9 - openness) * 10.0, 2)
        out.features["Eye_Blink_Rate"] = Feature(
            openness_rate,
            "static_proxy",
            f"EAR openness {ears.mean():.3f} from a single frame — not a measured rate",
        )

    # ---- Head_Motion_Index ----------------------------------------------
    if multi:
        noses = np.array([a["nose"] for a in analysed])
        disp = float(np.mean(np.linalg.norm(np.diff(noses, axis=0), axis=1)))
        rot = float(
            np.mean([abs(a["yaw"]) + abs(a["pitch"]) + abs(a["roll"]) for a in analysed])
        )
        # Composite 0-1 index: per-frame nose displacement plus rotational
        # deviation, each normalised against a brisk-movement reference.
        motion_index = round(min(1.0, disp / 12.0 + rot / 60.0), 4)
        out.features["Head_Motion_Index"] = Feature(
            motion_index,
            "measured",
            f"nose displacement {disp:.1f}px/frame, mean rotation {rot:.1f}deg",
        )
    else:
        a = analysed[0]
        rot = abs(a["yaw"]) + abs(a["pitch"]) + abs(a["roll"])
        out.features["Head_Motion_Index"] = Feature(
            min(1.0, rot / 30.0),
            "static_proxy",
            f"rotational deviation from frontal {rot:.1f}deg (no motion across frames)",
        )

    # ---- Facial_Emotion_Variance ----------------------------------------
    # Spread of the emotion CNN's softmax: a confident single emotion means low
    # variance, a flat distribution means high variance.
    if emotion_probs is not None and len(emotion_probs) > 1:
        p = np.clip(np.asarray(emotion_probs, dtype=float), 1e-9, 1.0)
        p = p / p.sum()
        entropy = float(-(p * np.log(p)).sum() / math.log(len(p)))  # 0..1
        out.features["Facial_Emotion_Variance"] = Feature(
            entropy,
            "measured",
            f"normalised softmax entropy {entropy:.3f}",
        )
    else:
        # Fall back to blendshape spread when the expert vote is unavailable.
        spread = float(np.std([a["blend"].get("jawOpen", 0.0) for a in analysed])) if multi else 0.0
        out.features["Facial_Emotion_Variance"] = Feature(
            spread,
            "static_proxy",
            "emotion softmax unavailable; blendshape spread used",
        )

    # ---- Smile_Intensity -------------------------------------------------
    smile_bs = float(
        np.mean(
            [
                (a["blend"].get("mouthSmileLeft", 0.0) + a["blend"].get("mouthSmileRight", 0.0))
                / 2.0
                for a in analysed
            ]
        )
    )
    mouth_ratio = float(np.mean([a["mouth_ratio"] for a in analysed]))
    geo = float(np.clip((mouth_ratio - 0.35) / 0.15, 0.0, 1.0))
    parts = [smile_bs, geo] + ([float(happy_prob)] if happy_prob is not None else [])
    smile = float(np.clip(np.mean(parts), 0.0, 1.0))
    out.features["Smile_Intensity"] = Feature(
        smile,
        "measured",
        f"blendshape {smile_bs:.2f}, mouth/face geometry {geo:.2f}"
        + (f", happy p={happy_prob:.2f}" if happy_prob is not None else ""),
    )

    out.notes.append(
        f"{len(analysed)} frame(s) analysed"
        + (f" over {duration_s:.1f}s" if multi else " (single frame)")
    )
    return out


# --------------------------------------------------------------------------
# audio
# --------------------------------------------------------------------------


def extract_audio(wav_bytes: bytes, speech_meta: dict[str, Any]) -> ExtractionResult:
    """Extract the four acoustic features from a wav clip."""
    import librosa

    out = ExtractionResult()
    sr = int(speech_meta.get("sr", 16000))

    y, _ = librosa.load(io.BytesIO(wav_bytes), sr=sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)
    if y.size < sr * 0.2:
        out.notes.append("Clip too short after silence trimming (<0.2s).")
        return out

    duration = len(y) / sr

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = float(np.mean(mfcc))
    mfcc_var = float(np.var(mfcc))
    out.features["MFCC_Mean"] = Feature(
        mfcc_mean,
        "measured",
        f"raw librosa MFCC mean {mfcc_mean:.2f} over 13 coefficients",
    )
    out.features["MFCC_Variance"] = Feature(
        mfcc_var,
        "measured",
        f"raw librosa MFCC variance {mfcc_var:.1f}",
    )

    # ---- Pitch_Mean ------------------------------------------------------
    try:
        f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
        voiced_f0 = f0[~np.isnan(f0)]
        if voiced_f0.size:
            pitch = float(np.mean(voiced_f0))
            out.features["Pitch_Mean"] = Feature(
                pitch,
                "measured",
                f"mean F0 {pitch:.1f} Hz over {voiced_f0.size} voiced frames",
                )
        else:
            out.notes.append("No voiced frames found — Pitch_Mean will be imputed.")
    except Exception as exc:  # noqa: BLE001
        out.notes.append(f"Pitch estimation failed ({type(exc).__name__}) — will impute.")

    # ---- Speech_Rate -----------------------------------------------------
    # Syllable-nucleus proxy: onset peaks per second, ~1.4 syllables per word.
    try:
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=False)
        syll_per_s = len(onsets) / max(duration, 1e-3)
        words_per_s = syll_per_s / 1.4
        out.features["Speech_Rate"] = Feature(
            words_per_s,
            "measured",
            f"{len(onsets)} onsets over {duration:.1f}s = {words_per_s:.2f} words/s (proxy)",
        )
    except Exception as exc:  # noqa: BLE001
        out.notes.append(f"Onset detection failed ({type(exc).__name__}) — will impute.")

    out.notes.append(f"{duration:.1f}s of audio analysed at {sr} Hz")
    return out
