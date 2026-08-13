"""Multimodal feature extraction — media in, model features out.

Eight of the eighteen fusion features are recoverable from media:

    vision  Facial_Emotion_Variance, Eye_Blink_Rate, Smile_Intensity, Head_Motion_Index
    audio   MFCC_Mean, MFCC_Variance, Pitch_Mean, Speech_Rate

Everything here returns, alongside each value, a `source` flag saying how it was
obtained — `measured`, `static_proxy`, or `imputed`. The UI is required to
surface that distinction: a blink *rate* cannot be measured from one still
frame, and presenting a proxy as a measurement would be a lie about evidence.

IMPORTANT CALIBRATION CAVEAT
----------------------------
The 18-feature training table is synthetic. Its `MFCC_Mean` column has mean
-0.16 / sd 28.9, which is not the scale real librosa MFCCs come out on; the same
applies to the other acoustic and facial columns. Extracted values are therefore
mapped onto the training distribution (see `_to_training_scale`) rather than fed
in raw, and every extracted feature is reported with `calibrated: true` so the
provenance stays visible. Without a real labelled recording set there is no way
to fit an honest mapping — this is a demo-grade bridge, not a validated one.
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
    calibrated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": round(float(self.value), 4),
            "source": self.source,
            "detail": self.detail,
            "calibrated": self.calibrated,
        }


@dataclass
class ExtractionResult:
    features: dict[str, Feature] = field(default_factory=dict)
    expert: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    def feature_values(self) -> dict[str, float]:
        return {k: v.value for k, v in self.features.items()}

    def as_dict(self) -> dict[str, Any]:
        return {
            "features": {k: v.as_dict() for k, v in self.features.items()},
            "expert": self.expert,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------

_SCALER_STATS: dict[str, tuple[float, float]] | None = None


def training_stats() -> dict[str, tuple[float, float]]:
    """(mean, sd) per feature, straight from the fitted fusion feature_scaler."""
    global _SCALER_STATS
    if _SCALER_STATS is None:
        import joblib

        from ..utils.mappings import load_meta

        scalers = joblib.load(ARTIFACTS_DIR / "fusion_scalers.pkl")
        meta = load_meta(ARTIFACTS_DIR / "fusion_meta.json")
        fs = scalers["feature_scaler"]
        _SCALER_STATS = {
            name: (float(m), float(s))
            for name, m, s in zip(meta["features"], fs.mean_, fs.scale_)
        }
    return _SCALER_STATS


def _to_training_scale(name: str, z: float) -> float:
    """Place a normalised score onto the training column's distribution.

    `z` is a standard-normal-ish score derived from the real measurement. It is
    mapped to mean + z*sd of the synthetic training column so the fusion model
    sees an in-distribution value. Clipped to +/-3 sd so one odd frame cannot
    produce an absurd input.
    """
    mean, sd = training_stats().get(name, (0.0, 1.0))
    return mean + float(np.clip(z, -3.0, 3.0)) * sd


def impute_missing(
    provided: dict[str, float], feature_order: Sequence[str]
) -> tuple[dict[str, float], list[str]]:
    """Fill any absent feature with its training mean.

    Returns the complete row plus the list of names that had to be imputed, so
    the caller can lower confidence and tell the user what was inferred.
    """
    stats = training_stats()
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
        z = (rate - 17.0) / 8.0  # centre on a typical resting 17 blinks/min
        out.features["Eye_Blink_Rate"] = Feature(
            _to_training_scale("Eye_Blink_Rate", z),
            "measured",
            f"{blinks} blink(s) over {duration_s:.1f}s = {rate:.1f}/min",
            calibrated=True,
        )
    else:
        # One frame gives openness, never a rate. Map openness to a plausible
        # rate and say so — a wide-open eye implies an unremarkable blink rate.
        openness = float(np.clip(ears.mean() / 0.30, 0.0, 1.5))
        z = (0.9 - openness) * 1.2
        out.features["Eye_Blink_Rate"] = Feature(
            _to_training_scale("Eye_Blink_Rate", z),
            "static_proxy",
            f"EAR openness {ears.mean():.3f} from a single frame — not a measured rate",
            calibrated=True,
        )

    # ---- Head_Motion_Index ----------------------------------------------
    if multi:
        noses = np.array([a["nose"] for a in analysed])
        disp = float(np.mean(np.linalg.norm(np.diff(noses, axis=0), axis=1)))
        rot = float(
            np.mean([abs(a["yaw"]) + abs(a["pitch"]) + abs(a["roll"]) for a in analysed])
        )
        z = (disp / 6.0 + rot / 30.0) - 1.0
        out.features["Head_Motion_Index"] = Feature(
            _to_training_scale("Head_Motion_Index", z),
            "measured",
            f"nose displacement {disp:.1f}px/frame, mean rotation {rot:.1f}deg",
            calibrated=True,
        )
    else:
        a = analysed[0]
        rot = abs(a["yaw"]) + abs(a["pitch"]) + abs(a["roll"])
        out.features["Head_Motion_Index"] = Feature(
            _to_training_scale("Head_Motion_Index", rot / 30.0 - 1.0),
            "static_proxy",
            f"rotational deviation from frontal {rot:.1f}deg (no motion across frames)",
            calibrated=True,
        )

    # ---- Facial_Emotion_Variance ----------------------------------------
    # Spread of the emotion CNN's softmax: a confident single emotion means low
    # variance, a flat distribution means high variance.
    if emotion_probs is not None and len(emotion_probs) > 1:
        p = np.clip(np.asarray(emotion_probs, dtype=float), 1e-9, 1.0)
        p = p / p.sum()
        entropy = float(-(p * np.log(p)).sum() / math.log(len(p)))  # 0..1
        out.features["Facial_Emotion_Variance"] = Feature(
            _to_training_scale("Facial_Emotion_Variance", (entropy - 0.5) * 2.4),
            "measured",
            f"normalised softmax entropy {entropy:.3f}",
            calibrated=True,
        )
    else:
        # Fall back to blendshape spread when the expert vote is unavailable.
        spread = float(np.std([a["blend"].get("jawOpen", 0.0) for a in analysed])) if multi else 0.0
        out.features["Facial_Emotion_Variance"] = Feature(
            _to_training_scale("Facial_Emotion_Variance", spread * 4 - 1),
            "static_proxy",
            "emotion softmax unavailable; blendshape spread used",
            calibrated=True,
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
        _to_training_scale("Smile_Intensity", (smile - 0.5) * 2.4),
        "measured",
        f"blendshape {smile_bs:.2f}, mouth/face geometry {geo:.2f}"
        + (f", happy p={happy_prob:.2f}" if happy_prob is not None else ""),
        calibrated=True,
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
        _to_training_scale("MFCC_Mean", np.clip(mfcc_mean / 60.0, -3, 3)),
        "measured",
        f"raw librosa MFCC mean {mfcc_mean:.2f} over 13 coefficients",
        calibrated=True,
    )
    out.features["MFCC_Variance"] = Feature(
        _to_training_scale("MFCC_Variance", np.clip((math.log1p(mfcc_var) - 6.5) / 1.5, -3, 3)),
        "measured",
        f"raw librosa MFCC variance {mfcc_var:.1f}",
        calibrated=True,
    )

    # ---- Pitch_Mean ------------------------------------------------------
    try:
        f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
        voiced_f0 = f0[~np.isnan(f0)]
        if voiced_f0.size:
            pitch = float(np.mean(voiced_f0))
            out.features["Pitch_Mean"] = Feature(
                _to_training_scale("Pitch_Mean", (pitch - 165.0) / 45.0),
                "measured",
                f"mean F0 {pitch:.1f} Hz over {voiced_f0.size} voiced frames",
                calibrated=True,
            )
        else:
            out.notes.append("No voiced frames found — Pitch_Mean will be imputed.")
    except Exception as exc:  # noqa: BLE001
        out.notes.append(f"Pitch estimation failed ({type(exc).__name__}) — will impute.")

    # ---- Speech_Rate -----------------------------------------------------
    # Syllable-nucleus proxy: onset peaks per second, ~1.4 syllables per word.
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=False)
    syll_per_s = len(onsets) / max(duration, 1e-3)
    words_per_s = syll_per_s / 1.4
    out.features["Speech_Rate"] = Feature(
        _to_training_scale("Speech_Rate", (words_per_s - 2.5) / 1.0),
        "measured",
        f"{len(onsets)} onsets over {duration:.1f}s = {words_per_s:.2f} words/s (proxy)",
        calibrated=True,
    )

    out.notes.append(f"{duration:.1f}s of audio analysed at {sr} Hz")
    return out
