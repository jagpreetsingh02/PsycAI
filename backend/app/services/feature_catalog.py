"""Human-readable metadata for the 18 numerical features.

This is **display copy only** — a plain-language label, a unit, and one line on
what the marker actually measures. It is deliberately *not* a model parameter:
nothing here is loaded by a model, and the authoritative feature list, ordering
and modality grouping live in FEATURE_GROUPS below (see
CLAUDE.md "Conventions"). `describe()` validates every name against the loaded
meta so this file can never silently disagree with the artifacts.

The catalogue exists so the Groq tooltip/summary prompts are grounded in real
descriptions of each marker rather than the model guessing from a column name.
"""

from __future__ import annotations

from typing import Any

# name -> (label, unit, what it measures)
CATALOG: dict[str, tuple[str, str, str]] = {
    # behavioral
    "Sleep_Quality": (
        "Sleep quality",
        "1-5",
        "Self-reported rating of how well you have slept over the past two weeks.",
    ),
    "Social_Engagement": (
        "Social engagement",
        "1-5",
        "Self-reported rating of how much time you have spent around other people.",
    ),
    "Daily_App_Usage_Min": (
        "Daily app usage",
        "minutes",
        "Total minutes of phone or app activity in a day.",
    ),
    "Typing_Speed_WPM": (
        "Typing speed",
        "words per minute",
        "Typing rate measured live in the app; psychomotor slowing tends to lower it.",
    ),
    "Session_Frequency": (
        "Session frequency",
        "sessions per day",
        "How many separate times a day the device is picked up and used.",
    ),
    "Idle_Time_Min": (
        "Idle time",
        "minutes",
        "Minutes the device is on but unused — a rough proxy for disengagement.",
    ),
    # facial
    "Facial_Emotion_Variance": (
        "Facial expression variability",
        "0-1",
        "How much facial expression changes across frames; a flat face scores low.",
    ),
    "Eye_Blink_Rate": (
        "Blink rate",
        "blinks per minute",
        "Blinks per minute, measured from eye-aspect-ratio dips across a video burst.",
    ),
    "Smile_Intensity": (
        "Smile intensity",
        "0-1",
        "How pronounced the smile shape is, from the width and lift of the mouth landmarks.",
    ),
    "Head_Motion_Index": (
        "Head motion",
        "0-1",
        "How much the head shifts between frames; stillness and restlessness both matter.",
    ),
    # acoustic
    "MFCC_Mean": (
        "Average voice timbre",
        "MFCC units",
        "Mean Mel-Frequency Cepstral Coefficient — a compact summary of vocal tone colour.",
    ),
    "MFCC_Variance": (
        "Voice timbre variability",
        "MFCC units",
        "How much vocal tone colour changes while speaking; a monotone voice scores low.",
    ),
    "Pitch_Mean": (
        "Average pitch",
        "Hz",
        "Average fundamental frequency of the voice over the recorded clip.",
    ),
    "Speech_Rate": (
        "Speech rate",
        "syllables per second",
        "How quickly speech is produced, estimated from the energy envelope.",
    ),
    # physiological
    "Heart_Rate_BPM": (
        "Resting heart rate",
        "bpm",
        "Beats per minute at rest, from a wearable.",
    ),
    "HRV_Index": (
        "Heart rate variability",
        "index",
        "Beat-to-beat variation in heart rhythm; higher usually means better recovery.",
    ),
    "Skin_Temperature": (
        "Skin temperature",
        "degrees C",
        "Peripheral skin temperature from a wearable sensor.",
    ),
    "GSR_Level": (
        "Skin conductance",
        "microsiemens",
        "Galvanic skin response — sweat-gland activity, which rises with arousal.",
    ),
}


def known_features() -> list[str]:
    """Every feature this catalogue can describe."""
    return list(CATALOG)


# Modality grouping. No longer a model parameter — just how the UI groups the
# 18 contextual markers.
FEATURE_GROUPS: dict[str, list[str]] = {
    "behavioral": [
        "Sleep_Quality", "Social_Engagement", "Daily_App_Usage_Min",
        "Typing_Speed_WPM", "Session_Frequency", "Idle_Time_Min",
    ],
    "facial": [
        "Facial_Emotion_Variance", "Eye_Blink_Rate", "Smile_Intensity",
        "Head_Motion_Index",
    ],
    "acoustic": ["MFCC_Mean", "MFCC_Variance", "Pitch_Mean", "Speech_Rate"],
    "physiological": ["Heart_Rate_BPM", "HRV_Index", "Skin_Temperature", "GSR_Level"],
}


def describe(name: str, meta: dict[str, Any] | None = None) -> dict[str, str]:
    """Return `{name, label, unit, measures, modality}` for one feature.

    Raises `KeyError` when the name is not one of the 18. `meta` may supply an
    override `groups` mapping; otherwise FEATURE_GROUPS above is used.
    """
    if name not in CATALOG:
        raise KeyError(name)

    label, unit, measures = CATALOG[name]
    modality = ""
    groups = ((meta or {}).get("groups")) or FEATURE_GROUPS
    for group, columns in groups.items():
        if name in columns:
            modality = group
            break

    return {
        "name": name,
        "label": label,
        "unit": unit,
        "measures": measures,
        "modality": modality,
    }
