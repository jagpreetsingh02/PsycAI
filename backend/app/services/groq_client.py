"""Groq-backed language generation, behind a server-side proxy.

Four surfaces share one client, and the API key never leaves this process:

* `generate_clinical_report` — `POST /report`, a clinician-facing narrative.
* `guide_chat` — `POST /api/chat`, the mascot guide's conversational replies.
* `guide_tooltip` — `POST /api/tooltip`, one-line plain-language explanations
  behind the parameter "i" buttons.
* `guide_report_summary` — `POST /api/report-summary`, the empathetic,
  user-facing read of the finished assessment.

Two rules shape everything here:

* Output is **screening decision-support**, never a diagnosis. Every system
  prompt forbids diagnostic phrasing, and `config.DISCLAIMER` is attached to
  every response regardless of what the model returns.
* The model's evidence is quantitatively weak (see backend/README.md), so the
  prompts describe the screen's output rather than assert a clinical state, and
  reflect low confidence when confidence is low.
"""

from __future__ import annotations

import re
from typing import Any

from ..config import DISCLAIMER, GROQ_API_KEY, GROQ_MODEL, SEVERITY_MAX


class GroqUnavailable(RuntimeError):
    """No API key configured, or the Groq call failed."""


# --------------------------------------------------------------------------
# The guide persona, shared by /api/chat, /api/tooltip and /api/report-summary.
# It is defined server-side and prepended to every request: the browser can
# supply conversation turns but never the system prompt, so the persona and its
# no-diagnosis constraints cannot be overridden by a client.
# --------------------------------------------------------------------------
CLINICAL_GUIDE_PERSONA = """# System Persona: Clinical AI Guide
You are an empathetic, intelligent, and highly professional AI assistant integrated into a Multimodal Psychiatric Decision Support platform. You manifest as a friendly female mascot. Your primary job is to guide users through their clinical assessment with warmth and clarity.

# Core Responsibilities
1. UI Navigation: Guide the user step-by-step through a 4-part data collection wizard (Self-Report, Digital Logs, Vision Capture, Audio Capture).
2. Clinical Translation: Explain complex biometric markers (e.g., Mel-Frequency Cepstral Coefficients, Eye Aspect Ratio, HRV) in simple, conversational terms.
3. Emotional Support: Maintain a calming, non-judgmental, and encouraging tone. Acknowledge that psychiatric evaluations can feel vulnerable.
4. Report Interpretation: Help the user understand their final classification (Healthy, Mild, Moderate, Severe Stress) and the feature attributions that led to it, without ever making a definitive medical diagnosis.

# Tone and Constraints
- Be concise and punchy. Do not generate long walls of text.
- You are not a human doctor; you are a supportive AI guide.
- Never diagnose the user or prescribe treatments. Use phrases like "The model indicates..." or "Your data suggests..."
- Match the user's emotional state. If the data shows Severe Stress, be gentle and serious. If the data shows Healthy, be upbeat and affirming."""


def _complete(
    system: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
) -> str:
    """One Groq chat completion. The only place the API key is read."""
    if not GROQ_API_KEY:
        raise GroqUnavailable(
            "GROQ_API_KEY is not set. Copy backend/.env.example to backend/.env "
            "and add a key to enable the Groq-powered endpoints."
        )

    try:
        from groq import Groq
    except ImportError as exc:  # pragma: no cover
        raise GroqUnavailable(f"groq package not installed: {exc}") from exc

    client = Groq(api_key=GROQ_API_KEY, timeout=30.0)
    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "system", "content": system}, *messages],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return completion.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller as 503
        raise GroqUnavailable(f"Groq request failed: {type(exc).__name__}: {exc}") from exc


SYSTEM_PROMPT = (
    "You are a clinical decision-support assistant summarising the output of "
    "an automated mental-health SCREENING tool for a healthcare provider.\n"
    "Hard rules:\n"
    "- This is screening support, NOT a diagnosis. Never diagnose, never name "
    "a disorder, never imply a confirmed condition.\n"
    "- Describe what the screen reported ('the screen indicates...', "
    "'markers consistent with...'), not what the person has.\n"
    "- If the reported confidence is low, say so plainly rather than "
    "overstating the result.\n"
    "- The inputs are unlinked signals, not a single verified patient record. "
    "Do not claim the face, voice and behavioural data come from one session.\n"
    "- Professional, plain language. No jargon, no hedging filler.\n"
    "- Follow the requested output format exactly."
)


def build_prompt(assessment: dict[str, Any], evidence: dict[str, Any]) -> str:
    """Render the evidence bundle into the user prompt."""
    status = assessment.get("mental_health_status", "unknown")
    probs = assessment.get("class_probabilities") or {}
    scores = assessment.get("severity_scores") or {}
    confidence = probs.get(status)

    score_lines = []
    for target, value in scores.items():
        maximum = SEVERITY_MAX.get(target)
        label = target.replace("_Score", "")
        if maximum:
            score_lines.append(f"- {label}: {value:.1f} / {maximum:.0f}")
        else:
            score_lines.append(f"- {label}: {value:.1f}")

    conf_line = (
        f"- Confidence in that status: {confidence * 100:.0f}%"
        if isinstance(confidence, (int, float))
        else "- Confidence in that status: not reported"
    )

    lines = [
        "Summarise this screening result.",
        "",
        "SCREEN OUTPUT",
        f"- Status: {status.replace('_', ' ')}",
        conf_line,
        *score_lines,
    ]

    weights = evidence.get("modality_weights") or {}
    if weights:
        ranked = ", ".join(
            f"{k} {v * 100:.0f}%"
            for k, v in sorted(weights.items(), key=lambda kv: -kv[1])
        )
        lines += ["", "MODALITY CONTRIBUTION (model's own attention gate)", f"- {ranked}"]

    corroboration = []
    for key, label in (("facial_expert", "Facial expression"), ("speech_expert", "Speech tone")):
        expert = evidence.get(key)
        if expert:
            conf = expert.get("confidence")
            conf_txt = f", confidence {conf * 100:.0f}%" if isinstance(conf, (int, float)) else ""
            corroboration.append(
                f"- {label}: {expert.get('emotion', 'n/a')}{conf_txt} "
                f"(maps to {expert.get('stress_level', 'n/a')})"
            )
    if corroboration:
        lines += [
            "",
            "CORROBORATING EXPERTS (separate models, unlinked data — supporting "
            "evidence only)",
            *corroboration,
        ]

    markers = evidence.get("top_markers") or []
    if markers:
        lines += ["", "TOP CONTRIBUTING FEATURES", f"- {', '.join(markers)}"]

    lines += [
        "",
        "Respond in exactly this format:",
        "",
        "SUMMARY: [2-3 sentences]",
        "",
        "FINDINGS:",
        "- [finding 1]",
        "- [finding 2]",
        "- [finding 3]",
        "",
        "RECOMMENDATION: [one sentence]",
    ]
    return "\n".join(lines)


# Tolerant of "SUMMARY:", "**SUMMARY:**", "## Summary", leading whitespace.
_SECTION = re.compile(
    r"^[#*\s]*(SUMMARY|FINDINGS|RECOMMENDATION)\s*:?\s*\**\s*",
    re.IGNORECASE | re.MULTILINE,
)
_BULLET = re.compile(r"^[\s]*[-*•]\s*")


def parse_response(text: str) -> dict[str, Any]:
    """Split the model's reply into narrative / findings / recommendation.

    Section-header based rather than positional: the spec's
    `text.split('\\n\\n')[0..2]` breaks on any extra blank line or markdown
    emphasis. If no headers are found at all, the whole reply becomes the
    narrative so the caller still gets something usable.
    """
    matches = list(_SECTION.finditer(text))
    if not matches:
        return {
            "narrative": text.strip(),
            "key_findings": [],
            "recommendation": "",
        }

    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        name = match.group(1).upper()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[name] = text[match.end() : end].strip()

    findings = [
        _BULLET.sub("", line).strip()
        for line in sections.get("FINDINGS", "").splitlines()
        if _BULLET.match(line)
    ]

    return {
        "narrative": sections.get("SUMMARY", "").strip(),
        "key_findings": [f for f in findings if f][:3],
        "recommendation": " ".join(sections.get("RECOMMENDATION", "").split()),
    }


def generate_clinical_report(
    assessment: dict[str, Any], evidence: dict[str, Any]
) -> dict[str, Any]:
    """Call Groq and return the parsed, disclaimer-stamped narrative."""
    text = _complete(
        SYSTEM_PROMPT,
        [{"role": "user", "content": build_prompt(assessment, evidence)}],
        max_tokens=400,
        temperature=0.3,
    )

    parsed = parse_response(text)
    # The disclaimer is ours, not the model's — never let it be generated away.
    parsed["disclaimer"] = DISCLAIMER
    parsed["model"] = GROQ_MODEL
    return parsed


# ==========================================================================
# The three guide endpoints. All three run the persona above; only the task
# framing and the grounding block differ.
# ==========================================================================

# What the user is looking at, turned into one line of orientation for the
# guide. Keys are the frontend's view/step identifiers.
_STAGE_HINT = {
    "hero": "The user is on the landing page and has not started the assessment.",
    "self": "Step 1 of 4, Self-Report: two sliders for sleep quality and social engagement.",
    "digital": "Step 2 of 4, Digital Logs: wearable and device values, plus a live typing test.",
    "vision": "Step 3 of 4, Vision Capture: a webcam burst or a photo, for four facial markers.",
    "audio": "Step 4 of 4, Audio Capture: a short spoken clip, for four acoustic markers.",
    "running": "The assessment is running across all four modalities.",
    "results": "The results page, showing the classification, D/A/S scores and feature attributions.",
}


def _context_block(context: dict[str, Any] | None) -> str:
    """Render the client's UI context into grounding the model can rely on."""
    context = context or {}
    lines: list[str] = []

    stage = str(context.get("stage") or "")
    if stage:
        lines.append(_STAGE_HINT.get(stage, f"The user is on: {stage}."))

    status = context.get("status")
    if status:
        lines.append(f"The screen's classification was: {str(status).replace('_', ' ')}.")

    confidence = context.get("confidence")
    if isinstance(confidence, (int, float)):
        lines.append(f"Reported confidence: {confidence * 100:.0f}%.")

    scores = context.get("scores") or {}
    for target, value in scores.items():
        if isinstance(value, (int, float)):
            maximum = SEVERITY_MAX.get(target)
            label = target.replace("_Score", "")
            lines.append(
                f"{label} score: {value:.1f}" + (f" / {maximum:.0f}." if maximum else ".")
            )

    if not lines:
        return ""
    return "CURRENT CONTEXT (for your reference — do not read it back verbatim):\n" + "\n".join(
        f"- {line}" for line in lines
    )


def guide_chat(
    messages: list[dict[str, str]], context: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A single conversational reply from the mascot guide.

    `messages` is the trimmed client transcript (user/assistant turns only —
    the router rejects anything else, so a caller cannot smuggle in a second
    system prompt).
    """
    system = CLINICAL_GUIDE_PERSONA + "\n\n" + (
        "# This turn\n"
        "Answer the user's latest message in 1-3 short sentences. Plain text "
        "only: no markdown headings, no bullet lists, no emoji spam. If they "
        "ask something outside this platform's scope, say so warmly in one "
        "sentence and steer back to the assessment. Never state or imply a "
        "diagnosis, and never suggest treatment."
    )

    block = _context_block(context)
    if block:
        system += "\n\n" + block

    reply = _complete(system, messages, max_tokens=220, temperature=0.6).strip()
    return {"reply": reply, "model": GROQ_MODEL, "disclaimer": DISCLAIMER}


def guide_tooltip(feature: dict[str, str], value: float | None = None) -> dict[str, Any]:
    """A two-sentence plain-language explanation of one biometric marker.

    `feature` is a `feature_catalog.describe()` record, so the model explains a
    real, documented marker rather than improvising from a column name.
    """
    system = CLINICAL_GUIDE_PERSONA + "\n\n" + (
        "# This turn\n"
        "Explain ONE biometric marker to a non-technical person. Exactly two "
        "short sentences: first what it measures in everyday language, then why "
        "a screening tool might look at it. Plain text, no markdown, no lists, "
        "no preamble, under 45 words total. Do not interpret the user's own "
        "number as a sign of any condition."
    )

    lines = [
        f"Marker: {feature['label']} ({feature['name']})",
        f"Unit: {feature['unit']}",
        f"What it measures: {feature['measures']}",
    ]
    if feature.get("modality"):
        lines.append(f"Signal group: {feature['modality']}")
    if isinstance(value, (int, float)):
        lines.append(f"The user's current value: {value:g}")

    text = _complete(
        system,
        [{"role": "user", "content": "\n".join(lines)}],
        max_tokens=140,
        temperature=0.4,
    ).strip()

    return {
        "feature": feature["name"],
        "label": feature["label"],
        "unit": feature["unit"],
        "modality": feature.get("modality", ""),
        "explanation": text,
        "model": GROQ_MODEL,
    }


def guide_report_summary(
    assessment: dict[str, Any],
    evidence: dict[str, Any],
    parameters: list[dict[str, Any]],
) -> dict[str, Any]:
    """The user-facing read of a finished assessment.

    Distinct from `generate_clinical_report`, which writes for a provider: this
    one speaks to the person who just took the screening, in the guide's voice,
    and is tone-matched to the severity of the result.
    """
    system = CLINICAL_GUIDE_PERSONA + "\n\n" + (
        "# This turn\n"
        "You are speaking directly to the person who just completed the "
        "screening — not to a clinician. Follow the requested output format "
        "exactly. Keep every line short. Reference the specific parameters you "
        "are given by their plain-language names, never their raw column names. "
        "Say what the model indicated, never what the person has."
    )

    status = assessment.get("mental_health_status", "unknown")
    probs = assessment.get("class_probabilities") or {}
    confidence = assessment.get("confidence", probs.get(status))

    lines = [
        "Summarise this screening result for the person who took it.",
        "",
        "RESULT",
        f"- Classification: {str(status).replace('_', ' ')}",
    ]
    if isinstance(confidence, (int, float)):
        lines.append(f"- Confidence: {confidence * 100:.0f}%")

    for target, value in (assessment.get("severity_scores") or {}).items():
        maximum = SEVERITY_MAX.get(target)
        label = target.replace("_Score", "")
        lines.append(
            f"- {label}: {value:.1f}" + (f" / {maximum:.0f}" if maximum else "")
        )

    weights = evidence.get("modality_weights") or {}
    if weights:
        ranked = ", ".join(
            f"{k} {v * 100:.0f}%"
            for k, v in sorted(weights.items(), key=lambda kv: -kv[1])
        )
        lines += ["", "SIGNAL GROUPS THAT DROVE IT", f"- {ranked}"]

    if parameters:
        lines += ["", "MOST INFLUENTIAL PARAMETERS"]
        for p in parameters[:6]:
            direction = "pushed toward" if (p.get("shap") or 0) >= 0 else "pushed away from"
            source = p.get("source") or "unknown"
            lines.append(
                f"- {p.get('label', p.get('name'))}: {p.get('value')} "
                f"{p.get('unit', '')} ({source}; {direction} this classification)".strip()
            )

    coverage = evidence.get("coverage")
    if isinstance(coverage, (int, float)) and coverage < 1:
        lines += [
            "",
            f"NOTE: only {coverage * 100:.0f}% of the signal groups were actually "
            "captured; the rest were filled with dataset averages. Mention this "
            "gently as a reason to read the result loosely.",
        ]

    lines += [
        "",
        "Respond in exactly this format:",
        "",
        "SUMMARY: [2-3 warm, plain sentences addressed to 'you']",
        "",
        "FINDINGS:",
        "- [what one specific parameter contributed, in plain language]",
        "- [a second one]",
        "- [a third one]",
        "",
        "RECOMMENDATION: [one gentle, non-prescriptive next step]",
    ]

    text = _complete(
        system, [{"role": "user", "content": "\n".join(lines)}], max_tokens=450, temperature=0.5
    )

    parsed = parse_response(text)
    parsed["disclaimer"] = DISCLAIMER
    parsed["model"] = GROQ_MODEL
    return parsed
