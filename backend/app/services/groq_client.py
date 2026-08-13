"""Groq-backed clinician-style narrative for `POST /report`.

Turns an assembled evidence bundle into a short written summary for a
healthcare provider. Two rules shape everything here:

* The narrative is **screening decision-support**, never a diagnosis. The
  system prompt forbids diagnostic phrasing, and `config.DISCLAIMER` is
  attached to every response regardless of what the model returns.
* The model's evidence is quantitatively weak (see backend/README.md), so the
  prompt is told to describe the screen's output rather than assert a clinical
  state, and to reflect low confidence when confidence is low.
"""

from __future__ import annotations

import re
from typing import Any

from ..config import DISCLAIMER, GROQ_API_KEY, GROQ_MODEL, SEVERITY_MAX


class GroqUnavailable(RuntimeError):
    """No API key configured, or the Groq call failed."""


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
    if not GROQ_API_KEY:
        raise GroqUnavailable(
            "GROQ_API_KEY is not set. Copy backend/.env.example to "
            "backend/.env and add a key to enable /report."
        )

    try:
        from groq import Groq
    except ImportError as exc:  # pragma: no cover
        raise GroqUnavailable(f"groq package not installed: {exc}") from exc

    client = Groq(api_key=GROQ_API_KEY)
    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(assessment, evidence)},
            ],
            max_tokens=400,
            temperature=0.3,
        )
        text = completion.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller as 503
        raise GroqUnavailable(f"Groq request failed: {type(exc).__name__}: {exc}") from exc

    parsed = parse_response(text)
    # The disclaimer is ours, not the model's — never let it be generated away.
    parsed["disclaimer"] = DISCLAIMER
    parsed["model"] = GROQ_MODEL
    return parsed
