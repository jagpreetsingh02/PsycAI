// The guide's read of the finished assessment, from /api/report-summary.
//
// Distinct from ReportModal, which shows the clinician-facing /report narrative.
// This one is addressed to the person who just took the screening and is tone-
// matched to the severity of their result by the persona on the server.
//
// It sends only what the summary needs: the classification, the scores, the gate
// split, and the eight most influential parameters with their provenance. If
// Groq is unavailable (503) the section states that plainly instead of vanishing
// — the rest of the results page is unaffected.

import { useEffect, useState } from 'react'
import { motion } from 'motion/react'
import { fetchReportSummary } from '../api/client'
import { STATUS_COLOR, prettyStatus } from '../lib/constants'

// The two failure modes worth wording ourselves. 503 = no GROQ_API_KEY on the
// server, 429 = the per-IP window is exhausted.
const SUMMARY_ERRORS = {
  503: 'Your guide’s written summary needs a GROQ_API_KEY on the server. Every number below is unaffected.',
  429: 'Too many summary requests just now — try again in a minute.',
}

/** Reshape the /assess payload into the summary request body. */
function buildRequest(payload) {
  const pa = payload.primary_assessment ?? {}
  const ev = payload.evidence_streams ?? {}
  const provenance = payload.feature_provenance ?? {}

  const parameters = (payload.explainability?.shap ?? [])
    .slice(0, 8)
    .map((s) => ({
      name: s.feature,
      value: provenance[s.feature]?.value ?? s.input ?? 0,
      shap: s.value,
      source: provenance[s.feature]?.source ?? null,
    }))

  return {
    assessment: {
      mental_health_status: pa.mental_health_status,
      class_probabilities: pa.class_probabilities ?? {},
      severity_scores: pa.severity_scores ?? {},
      confidence: pa.confidence_adjusted ?? pa.confidence ?? null,
    },
    evidence: {
      modality_weights: ev.modality_weights ?? {},
      coverage: ev.coverage ?? null,
    },
    parameters,
  }
}

export default function NarrativeSummary({ payload }) {
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    // Nothing to summarise — resolve the spinner rather than leaving it running.
    if (!payload?.primary_assessment) {
      setLoading(false)
      return
    }
    let live = true

    setLoading(true)
    fetchReportSummary(buildRequest(payload))
      .then((res) => live && setSummary(res))
      .catch((err) => {
        if (!live) return
        setError(
          SUMMARY_ERRORS[err.status] ??
            err.message ??
            'The summary could not be generated.',
        )
      })
      .finally(() => live && setLoading(false))

    return () => {
      live = false
    }
  }, [payload])

  const status = payload?.primary_assessment?.mental_health_status
  const accent = STATUS_COLOR[status] ?? 'var(--color-navy)'

  return (
    <motion.section
      className="border-t border-line-2 py-10"
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6, delay: 0.15 }}
    >
      <div className="mb-5 flex flex-wrap items-baseline justify-between gap-3">
        <h2 className="font-display text-[26px] tracking-[-0.5px] text-slate-900">
          What this means
        </h2>
        <span className="psyc-eyebrow shrink-0">
          Written for you, not for a chart
        </span>
      </div>

      <div
        className="rounded-2xl border border-line bg-white p-6"
        style={{ borderLeft: `3px solid ${accent}` }}
      >
        {loading && (
          <div className="flex items-center gap-2.5 py-2">
            <span className="psyc-breathe h-1.5 w-1.5 rounded-full bg-amber" />
            <span className="font-mono text-[11.5px] tracking-[0.08em] text-slate-600">
              Your guide is reading your results…
            </span>
          </div>
        )}

        {error && !loading && (
          <p className="text-[13px] leading-relaxed text-slate-700">{error}</p>
        )}

        {summary && !loading && (
          <>
            <p className="text-[15.5px] leading-[1.75] text-slate-900">
              {summary.narrative}
            </p>

            {summary.key_findings?.length > 0 && (
              <ul className="mt-5 space-y-2.5 border-t border-line-2 pt-5">
                {summary.key_findings.map((f) => (
                  <li key={f} className="flex gap-3 text-[13.5px] leading-relaxed text-slate-700">
                    <span
                      className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ background: accent }}
                    />
                    {f}
                  </li>
                ))}
              </ul>
            )}

            {summary.recommendation && (
              <p className="mt-5 rounded-xl bg-canvas px-4 py-3.5 text-[13.5px] leading-relaxed text-slate-900">
                <span className="psyc-eyebrow mb-1 block">Next step</span>
                {summary.recommendation}
              </p>
            )}

            <p className="mt-5 border-t border-line-2 pt-4 font-mono text-[10px] leading-relaxed text-slate-500">
              Generated by your guide from the {prettyStatus(status)} classification and
              the parameters below. {summary.disclaimer}
            </p>
          </>
        )}
      </div>
    </motion.section>
  )
}
