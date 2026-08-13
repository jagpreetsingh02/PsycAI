// Step 1 — the three severity scores, plus the two self-reported context sliders.
//
// The D/A/S scores are the primary input: the classification is a DASS-style
// threshold on their sum, so these three sliders are what actually determine
// the result. Sleep and social contact are recorded as context only.

import InfoButton from '../InfoButton'
import { SEVERITY } from '../../lib/constants'

const CONTEXT_SLIDERS = [
  {
    key: 'Sleep_Quality',
    label: 'Sleep quality',
    hint: 'Over the past two weeks',
    low: 'Very poor',
    high: 'Very good',
  },
  {
    key: 'Social_Engagement',
    label: 'Social engagement',
    hint: 'Time with other people',
    low: 'Withdrawn',
    high: 'Very active',
  },
]

const SEVERITY_HINT = {
  Depression_Score: 'Low mood, loss of interest, hopelessness',
  Anxiety_Score: 'Worry, restlessness, physical tension',
  Stress_Score: 'Pressure, irritability, difficulty unwinding',
}

export default function Step1SelfReport({ values, scores, onChange, onScoreChange }) {
  const composite = SEVERITY.reduce((sum, s) => sum + (scores[s.key] ?? 0), 0)
  const compositeMax = SEVERITY.reduce((sum, s) => sum + s.max, 0)

  return (
    <div className="space-y-6">
      <div className="psyc-card p-5">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2 border-b border-line-2 pb-3">
          <span className="text-[15px] font-medium text-slate-900">Severity scores</span>
          <span className="font-mono text-[11px] text-slate-500">
            composite {composite.toFixed(0)} / {compositeMax}
          </span>
        </div>

        <div className="space-y-5">
          {SEVERITY.map((s) => {
            const v = scores[s.key] ?? 0
            return (
              <div key={s.key}>
                <div className="mb-1 flex items-center justify-between gap-3">
                  <span className="flex items-center gap-2">
                    <label htmlFor={s.key} className="text-[14px] font-medium text-slate-900">
                      {s.label}
                    </label>
                    <InfoButton feature={s.key} value={v} align="left" />
                  </span>
                  <span className="font-mono text-[15px]" style={{ color: s.color }}>
                    {v} <span className="text-[11px] text-faint">/ {s.max}</span>
                  </span>
                </div>
                <p className="mb-2 font-mono text-[10.5px] text-slate-500">
                  {SEVERITY_HINT[s.key]}
                </p>
                <input
                  id={s.key}
                  type="range"
                  min="0"
                  max={s.max}
                  step="1"
                  value={v}
                  onChange={(e) => onScoreChange(s.key, Number(e.target.value))}
                  className="psyc-range w-full"
                  style={{ accentColor: s.color }}
                />
                <div className="mt-1 flex justify-between font-mono text-[10px] text-faint">
                  <span>None</span>
                  <span>Severe</span>
                </div>
              </div>
            )
          })}
        </div>

        <p className="mt-4 border-t border-line-2 pt-3 font-mono text-[10.5px] leading-relaxed text-faint">
          These three drive the classification: their sum is scored against
          clinical cut-offs, the way a DASS questionnaire is. Everything else you
          provide is recorded as supporting context.
        </p>
      </div>

      {CONTEXT_SLIDERS.map((s) => {
        const v = Number(values[s.key] ?? 3)
        return (
          <div key={s.key} className="psyc-card p-5">
            <div className="mb-1 flex items-center justify-between gap-3">
              <span className="flex items-center gap-2">
                <label htmlFor={s.key} className="text-[15px] font-medium text-slate-900">
                  {s.label}
                </label>
                <InfoButton feature={s.key} value={v} align="left" />
              </span>
              <span className="font-mono text-lg text-navy">{v.toFixed(0)}</span>
            </div>
            <p className="mb-4 font-mono text-[10.5px] text-slate-500">{s.hint}</p>

            <input
              id={s.key}
              type="range"
              min="1"
              max="5"
              step="1"
              value={v}
              onChange={(e) => onChange(s.key, Number(e.target.value))}
              className="psyc-range w-full"
            />
            <div className="mt-2 flex justify-between font-mono text-[10px] text-faint">
              <span>{s.low}</span>
              <span>{s.high}</span>
            </div>
          </div>
        )
      })}

      <p className="font-mono text-[10.5px] leading-relaxed text-faint">
        These two are self-reported and recorded as such — the results page labels
        them so they are never mistaken for measurements.
      </p>
    </div>
  )
}
