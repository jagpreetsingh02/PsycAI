// Step 1 — the two self-reported features, as 1-5 sliders.

import InfoButton from '../InfoButton'

const SLIDERS = [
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

export default function Step1SelfReport({ values, onChange }) {
  return (
    <div className="space-y-6">
      {SLIDERS.map((s) => {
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
