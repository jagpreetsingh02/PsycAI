// The 18-feature input, grouped by modality.
//
// Not in the UX spec, but ResultsPage needs data from somewhere. Prefilled with
// the training-set means so the demo path is one click.

import { useState } from 'react'
import { EXAMPLE_ROW, FEATURE_GROUPS, MODALITY_COLOR, MODALITY_EMOJI } from '../lib/constants'

export default function AssessmentForm({ groups, onSubmit, loading, error }) {
  const [values, setValues] = useState(EXAMPLE_ROW)
  const active = groups ?? FEATURE_GROUPS

  const set = (k, v) => setValues((prev) => ({ ...prev, [k]: v }))

  const submit = (e) => {
    e.preventDefault()
    const numeric = Object.fromEntries(
      Object.entries(values).map(([k, v]) => [k, Number(v)]),
    )
    onSubmit(numeric)
  }

  return (
    <section className="relative z-10 mx-auto max-w-[1000px] px-6 pt-8 pb-24 sm:px-10">
      <div className="mb-10 max-w-[560px]">
        <span className="psyc-eyebrow">Assessment</span>
        <h1 className="mt-2 font-display text-[40px] leading-[1.05] tracking-[-1.2px]">
          Eighteen signals, four modalities.
        </h1>
        <p className="mt-4 text-[15px] leading-[1.65] text-muted">
          Prefilled with the training-set means so you can run a screening
          immediately. Adjust any value to see how the assessment responds.
        </p>
      </div>

      <form onSubmit={submit}>
        <div className="grid gap-5 sm:grid-cols-2">
          {Object.entries(active).map(([group, cols]) => (
            <div key={group} className="psyc-card p-5">
              <div className="mb-4 flex items-center gap-2.5 border-b border-line-2 pb-3">
                <span className="text-base leading-none">{MODALITY_EMOJI[group]}</span>
                <span className="text-sm font-medium capitalize">{group}</span>
                <span
                  className="ml-auto h-1.5 w-1.5 rounded-full"
                  style={{ background: MODALITY_COLOR[group] }}
                />
              </div>
              <div className="space-y-2.5">
                {cols.map((f) => (
                  <label key={f} className="flex items-center justify-between gap-3">
                    <span className="truncate font-mono text-[11px] text-muted">{f}</span>
                    <input
                      type="number"
                      step="any"
                      required
                      value={values[f] ?? ''}
                      onChange={(e) => set(f, e.target.value)}
                      className="w-24 shrink-0 rounded-lg border border-line bg-surface-2 px-2.5 py-1.5 text-right font-mono text-[12px] text-ink transition outline-none focus:border-navy"
                    />
                  </label>
                ))}
              </div>
            </div>
          ))}
        </div>

        {error && (
          <p className="mt-6 rounded-xl border border-dashed border-line-3 bg-surface-2 px-4 py-3 font-mono text-[11.5px] text-muted">
            {error}
          </p>
        )}

        <div className="mt-8 flex flex-wrap items-center gap-3.5">
          <button
            type="submit"
            disabled={loading}
            className="cursor-pointer rounded-full bg-navy px-[34px] py-[15px] text-[15px] font-medium text-white transition hover:scale-[1.03] hover:bg-navy-dark disabled:cursor-wait disabled:opacity-60"
            style={{ boxShadow: '0 14px 28px -16px rgba(23,26,34,0.6)' }}
          >
            {loading ? 'Analysing…' : 'Run screening'}
          </button>
          <button
            type="button"
            onClick={() => setValues(EXAMPLE_ROW)}
            className="cursor-pointer rounded-full border border-line-3 bg-white/70 px-7 py-[14px] text-[15px] transition hover:border-navy hover:bg-white"
          >
            Reset to example
          </button>
          <span className="font-mono text-[11px] text-faint">
            AI screening support — not a clinical diagnosis.
          </span>
        </div>
      </form>
    </section>
  )
}
