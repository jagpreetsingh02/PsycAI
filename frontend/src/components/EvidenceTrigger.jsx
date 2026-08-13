// Makes any verdict metric an interactive evidence trigger.
//
// Given a modality or an explicit feature list, it pulls the exact measured
// parameters out of the /assess payload — value, provenance and SHAP
// contribution — so every number on the results page can be traced. Nothing
// here is hardcoded; it all comes from `feature_provenance` and `explainability`.

import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'

const SOURCE_LABEL = {
  measured: 'measured',
  static_proxy: 'estimated',
  imputed: 'imputed',
  self_reported: 'self-reported',
}
const SOURCE_COLOR = {
  measured: 'var(--color-status-healthy)',
  static_proxy: 'var(--color-status-mild)',
  imputed: 'var(--color-faint)',
  self_reported: 'var(--color-navy)',
}

/** Pick the features backing a metric, ranked by |SHAP|. */
function relevantFeatures(payload, { modality, features, limit = 6 }) {
  const provenance = payload?.feature_provenance ?? {}
  const shap = payload?.explainability?.shap ?? []
  const shapBy = Object.fromEntries(shap.map((s) => [s.feature, s.value]))

  let names = features?.length
    ? features
    : Object.keys(provenance).filter(
        (n) => !modality || provenance[n]?.modality === modality,
      )

  if (!names.length) names = Object.keys(provenance)

  return names
    .map((name) => ({
      name,
      shap: shapBy[name] ?? 0,
      ...(provenance[name] ?? {}),
    }))
    .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap))
    .slice(0, limit)
}

export default function EvidenceTrigger({
  payload,
  modality,
  features,
  title,
  subtitle,
  children,
  align = 'center',
}) {
  const [open, setOpen] = useState(false)
  const ref = useRef(null)

  useEffect(() => {
    if (!open) return
    const onDown = (e) => {
      if (ref.current && !ref.current.contains(e.target)) setOpen(false)
    }
    const onKey = (e) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const rows = relevantFeatures(payload, { modality, features })
  // The classification is a threshold on the D+A+S composite, so there is no
  // per-feature attribution. Rendering "+0.000" bars would imply a computed
  // zero contribution rather than "not applicable", so drop them entirely.
  const hasShap = rows.some((r) => r.shap !== 0)
  const maxShap = Math.max(...rows.map((r) => Math.abs(r.shap)), 1e-6)

  return (
    <span className="relative inline-block" ref={ref}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        onMouseEnter={() => setOpen(true)}
        className="group cursor-pointer text-left"
        aria-expanded={open}
      >
        {children}
        <span
          className="mx-auto mt-1 block h-px w-full origin-center scale-x-0 transition-transform duration-200 group-hover:scale-x-100"
          style={{ background: 'var(--color-line-3)' }}
        />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: 6, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 6, scale: 0.97 }}
            transition={{ duration: 0.16 }}
            className="absolute z-40 mt-2 w-[300px] rounded-2xl border border-line bg-surface p-4 text-left"
            style={{
              boxShadow: '0 30px 60px -40px rgba(23,26,34,0.7)',
              left: align === 'center' ? '50%' : align === 'right' ? 'auto' : 0,
              right: align === 'right' ? 0 : 'auto',
              transform: align === 'center' ? 'translateX(-50%)' : 'none',
            }}
          >
            <p className="psyc-eyebrow">{title}</p>
            {subtitle && (
              <p className="mt-1 font-mono text-[10.5px] leading-relaxed text-faint">{subtitle}</p>
            )}

            <div className="mt-3 space-y-2.5">
              {rows.map((r) => (
                <div key={r.name}>
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="truncate font-mono text-[10.5px] text-muted">{r.name}</span>
                    <span className="shrink-0 font-mono text-[11px] text-ink">{r.value}</span>
                  </div>
                  <div className="mt-1 flex items-center gap-2">
                    {hasShap && (
                      <>
                        {/* signed SHAP: navy pushes toward the class, amber away */}
                        <span className="h-1 flex-1 overflow-hidden rounded-full bg-line-2">
                          <span
                            className="block h-full rounded-full"
                            style={{
                              width: `${(Math.abs(r.shap) / maxShap) * 100}%`,
                              background:
                                r.shap >= 0 ? 'var(--color-navy)' : 'var(--color-amber)',
                            }}
                          />
                        </span>
                        <span className="w-11 text-right font-mono text-[9.5px] text-faint">
                          {r.shap >= 0 ? '+' : ''}
                          {r.shap.toFixed(3)}
                        </span>
                      </>
                    )}
                    {r.unit && (
                      <span className="font-mono text-[9px] text-faint">{r.unit}</span>
                    )}
                    <span
                      className="ml-auto font-mono text-[9px] tracking-[0.04em]"
                      style={{ color: SOURCE_COLOR[r.source] ?? 'var(--color-faint)' }}
                    >
                      {SOURCE_LABEL[r.source] ?? r.source}
                    </span>
                  </div>
                </div>
              ))}
            </div>

            <p className="mt-3 border-t border-line-2 pt-2.5 font-mono text-[9.5px] leading-relaxed text-faint">
              {hasShap
                ? 'Bars are SHAP contributions from the gradient-boosting baseline. Longer means more influence on this result.'
                : 'Contextual markers, recorded alongside the assessment. The status comes from a threshold on the D+A+S composite, so these carry no attribution weight.'}
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </span>
  )
}
