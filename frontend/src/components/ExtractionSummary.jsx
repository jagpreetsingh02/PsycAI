// Shows what an /extract/* call actually recovered, with provenance.
//
// `static_proxy` is rendered as "estimated" in amber so a proxy can never be
// read as a measurement.

import { motion } from 'motion/react'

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

export default function ExtractionSummary({ result, kind }) {
  const features = result?.features ?? {}
  const expert = result?.expert
  const names = Object.keys(features)
  if (!names.length) return null

  return (
    <motion.div
      className="psyc-card p-5"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
    >
      <div className="mb-3 flex items-center justify-between gap-3 border-b border-line-2 pb-3">
        <span className="psyc-eyebrow">
          {kind === 'vision' ? 'Facial signals extracted' : 'Acoustic signals extracted'}
        </span>
        <span className="font-mono text-[10px] text-faint">{names.length} / 4</span>
      </div>

      <div className="space-y-2">
        {names.map((name) => {
          const f = features[name]
          return (
            <div key={name} className="flex items-baseline justify-between gap-3">
              <span className="truncate font-mono text-[11px] text-muted">{name}</span>
              <span className="flex shrink-0 items-baseline gap-2">
                <span className="font-mono text-[12px] text-ink">
                  {f.value}
                  {f.unit && <span className="ml-1 text-[9.5px] text-faint">{f.unit}</span>}
                </span>
                <span
                  className="rounded-full px-2 py-0.5 font-mono text-[9.5px] tracking-[0.06em] uppercase"
                  style={{
                    color: SOURCE_COLOR[f.source],
                    border: `1px solid ${SOURCE_COLOR[f.source]}`,
                  }}
                >
                  {SOURCE_LABEL[f.source] ?? f.source}
                </span>
              </span>
            </div>
          )
        })}
      </div>

      {expert && !expert.error && (
        <p className="mt-3 border-t border-line-2 pt-3 font-mono text-[10.5px] leading-relaxed text-muted">
          {kind === 'vision' ? 'Face' : 'Speech'} expert:{' '}
          <span className="text-ink">{expert.emotion}</span> →{' '}
          <span className="text-ink">{String(expert.stress_level).replace(/_/g, ' ')}</span>{' '}
          ({(expert.confidence * 100).toFixed(0)}%)
        </p>
      )}

      {result.notes?.length > 0 && (
        <p className="mt-2 font-mono text-[10px] leading-relaxed text-faint">
          {result.notes.join(' · ')}
        </p>
      )}
    </motion.div>
  )
}
