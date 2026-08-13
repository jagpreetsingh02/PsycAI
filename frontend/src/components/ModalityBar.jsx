// STAGE 3a — gate weights, each bar an evidence trigger scoped to its modality.
// A modality that was skipped is marked, so the bar is never read as evidence
// that wasn't collected.

import { motion } from 'motion/react'
import { MODALITY_COLOR, MODALITY_EMOJI, prettyModality } from '../lib/constants'
import EvidenceTrigger from './EvidenceTrigger'

export default function ModalityBar({ payload }) {
  const ev = payload.evidence_streams ?? {}
  const weights = ev.modality_weights ?? {}
  const present = ev.modalities_present ?? {}
  const entries = Object.entries(weights).sort((a, b) => b[1] - a[1])
  if (!entries.length) return null

  return (
    <div className="py-8">
      <div className="mb-4 flex items-baseline justify-between gap-3">
        <p className="psyc-eyebrow">Modality contribution</p>
        <p className="font-mono text-[10px] text-faint">
          {payload.corroboration_note ?? ''}
        </p>
      </div>

      <div className="space-y-2.5">
        {entries.map(([mod, w], i) => {
          const provided = present[mod] !== false
          return (
            <EvidenceTrigger
              key={mod}
              payload={payload}
              modality={mod}
              title={`${prettyModality(mod)} — ${(w * 100).toFixed(1)}% of the weighting`}
              subtitle={
                mod === 'behavioral_physiological'
                  ? 'The threshold classifier — the only stream that sets the status'
                  : 'Expert vote, weighted by its own confidence'
              }
            >
              <motion.span
                className="flex w-full items-center gap-3"
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.1 * i, duration: 0.5 }}
              >
                <span className="text-lg leading-none">{MODALITY_EMOJI[mod] ?? '•'}</span>
                <span className="w-32 shrink-0 text-left text-[13px] text-muted capitalize">
                  {prettyModality(mod)}
                </span>
                <span className="h-3 flex-1 overflow-hidden rounded-full bg-line-2">
                  <motion.span
                    className="block h-full rounded-full"
                    initial={{ width: 0 }}
                    animate={{ width: `${w * 100}%` }}
                    transition={{ duration: 1, delay: 0.1 * i, ease: 'easeOut' }}
                    style={{
                      background: MODALITY_COLOR[mod] ?? 'var(--color-navy)',
                      opacity: provided ? 1 : 0.35,
                    }}
                  />
                </span>
                <span className="w-10 shrink-0 text-right font-mono text-xs text-muted">
                  {(w * 100).toFixed(0)}%
                </span>
              </motion.span>
            </EvidenceTrigger>
          )
        })}
      </div>
    </div>
  )
}
