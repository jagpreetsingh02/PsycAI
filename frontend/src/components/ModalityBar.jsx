// STAGE 3a — per-modality gate weights, the fusion model's own explanation.

import { motion } from 'motion/react'
import { MODALITY_COLOR, MODALITY_EMOJI } from '../lib/constants'

export default function ModalityBar({ weights = {} }) {
  const entries = Object.entries(weights).sort((a, b) => b[1] - a[1])
  if (!entries.length) return null

  return (
    <div className="py-8">
      <p className="psyc-eyebrow mb-4">Modality contribution</p>
      <div className="space-y-2.5">
        {entries.map(([mod, w], i) => (
          <motion.div
            key={mod}
            className="flex items-center gap-3"
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.1 * i, duration: 0.5 }}
          >
            <span className="text-lg leading-none">{MODALITY_EMOJI[mod] ?? '•'}</span>
            <span className="w-24 shrink-0 text-[13px] text-muted capitalize">{mod}</span>
            <div className="h-3 flex-1 overflow-hidden rounded-full bg-line-2">
              <motion.div
                className="h-full rounded-full"
                initial={{ width: 0 }}
                animate={{ width: `${w * 100}%` }}
                transition={{ duration: 1, delay: 0.1 * i, ease: 'easeOut' }}
                style={{ background: MODALITY_COLOR[mod] ?? 'var(--color-navy)' }}
              />
            </div>
            <span className="w-10 text-right font-mono text-xs text-muted">
              {(w * 100).toFixed(0)}%
            </span>
          </motion.div>
        ))}
      </div>
    </div>
  )
}
