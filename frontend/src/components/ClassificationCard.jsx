// STAGE 1 — animated emoji, status, and the probability bars.
// Every class row is an evidence trigger.

import { motion } from 'motion/react'
import { STATUS_COLOR, STATUS_EMOJI, STATUS_PULSE, prettyStatus } from '../lib/constants'
import EvidenceTrigger from './EvidenceTrigger'

export default function ClassificationCard({ payload }) {
  const pa = payload.primary_assessment
  const status = pa.mental_health_status
  const probs = pa.class_probabilities ?? {}
  const order = Object.keys(probs)
  const pulse = STATUS_PULSE[status] ?? 1.2
  const adjusted = pa.confidence_adjusted ?? pa.confidence
  const discounted = pa.confidence_adjusted != null && pa.confidence_adjusted < pa.confidence

  return (
    <div className="flex flex-col items-center justify-center py-12">
      <motion.div
        className="mb-6 text-8xl sm:text-9xl"
        animate={{ scale: [1, 1.1, 1], opacity: [0.82, 1, 0.82] }}
        transition={{ duration: pulse, repeat: Infinity, ease: 'easeInOut' }}
        style={{ filter: `drop-shadow(0 18px 34px ${STATUS_COLOR[status]}40)` }}
      >
        {STATUS_EMOJI[status] ?? '🙂'}
      </motion.div>

      <EvidenceTrigger
        payload={payload}
        title="What drove this status"
        subtitle="Top contributing parameters across all modalities"
      >
        <h1
          className="font-display text-[40px] leading-none tracking-[-1px] sm:text-5xl"
          style={{ color: STATUS_COLOR[status] ?? 'var(--color-ink)' }}
        >
          {prettyStatus(status)}
        </h1>
      </EvidenceTrigger>

      <p className="mt-3 font-mono text-[11.5px] tracking-[0.08em] text-muted">
        {(adjusted * 100).toFixed(0)}% CONFIDENCE
        {discounted && (
          <span className="ml-2 text-faint">
            (from {(pa.confidence * 100).toFixed(0)}% — modalities missing)
          </span>
        )}
      </p>

      <div className="mt-8 w-full max-w-md space-y-2">
        {order.map((cls) => (
          <EvidenceTrigger
            key={cls}
            payload={payload}
            title={`${prettyStatus(cls)} — ${((probs[cls] ?? 0) * 100).toFixed(1)}%`}
            subtitle="Parameters weighted toward this class"
          >
            <span className="flex w-full items-center gap-2">
              <span className="h-8 flex-1 overflow-hidden rounded-md bg-line-2">
                <motion.span
                  className="block h-full rounded-md"
                  initial={{ width: 0 }}
                  animate={{ width: `${(probs[cls] ?? 0) * 100}%` }}
                  transition={{ duration: 0.9, ease: 'easeOut' }}
                  style={{ background: STATUS_COLOR[cls] }}
                />
              </span>
              <span className="w-9 shrink-0 text-right font-mono text-xs text-muted">
                {((probs[cls] ?? 0) * 100).toFixed(0)}%
              </span>
            </span>
          </EvidenceTrigger>
        ))}
      </div>
    </div>
  )
}
