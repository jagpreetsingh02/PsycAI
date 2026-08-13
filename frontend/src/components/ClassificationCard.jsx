// STAGE 1 — animated emoji, status, and an unlabelled probability bar chart.

import { motion } from 'motion/react'
import { STATUS_COLOR, STATUS_EMOJI, STATUS_PULSE, prettyStatus } from '../lib/constants'

export default function ClassificationCard({ data, classOrder }) {
  const status = data.predicted_class
  const probs = data.class_probs ?? {}
  const order = classOrder?.length ? classOrder : Object.keys(probs)
  const pulse = STATUS_PULSE[status] ?? 1.2

  return (
    <div className="flex flex-col items-center justify-center py-12">
      <motion.div
        className="mb-6 text-8xl sm:text-9xl"
        animate={{ scale: [1, 1.1, 1], opacity: [0.8, 1, 0.8] }}
        transition={{ duration: pulse, repeat: Infinity, ease: 'easeInOut' }}
        style={{ filter: `drop-shadow(0 18px 34px ${STATUS_COLOR[status]}40)` }}
      >
        {STATUS_EMOJI[status] ?? '🙂'}
      </motion.div>

      <h1
        className="font-display text-[40px] leading-none tracking-[-1px] sm:text-5xl"
        style={{ color: STATUS_COLOR[status] ?? 'var(--color-ink)' }}
      >
        {prettyStatus(status)}
      </h1>
      <p className="mt-3 font-mono text-[11.5px] tracking-[0.08em] text-muted">
        {(data.confidence * 100).toFixed(0)}% CONFIDENCE
      </p>

      <div className="mt-8 w-full max-w-md space-y-2">
        {order.map((cls) => (
          <div key={cls} className="flex items-center gap-2">
            <div className="h-8 flex-1 overflow-hidden rounded-md bg-line-2">
              <motion.div
                className="h-full rounded-md"
                initial={{ width: 0 }}
                animate={{ width: `${(probs[cls] ?? 0) * 100}%` }}
                transition={{ duration: 0.9, ease: 'easeOut' }}
                style={{ background: STATUS_COLOR[cls] }}
              />
            </div>
            <span className="w-9 text-right font-mono text-xs text-muted">
              {((probs[cls] ?? 0) * 100).toFixed(0)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}
