// STAGE 2 — three circular gauges, each an evidence trigger.

import { motion } from 'motion/react'
import { SEVERITY, clamp01 } from '../lib/constants'
import EvidenceTrigger from './EvidenceTrigger'

const R = 60
const C = 2 * Math.PI * R

export default function SeverityGauges({ payload }) {
  const scores = payload.primary_assessment.severity_scores ?? {}

  return (
    <div className="grid grid-cols-3 gap-3 py-12 sm:gap-6">
      {SEVERITY.map(({ key, letter, label, max, color }) => {
        const raw = scores[key] ?? 0
        const frac = clamp01(raw / max)
        return (
          <div key={key} className="flex flex-col items-center">
            <EvidenceTrigger
              payload={payload}
              title={`${label} — ${raw.toFixed(1)} / ${max}`}
              subtitle="Measured parameters behind this score"
            >
              <div className="relative">
                <svg width="140" height="140" viewBox="0 0 140 140" className="max-w-full">
                  <circle
                    cx="70" cy="70" r={R} fill="none"
                    stroke="var(--color-line-2)" strokeWidth="8"
                  />
                  <motion.circle
                    cx="70" cy="70" r={R} fill="none"
                    stroke={color} strokeWidth="8" strokeLinecap="round"
                    strokeDasharray={C}
                    initial={{ strokeDashoffset: C }}
                    animate={{ strokeDashoffset: C * (1 - frac) }}
                    transition={{ duration: 1.5, ease: 'easeOut' }}
                    transform="rotate(-90 70 70)"
                  />
                  <text
                    x="70" y="66" textAnchor="middle" fill={color}
                    style={{ fontFamily: 'var(--font-display)', fontSize: 30, letterSpacing: '-0.5px' }}
                  >
                    {raw.toFixed(1)}
                  </text>
                  <text
                    x="70" y="86" textAnchor="middle" fill="var(--color-faint)"
                    style={{ fontFamily: 'var(--font-mono)', fontSize: 10, letterSpacing: '0.1em' }}
                  >
                    / {max}
                  </text>
                </svg>
                <span
                  className="pointer-events-none absolute inset-x-0 top-2 text-center font-mono text-[10px] tracking-[0.16em]"
                  style={{ color }}
                >
                  {letter}
                </span>
              </div>
            </EvidenceTrigger>
            <p className="mt-1 text-[13px] text-muted">{label}</p>
          </div>
        )
      })}
    </div>
  )
}
