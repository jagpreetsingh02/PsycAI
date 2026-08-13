// Wizard progress indicator.

import { motion } from 'motion/react'

export default function Stepper({ steps, current, furthest, onJump }) {
  return (
    <div className="mb-10">
      <div className="flex items-center gap-1.5">
        {steps.map((s, i) => {
          const done = i < current
          const active = i === current
          const reachable = i <= furthest
          return (
            <div key={s.id} className="flex flex-1 items-center gap-1.5">
              <button
                disabled={!reachable}
                onClick={() => reachable && onJump(i)}
                className="group flex flex-1 flex-col gap-2 text-left disabled:cursor-not-allowed"
              >
                <span className="h-1 w-full overflow-hidden rounded-full bg-line-2">
                  <motion.span
                    className="block h-full rounded-full"
                    initial={{ width: 0 }}
                    animate={{ width: done || active ? '100%' : '0%' }}
                    transition={{ duration: 0.5, ease: 'easeOut' }}
                    style={{ background: active ? 'var(--color-amber)' : 'var(--color-navy)' }}
                  />
                </span>
                <span className="hidden items-baseline gap-1.5 sm:flex">
                  <span
                    className="font-mono text-[10px] tracking-[0.12em]"
                    style={{ color: active ? 'var(--color-amber)' : 'var(--color-faint)' }}
                  >
                    {String(i + 1).padStart(2, '0')}
                  </span>
                  <span
                    className="text-[12.5px] transition-colors"
                    style={{
                      color: active
                        ? 'var(--color-ink)'
                        : reachable
                          ? 'var(--color-muted)'
                          : 'var(--color-faint)',
                    }}
                  >
                    {s.label}
                  </span>
                </span>
              </button>
            </div>
          )
        })}
      </div>
      <p className="mt-3 font-mono text-[10.5px] tracking-[0.08em] text-faint sm:hidden">
        STEP {current + 1} / {steps.length} — {steps[current].label}
      </p>
    </div>
  )
}
