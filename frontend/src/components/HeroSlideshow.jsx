// Hero empty-state slideshow.
//
// This is the ONE place mock data is allowed, and every slide is labelled
// "demo" so it can never be mistaken for a real result.

import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useState } from 'react'

const DEMO_MODALITY = [
  { name: 'behavioral', pct: 38, color: 'var(--color-mod-behavioral)' },
  { name: 'facial', pct: 24, color: 'var(--color-mod-facial)' },
  { name: 'physiological', pct: 22, color: 'var(--color-mod-physiological)' },
  { name: 'acoustic', pct: 16, color: 'var(--color-mod-acoustic)' },
]

function SlideFlow() {
  const steps = [
    { n: '01', t: 'Self-report', d: 'Sleep and social rhythm' },
    { n: '02', t: 'Device signals', d: 'Wearables + a live typing test' },
    { n: '03', t: 'Face', d: 'Blink rate, head motion, expression' },
    { n: '04', t: 'Voice', d: 'Pitch, pace, spectral shape' },
  ]
  return (
    <div className="space-y-2.5">
      {steps.map((s, i) => (
        <motion.div
          key={s.n}
          className="flex items-center gap-3 rounded-xl border border-line bg-surface-2 px-3.5 py-2.5"
          initial={{ opacity: 0, x: -14 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: 0.09 * i, duration: 0.45 }}
        >
          <span className="font-mono text-[10px] tracking-[0.12em] text-amber">{s.n}</span>
          <span className="flex-1">
            <span className="block text-[13.5px] font-medium text-ink">{s.t}</span>
            <span className="block font-mono text-[10.5px] text-faint">{s.d}</span>
          </span>
        </motion.div>
      ))}
    </div>
  )
}

function SlideReport() {
  return (
    <div className="rounded-xl border border-line bg-surface-2 p-4">
      <div className="flex items-center gap-3">
        <span className="text-4xl">😟</span>
        <span>
          <span
            className="block font-display text-[26px] leading-none tracking-[-0.5px]"
            style={{ color: 'var(--color-status-mild)' }}
          >
            Mild Stress
          </span>
          <span className="font-mono text-[10.5px] text-faint">47% CONFIDENCE</span>
        </span>
      </div>
      <div className="mt-4 grid grid-cols-3 gap-3">
        {[
          { l: 'D', v: 19.4, m: 34, c: 'var(--color-sev-d)' },
          { l: 'A', v: 10.6, m: 24, c: 'var(--color-sev-a)' },
          { l: 'S', v: 18.7, m: 39, c: 'var(--color-sev-s)' },
        ].map((s, i) => (
          <motion.div
            key={s.l}
            className="text-center"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.12 * i }}
          >
            <div className="font-display text-xl" style={{ color: s.c }}>
              {s.v}
            </div>
            <div className="font-mono text-[9.5px] text-faint">
              {s.l} / {s.m}
            </div>
            <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-line-2">
              <motion.div
                className="h-full rounded-full"
                style={{ background: s.c }}
                initial={{ width: 0 }}
                animate={{ width: `${(s.v / s.m) * 100}%` }}
                transition={{ duration: 0.9, delay: 0.12 * i }}
              />
            </div>
          </motion.div>
        ))}
      </div>
    </div>
  )
}

function SlideModality() {
  return (
    <div className="space-y-2.5">
      {DEMO_MODALITY.map((m, i) => (
        <motion.div
          key={m.name}
          className="flex items-center gap-3"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.08 * i }}
        >
          <span className="w-24 shrink-0 text-[12.5px] text-muted capitalize">{m.name}</span>
          <span className="h-2.5 flex-1 overflow-hidden rounded-full bg-line-2">
            <motion.span
              className="block h-full rounded-full"
              style={{ background: m.color }}
              initial={{ width: 0 }}
              animate={{ width: `${m.pct}%` }}
              transition={{ duration: 0.9, delay: 0.08 * i }}
            />
          </span>
          <span className="w-9 text-right font-mono text-[11px] text-muted">{m.pct}%</span>
        </motion.div>
      ))}
      <p className="pt-1 font-mono text-[10.5px] leading-relaxed text-faint">
        The fusion gate reports which signal group drove the result.
      </p>
    </div>
  )
}

function SlideWhy() {
  return (
    <div className="space-y-3">
      {[
        ['One signal misleads', 'A tired face and a calm voice tell different stories.'],
        ['Four signals converge', 'Agreement across modalities is stronger evidence.'],
        ['Every number traced', 'Each output links back to the parameters behind it.'],
      ].map(([t, d], i) => (
        <motion.div
          key={t}
          className="border-l-2 pl-3"
          style={{ borderColor: i === 1 ? 'var(--color-amber)' : 'var(--color-line)' }}
          initial={{ opacity: 0, x: -10 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: 0.1 * i }}
        >
          <p className="text-[13.5px] font-medium text-ink">{t}</p>
          <p className="font-mono text-[10.5px] leading-relaxed text-faint">{d}</p>
        </motion.div>
      ))}
    </div>
  )
}

const SLIDES = [
  { id: 'flow', eyebrow: 'How it works', title: 'Four steps, two minutes.', body: SlideFlow },
  { id: 'report', eyebrow: 'Sample result', title: 'A finished screening.', body: SlideReport },
  { id: 'modality', eyebrow: 'Attribution', title: 'Which signals mattered.', body: SlideModality },
  { id: 'why', eyebrow: 'Why multimodal', title: 'One signal is not enough.', body: SlideWhy },
]

export default function HeroSlideshow() {
  const [index, setIndex] = useState(0)
  const [paused, setPaused] = useState(false)

  useEffect(() => {
    if (paused) return
    const t = setTimeout(() => setIndex((i) => (i + 1) % SLIDES.length), 5200)
    return () => clearTimeout(t)
  }, [index, paused])

  const slide = SLIDES[index]
  const Body = slide.body

  return (
    <div
      className="psyc-card psyc-fade-up flex min-h-[420px] flex-col px-6 pt-[22px] pb-5"
      style={{ animationDelay: '0.25s' }}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
    >
      <div className="flex items-center justify-between gap-4 border-b border-line-2 pb-[18px]">
        <span className="psyc-eyebrow">{slide.eyebrow}</span>
        <span className="flex items-center gap-2">
          <span
            className="h-1.5 w-1.5 rounded-full"
            style={{ background: 'var(--color-amber)', opacity: paused ? 0.35 : 1 }}
          />
          <span className="font-mono text-[10px] tracking-[0.1em] text-faint uppercase">
            Demo data
          </span>
        </span>
      </div>

      <div className="flex-1 py-6">
        <AnimatePresence mode="wait">
          <motion.div
            key={slide.id}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -12 }}
            transition={{ duration: 0.4 }}
          >
            <h3 className="mb-4 font-display text-[22px] tracking-[-0.4px] text-ink">
              {slide.title}
            </h3>
            <Body />
          </motion.div>
        </AnimatePresence>
      </div>

      <div className="flex items-center justify-between border-t border-line-2 pt-4">
        <div className="flex gap-1.5">
          {SLIDES.map((s, i) => (
            <button
              key={s.id}
              onClick={() => setIndex(i)}
              aria-label={`Slide ${i + 1}`}
              className="h-1.5 cursor-pointer rounded-full transition-all"
              style={{
                width: i === index ? 20 : 6,
                background: i === index ? 'var(--color-navy)' : 'var(--color-line-3)',
              }}
            />
          ))}
        </div>
        <span className="font-mono text-[10px] text-faint">
          {paused ? 'paused' : `${index + 1} / ${SLIDES.length}`}
        </span>
      </div>
    </div>
  )
}
