// The parameter "i" button.
//
// On first open it asks /api/tooltip for a plain-language explanation of the
// marker, generated in the guide's voice and grounded in the backend's feature
// catalogue. The static blurb from featureMeta renders immediately and stays if
// the call fails (no key -> 503, rate limited -> 429), so the button is never
// a dead end. One fetch per parameter per mount — the result is cached.

import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { fetchTooltip } from '../api/client'
import { featureFallback, featureLabel, featureUnit } from '../lib/featureMeta'

const cache = new Map()

export default function InfoButton({ feature, value, align = 'right' }) {
  const [open, setOpen] = useState(false)
  const [text, setText] = useState(() => cache.get(feature) ?? null)
  const [loading, setLoading] = useState(false)
  const ref = useRef(null)

  useEffect(() => {
    if (!open || text || loading) return
    let live = true
    setLoading(true)
    fetchTooltip(feature, value)
      .then((res) => {
        if (!live || !res?.explanation) return
        cache.set(feature, res.explanation)
        setText(res.explanation)
      })
      .catch(() => {
        // 503 / 429 / offline — the fallback copy below already covers it.
      })
      .finally(() => live && setLoading(false))
    return () => {
      live = false
    }
  }, [open, text, loading, feature, value])

  useEffect(() => {
    if (!open) return
    const onDown = (e) => ref.current && !ref.current.contains(e.target) && setOpen(false)
    const onKey = (e) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const unit = featureUnit(feature)

  return (
    <span className="relative inline-flex" ref={ref}>
      <button
        type="button"
        onClick={(e) => {
          e.preventDefault()
          e.stopPropagation()
          setOpen((o) => !o)
        }}
        aria-label={`What is ${featureLabel(feature)}?`}
        aria-expanded={open}
        className="flex h-[17px] w-[17px] shrink-0 cursor-pointer items-center justify-center rounded-full border font-mono text-[10px] leading-none transition"
        style={{
          borderColor: open ? 'var(--color-navy)' : 'var(--color-line-3)',
          background: open ? 'var(--color-navy)' : 'transparent',
          color: open ? '#ffffff' : 'var(--color-muted)',
        }}
      >
        i
      </button>

      <AnimatePresence>
        {open && (
          <motion.span
            initial={{ opacity: 0, y: 5, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 5, scale: 0.97 }}
            transition={{ duration: 0.15 }}
            role="tooltip"
            className="absolute top-6 z-50 block w-[264px] rounded-2xl border border-line bg-white p-3.5 text-left"
            style={{
              boxShadow: '0 30px 60px -40px rgba(23,26,34,0.7)',
              left: align === 'left' ? 0 : 'auto',
              right: align === 'right' ? 0 : 'auto',
            }}
          >
            <span className="flex items-baseline justify-between gap-2">
              <span className="text-[12.5px] font-medium text-slate-900">
                {featureLabel(feature)}
              </span>
              {unit && (
                <span className="shrink-0 font-mono text-[10px] text-slate-500">{unit}</span>
              )}
            </span>

            <span className="mt-1.5 block text-[12px] leading-[1.55] text-slate-700">
              {text ?? featureFallback(feature)}
            </span>

            {typeof value === 'number' && Number.isFinite(value) && (
              <span className="mt-2 block border-t border-line-2 pt-2 font-mono text-[10.5px] text-slate-600">
                your value: <span className="text-slate-900">{value}</span> {unit}
              </span>
            )}

            {loading && (
              <span className="mt-2 flex items-center gap-1.5">
                <span className="psyc-breathe h-1 w-1 rounded-full bg-amber" />
                <span className="font-mono text-[9.5px] tracking-[0.08em] text-slate-500">
                  asking your guide…
                </span>
              </span>
            )}
          </motion.span>
        )}
      </AnimatePresence>
    </span>
  )
}
