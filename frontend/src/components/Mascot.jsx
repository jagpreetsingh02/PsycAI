// The guide. A small animated SVG character that gives one short line per step,
// so the surfaces themselves stay clean. UI only — no memory, no persona state.

import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useState } from 'react'

export const MASCOT_LINES = {
  welcome: 'Hi — I’m Iris. I’ll walk you through four short steps.',
  1: 'Start with how you’ve been feeling. Two quick sliders, no wrong answers.',
  2: 'Now your device signals. Hit Sync for sample values, then take the typing test.',
  3: 'A face adds four more signals. A short recording beats a single photo.',
  4: 'Last one — read the line aloud so I can hear pace and pitch.',
  running: 'Putting it together across all four modalities…',
  results: 'Here’s what the screen found. Tap any number to see the evidence.',
}

function Face({ talking }) {
  return (
    <svg viewBox="0 0 64 64" className="h-full w-full" aria-hidden="true">
      <defs>
        <radialGradient id="mascot-body" cx="35%" cy="30%">
          <stop offset="0%" stopColor="#4A4E8C" />
          <stop offset="100%" stopColor="#33366E" />
        </radialGradient>
      </defs>
      {/* halo */}
      <motion.circle
        cx="32" cy="32" r="27" fill="none" stroke="#D98A3D" strokeWidth="1.5"
        animate={{ scale: [1, 1.12, 1], opacity: [0.5, 0, 0.5] }}
        transition={{ duration: 3, repeat: Infinity, ease: 'easeOut' }}
        style={{ transformOrigin: 'center' }}
      />
      <motion.g
        animate={{ y: [0, -2.2, 0] }}
        transition={{ duration: 3.2, repeat: Infinity, ease: 'easeInOut' }}
      >
        <circle cx="32" cy="32" r="21" fill="url(#mascot-body)" />
        {/* eyes — blink on a loop */}
        <motion.g
          animate={{ scaleY: [1, 1, 0.1, 1] }}
          transition={{ duration: 4, times: [0, 0.9, 0.94, 1], repeat: Infinity }}
          style={{ transformOrigin: '32px 28px' }}
        >
          <circle cx="25" cy="28" r="3.1" fill="#FBFCFE" />
          <circle cx="39" cy="28" r="3.1" fill="#FBFCFE" />
          <circle cx="25.8" cy="28.6" r="1.4" fill="#171A22" />
          <circle cx="39.8" cy="28.6" r="1.4" fill="#171A22" />
        </motion.g>
        {/* mouth — widens while "talking" */}
        {/* Animate a transform, not `d` — Motion cannot interpolate SVG path
            data, and attempting it writes `undefined` into the attribute. */}
        <motion.path
          d="M26 39 Q32 44 38 39"
          fill="none"
          stroke="#FBFCFE"
          strokeWidth="2"
          strokeLinecap="round"
          style={{ transformOrigin: '32px 40px' }}
          animate={talking ? { scaleY: [1, 0.45, 1], y: [0, 0.8, 0] } : { scaleY: 1, y: 0 }}
          transition={{ duration: 1.6, repeat: talking ? Infinity : 0, ease: 'easeInOut' }}
        />
        <circle cx="20" cy="35" r="2.4" fill="#D98A3D" opacity="0.5" />
        <circle cx="44" cy="35" r="2.4" fill="#D98A3D" opacity="0.5" />
      </motion.g>
    </svg>
  )
}

export default function Mascot({ line, onDismiss }) {
  const [open, setOpen] = useState(true)
  const [dismissed, setDismissed] = useState(false)

  // Re-open the bubble whenever the line changes (i.e. on each step).
  useEffect(() => {
    if (!dismissed) setOpen(true)
  }, [line, dismissed])

  if (dismissed) return null

  return (
    <div className="pointer-events-none fixed right-4 bottom-4 z-30 flex items-end gap-3 sm:right-6 sm:bottom-6">
      <AnimatePresence>
        {open && line && (
          <motion.div
            key={line}
            className="pointer-events-auto relative max-w-[260px] rounded-2xl rounded-br-sm border border-line bg-surface px-4 py-3"
            style={{ boxShadow: '0 18px 40px -28px rgba(23,26,34,0.6)' }}
            initial={{ opacity: 0, y: 8, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.96 }}
            transition={{ type: 'spring', damping: 24, stiffness: 320 }}
          >
            <p className="text-[13px] leading-snug text-ink">{line}</p>
            <button
              onClick={() => {
                setDismissed(true)
                onDismiss?.()
              }}
              className="mt-2 cursor-pointer font-mono text-[10px] tracking-[0.08em] text-faint uppercase transition hover:text-navy"
            >
              Dismiss guide
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      <button
        onClick={() => setOpen((o) => !o)}
        aria-label={open ? 'Hide guide' : 'Show guide'}
        className="pointer-events-auto h-14 w-14 shrink-0 cursor-pointer rounded-full transition hover:scale-105 sm:h-16 sm:w-16"
      >
        <Face talking={open} />
      </button>
    </div>
  )
}
