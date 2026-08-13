// The guide — a docked female character with a dialogue bubble and a chat panel.
//
// Three things happen here:
//   * she reads a scripted line for whatever step you are on (instant, offline);
//   * "How it works" runs her through a guided tour of the platform;
//   * "Ask me anything" opens a chat backed by /api/chat, where the persona and
//     the Groq key live entirely on the server.
//
// She is deliberately unnamed: she is the platform's guide, not a character
// with a backstory to maintain.

import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import { chatWithGuide } from '../api/client'

export const MASCOT_LINES = {
  welcome:
    'Hi — I’m your guide. Four short steps and you’ll have a full screening. Ask me anything on the way.',
  1: 'Start with how you’ve been feeling. These three scores set the result — the rest is context.',
  2: 'Now your device signals. Hit Sync for sample values, then take the typing test.',
  3: 'A face adds four more signals. A short recording beats a single photo.',
  4: 'Last one — read the line aloud so I can hear your pace and pitch.',
  running: 'Putting it together across all four modalities…',
  results: 'Here’s what the screen found. Tap any number to see the evidence behind it.',
}

// The walkthrough behind "How it works". Each entry is one bubble; the user
// steps through at their own pace.
export const TOUR = [
  'Let’s walk through it. PsycAI reads four kinds of signal and shows you exactly how each one shaped the result.',
  'Step one is you: three severity scores for depression, anxiety and stress. Their sum is scored against clinical cut-offs — that’s what decides your level.',
  'Step two is your device — wearable numbers, plus a typing test I actually measure while you type.',
  'Step three is your camera. A four-second burst gives me blink rate, head motion and how much your expression moves.',
  'Step four is your voice. One spoken line gives me pitch, pace and tone colour.',
  'Then you get your level, the scores behind it, and how much each stream weighed in — every number traceable.',
  'One thing I’ll always be straight about: this is screening support, not a diagnosis. Ready when you are.',
]

const GREETING =
  'Ask me anything — what a marker means, what a score is telling you, or what to do next.'

// The two failure modes worth wording ourselves; anything else shows its own
// message. 503 = no GROQ_API_KEY on the server, 429 = per-IP window exhausted.
const CHAT_ERRORS = {
  503: 'I can’t reach my language model right now — the server needs a GROQ_API_KEY. Everything else still works.',
  429: 'That’s a lot of questions at once. Give me a minute and ask again.',
}

/* -------------------------------------------------------------------------- */

function Avatar({ talking }) {
  return (
    <svg viewBox="0 0 96 96" className="h-full w-full" aria-hidden="true">
      <defs>
        <radialGradient id="guide-halo" cx="50%" cy="42%">
          <stop offset="60%" stopColor="#EEF0F8" />
          <stop offset="100%" stopColor="#DFE3F2" />
        </radialGradient>
        <linearGradient id="guide-top" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#3E4280" />
          <stop offset="100%" stopColor="#2B2E60" />
        </linearGradient>
        <clipPath id="guide-clip">
          <circle cx="48" cy="48" r="45" />
        </clipPath>
      </defs>

      {/* pulsing ring */}
      <motion.circle
        cx="48" cy="48" r="45.5" fill="none" stroke="#D98A3D" strokeWidth="1.6"
        animate={{ scale: [1, 1.08, 1], opacity: [0.45, 0, 0.45] }}
        transition={{ duration: 3.2, repeat: Infinity, ease: 'easeOut' }}
        style={{ transformOrigin: 'center' }}
      />
      <circle cx="48" cy="48" r="45" fill="url(#guide-halo)" />

      <g clipPath="url(#guide-clip)">
        <motion.g
          animate={{ y: [0, -1.8, 0] }}
          transition={{ duration: 3.6, repeat: Infinity, ease: 'easeInOut' }}
        >
          {/* hair, back layer */}
          <path d="M20 52c0-19 12-31 28-31s28 12 28 31c0 13-2 22-4 30H24c-2-8-4-17-4-30z" fill="#3A2E2A" />
          <path d="M26 56c0-16 9-27 22-27s22 11 22 27c0 10-1 17-2 24H28c-1-7-2-14-2-24z" fill="#463731" opacity="0.55" />

          {/* shoulders */}
          <path d="M14 96c0-14 15-22 34-22s34 8 34 22z" fill="url(#guide-top)" />
          {/* collar notch */}
          <path d="M42 75c2 5 4 8 6 8s4-3 6-8" fill="none" stroke="#FBFCFE" strokeWidth="1.6" strokeLinecap="round" opacity="0.7" />

          {/* neck */}
          <path d="M41 63h14v13c0 3-14 3-14 0z" fill="#D9A184" />

          {/* face */}
          <ellipse cx="48" cy="47" rx="19" ry="21.5" fill="#E8B89A" />
          {/* ears */}
          <ellipse cx="29.5" cy="49" rx="3" ry="4.5" fill="#DDA98C" />
          <ellipse cx="66.5" cy="49" rx="3" ry="4.5" fill="#DDA98C" />
          {/* amber earring — the one bright accent */}
          <circle cx="30" cy="54" r="1.8" fill="#D98A3D" />

          {/* fringe */}
          <path d="M28 44c0-13 9-20 20-20s20 7 20 20c-3-6-9-9-14-9-8 0-12 5-16 9-4 4-8 4-10 0z" fill="#3A2E2A" />
          <path d="M62 30c5 4 7 9 6 15-2-5-5-9-9-11z" fill="#5A463F" opacity="0.8" />

          {/* brows */}
          <path d="M38 40.5q4-2 8 0" fill="none" stroke="#3A2E2A" strokeWidth="1.6" strokeLinecap="round" />
          <path d="M50 40.5q4-2 8 0" fill="none" stroke="#3A2E2A" strokeWidth="1.6" strokeLinecap="round" />

          {/* eyes — blink on a loop */}
          <motion.g
            animate={{ scaleY: [1, 1, 0.08, 1] }}
            transition={{ duration: 4.6, times: [0, 0.92, 0.955, 1], repeat: Infinity }}
            style={{ transformOrigin: '48px 47px' }}
          >
            <ellipse cx="42" cy="47" rx="3.6" ry="3.9" fill="#FBFCFE" />
            <ellipse cx="54" cy="47" rx="3.6" ry="3.9" fill="#FBFCFE" />
            <circle cx="42.5" cy="47.4" r="2.1" fill="#33366E" />
            <circle cx="54.5" cy="47.4" r="2.1" fill="#33366E" />
            <circle cx="43.4" cy="46.4" r="0.8" fill="#FBFCFE" />
            <circle cx="55.4" cy="46.4" r="0.8" fill="#FBFCFE" />
            {/* lashes */}
            <path d="M38.4 44.4l-1.4-1.2M57.6 44.4l1.4-1.2" stroke="#3A2E2A" strokeWidth="1.3" strokeLinecap="round" />
          </motion.g>

          {/* blush */}
          <ellipse cx="36" cy="54" rx="3.4" ry="2.2" fill="#D98A3D" opacity="0.28" />
          <ellipse cx="60" cy="54" rx="3.4" ry="2.2" fill="#D98A3D" opacity="0.28" />

          {/* nose */}
          <path d="M48 50v3.5" stroke="#C9926F" strokeWidth="1.3" strokeLinecap="round" />

          {/* mouth — a transform is animated, never the path data (Motion cannot
              interpolate `d` and writes `undefined` into the attribute) */}
          <motion.path
            d="M43 58q5 4.5 10 0"
            fill="none"
            stroke="#B4544B"
            strokeWidth="1.9"
            strokeLinecap="round"
            style={{ transformOrigin: '48px 58px' }}
            animate={talking ? { scaleY: [1, 0.4, 1.15, 1], y: [0, 0.6, 0, 0] } : { scaleY: 1, y: 0 }}
            transition={{ duration: 1.5, repeat: talking ? Infinity : 0, ease: 'easeInOut' }}
          />
        </motion.g>
      </g>
    </svg>
  )
}

/* -------------------------------------------------------------------------- */

function ChatPanel({ context, onClose }) {
  const [messages, setMessages] = useState([{ role: 'assistant', content: GREETING }])
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const scroller = useRef(null)
  const input = useRef(null)

  useEffect(() => {
    scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: 'smooth' })
  }, [messages, busy])

  useEffect(() => {
    input.current?.focus()
  }, [])

  const send = async (e) => {
    e?.preventDefault()
    const text = draft.trim()
    if (!text || busy) return

    // The greeting is ours, not a real turn — don't send it upstream.
    const history = [...messages.slice(1), { role: 'user', content: text }]
    setMessages((m) => [...m, { role: 'user', content: text }])
    setDraft('')
    setBusy(true)
    setError(null)

    try {
      const res = await chatWithGuide(history.slice(-12), context)
      setMessages((m) => [...m, { role: 'assistant', content: res.reply }])
    } catch (err) {
      setError(CHAT_ERRORS[err.status] ?? err.message ?? 'Something went wrong.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <motion.div
      className="pointer-events-auto flex h-[420px] w-[min(92vw,340px)] flex-col overflow-hidden rounded-2xl rounded-br-md border border-line bg-white"
      style={{ boxShadow: '0 30px 70px -40px rgba(23,26,34,0.7)' }}
      initial={{ opacity: 0, y: 14, scale: 0.96 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: 14, scale: 0.96 }}
      transition={{ type: 'spring', damping: 26, stiffness: 300 }}
    >
      <div className="flex items-center justify-between gap-3 border-b border-line-2 px-4 py-3">
        <span>
          <span className="block text-[13px] font-medium text-slate-900">Your guide</span>
          <span className="block font-mono text-[9.5px] tracking-[0.1em] text-slate-500 uppercase">
            AI support — not a clinician
          </span>
        </span>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close chat"
          className="cursor-pointer rounded-full px-2 py-1 font-mono text-[11px] text-slate-500 transition hover:bg-canvas hover:text-slate-900"
        >
          ✕
        </button>
      </div>

      <div ref={scroller} className="flex-1 space-y-2.5 overflow-y-auto px-4 py-3.5">
        {messages.map((m, i) => (
          <div
            key={i}
            className={`max-w-[85%] rounded-2xl px-3.5 py-2 text-[13px] leading-[1.5] ${
              m.role === 'user'
                ? 'ml-auto rounded-br-sm bg-navy text-white'
                : 'rounded-bl-sm bg-canvas text-slate-900'
            }`}
          >
            {m.content}
          </div>
        ))}

        {busy && (
          <div className="flex items-center gap-1.5 rounded-2xl rounded-bl-sm bg-canvas px-3.5 py-2.5">
            {[0, 1, 2].map((i) => (
              <motion.span
                key={i}
                className="h-1.5 w-1.5 rounded-full bg-slate-400"
                animate={{ opacity: [0.3, 1, 0.3], y: [0, -2, 0] }}
                transition={{ duration: 1.1, repeat: Infinity, delay: i * 0.15 }}
              />
            ))}
          </div>
        )}

        {error && (
          <p className="rounded-xl border border-dashed border-line-3 bg-canvas px-3.5 py-2.5 text-[12px] leading-relaxed text-slate-700">
            {error}
          </p>
        )}
      </div>

      <form onSubmit={send} className="flex items-center gap-2 border-t border-line-2 px-3 py-2.5">
        <input
          ref={input}
          value={draft}
          maxLength={2000}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Ask about a marker or a score…"
          className="min-w-0 flex-1 rounded-full border border-line bg-canvas px-3.5 py-2 text-[13px] text-slate-900 transition outline-none placeholder:text-slate-400 focus:border-navy"
        />
        <button
          type="submit"
          disabled={busy || !draft.trim()}
          aria-label="Send"
          className="shrink-0 cursor-pointer rounded-full bg-navy px-4 py-2 text-[13px] font-medium text-white transition hover:bg-navy-dark disabled:cursor-not-allowed disabled:opacity-40"
        >
          Send
        </button>
      </form>
    </motion.div>
  )
}

/* -------------------------------------------------------------------------- */

export default function Mascot({ line, context, tour, onTourNext, onTourEnd }) {
  const [open, setOpen] = useState(true)
  const [chatting, setChatting] = useState(false)

  const touring = tour?.active === true
  const tourLine = touring ? TOUR[Math.min(tour.step ?? 0, TOUR.length - 1)] : null
  const bubble = tourLine ?? line
  const lastTourStep = touring && (tour.step ?? 0) >= TOUR.length - 1

  // Re-open on a new line, and never leave the tour talking to a closed bubble.
  useEffect(() => {
    if (bubble) setOpen(true)
  }, [bubble])

  useEffect(() => {
    if (touring) setChatting(false)
  }, [touring])

  return (
    <div className="pointer-events-none fixed right-4 bottom-4 z-40 flex items-end gap-3 sm:right-6 sm:bottom-6">
      <AnimatePresence mode="wait">
        {chatting ? (
          <ChatPanel key="chat" context={context} onClose={() => setChatting(false)} />
        ) : (
          open &&
          bubble && (
            <motion.div
              key={bubble}
              className="pointer-events-auto relative w-[min(78vw,290px)] rounded-2xl rounded-br-sm border border-line bg-white px-4 py-3.5"
              style={{ boxShadow: '0 24px 50px -34px rgba(23,26,34,0.65)' }}
              initial={{ opacity: 0, y: 10, scale: 0.96 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 10, scale: 0.96 }}
              transition={{ type: 'spring', damping: 24, stiffness: 320 }}
            >
              {touring && (
                <span className="mb-1.5 block font-mono text-[9.5px] tracking-[0.12em] text-slate-500 uppercase">
                  How it works · {(tour.step ?? 0) + 1} / {TOUR.length}
                </span>
              )}

              <p className="text-[13px] leading-[1.55] text-slate-900">{bubble}</p>

              <div className="mt-3 flex items-center gap-2.5 border-t border-line-2 pt-2.5">
                {touring ? (
                  <>
                    <button
                      type="button"
                      onClick={lastTourStep ? onTourEnd : onTourNext}
                      className="cursor-pointer rounded-full bg-navy px-4 py-1.5 text-[12px] font-medium text-white transition hover:bg-navy-dark"
                    >
                      {lastTourStep ? 'Got it' : 'Next'}
                    </button>
                    {!lastTourStep && (
                      <button
                        type="button"
                        onClick={onTourEnd}
                        className="cursor-pointer font-mono text-[10.5px] text-slate-500 transition hover:text-slate-900"
                      >
                        skip
                      </button>
                    )}
                  </>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => setChatting(true)}
                      className="cursor-pointer rounded-full border border-line-3 px-3.5 py-1.5 text-[12px] text-slate-900 transition hover:border-navy hover:bg-canvas"
                    >
                      Ask me anything
                    </button>
                    <button
                      type="button"
                      onClick={() => setOpen(false)}
                      className="ml-auto cursor-pointer font-mono text-[10.5px] text-slate-500 transition hover:text-slate-900"
                    >
                      hide
                    </button>
                  </>
                )}
              </div>
            </motion.div>
          )
        )}
      </AnimatePresence>

      <button
        type="button"
        onClick={() => (chatting ? setChatting(false) : setOpen((o) => !o))}
        aria-label={open || chatting ? 'Hide guide' : 'Show guide'}
        className="pointer-events-auto h-16 w-16 shrink-0 cursor-pointer rounded-full transition hover:scale-105 sm:h-[74px] sm:w-[74px]"
      >
        <Avatar talking={chatting || open} />
      </button>
    </div>
  )
}
