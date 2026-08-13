// The four-step assessment wizard.
//
// Steps 3 and 4 call /extract/* as soon as media is captured, so the user sees
// what was recovered before committing. The final step posts everything to
// /assess, which bins the D+A+S composite and folds in the expert votes.

import { useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import Stepper from '../components/Stepper'
import Step1SelfReport from '../components/steps/Step1SelfReport'
import Step2Digital from '../components/steps/Step2Digital'
import Step3Vision from '../components/steps/Step3Vision'
import Step4Audio from '../components/steps/Step4Audio'
import { assess } from '../api/client'

const STEPS = [
  { id: 'self', label: 'Self-report' },
  { id: 'digital', label: 'Device & typing' },
  { id: 'vision', label: 'Face' },
  { id: 'audio', label: 'Voice' },
]

const HEADINGS = {
  self: [
    'How have you been?',
    'The three severity scores decide the result; the two context sliders are recorded alongside them.',
  ],
  digital: [
    'Device signals.',
    'Sync sample wearable values, then take the typing test — that one is measured.',
  ],
  vision: ['Show your face.', 'Four facial signals, from a burst or a single photo.'],
  audio: ['Say one line.', 'Four acoustic signals: pitch, pace, and spectral shape.'],
}

export default function Wizard({ onComplete, onStepChange }) {
  const [step, setStep] = useState(0)
  const [furthest, setFurthest] = useState(0)
  const [collected, setCollected] = useState({ Sleep_Quality: 3, Social_Engagement: 3 })
  // The severity scores are the primary input — the threshold classifier bins
  // their sum. Kept separate from the 18 contextual markers on purpose.
  const [scores, setScores] = useState({
    Depression_Score: 12,
    Anxiety_Score: 8,
    Stress_Score: 14,
  })
  const [typingWpm, setTypingWpm] = useState(null)
  const [vision, setVision] = useState(null)
  const [audio, setAudio] = useState(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)

  const go = (i) => {
    const next = Math.max(0, Math.min(STEPS.length - 1, i))
    setStep(next)
    setFurthest((f) => Math.max(f, next))
    onStepChange?.(next + 1)
  }

  const setScore = (key, value) => setScores((prev) => ({ ...prev, [key]: value }))

  const setField = (key, value) =>
    setCollected((prev) => {
      const next = { ...prev }
      if (value === undefined || value === '') delete next[key]
      else next[key] = value
      return next
    })

  // Step 2 requires the typing test; the others are advisory.
  const blocked = step === 1 && typingWpm == null

  const run = async () => {
    setRunning(true)
    setError(null)
    onStepChange?.('running')
    try {
      const contextFeatures = { ...collected }
      if (typingWpm != null) {
        // Clamp to a humanly plausible range before it reaches the model. The
        // training column has mean ~53 / sd ~20, so an unclamped outlier (an
        // autofill, a paste, a script) lands tens of sigma out of distribution
        // and dominates the prediction for no good reason.
        contextFeatures.Typing_Speed_WPM = Math.min(200, Math.max(5, typingWpm))
      }
      onComplete(
        await assess({
          depression: scores.Depression_Score,
          anxiety: scores.Anxiety_Score,
          stress: scores.Stress_Score,
          contextFeatures,
          vision,
          audio,
        }),
      )
    } catch (err) {
      setError(err.message ?? 'Assessment failed.')
      setRunning(false)
    }
  }

  const body = {
    0: (
      <Step1SelfReport
        values={collected}
        scores={scores}
        onChange={setField}
        onScoreChange={setScore}
      />
    ),
    1: (
      <Step2Digital
        values={collected}
        onChange={setField}
        typingWpm={typingWpm}
        onTypingWpm={setTypingWpm}
      />
    ),
    2: <Step3Vision result={vision} onResult={setVision} onSkip={() => go(3)} />,
    3: <Step4Audio result={audio} onResult={setAudio} onSkip={run} />,
  }[step]

  const [heading, sub] = HEADINGS[STEPS[step].id]
  const last = step === STEPS.length - 1

  return (
    <section className="relative z-10 mx-auto max-w-[760px] px-6 pt-6 pb-32 sm:px-10">
      <Stepper steps={STEPS} current={step} furthest={furthest} onJump={go} />

      <AnimatePresence mode="wait">
        <motion.div
          key={STEPS[step].id}
          initial={{ opacity: 0, x: 24 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: -24 }}
          transition={{ duration: 0.32, ease: 'easeOut' }}
        >
          <h1 className="font-display text-[34px] leading-[1.08] tracking-[-1px] sm:text-[40px]">
            {heading}
          </h1>
          <p className="mt-3 mb-8 max-w-[520px] text-[15px] leading-[1.6] text-muted">{sub}</p>
          {body}
        </motion.div>
      </AnimatePresence>

      {error && (
        <p
          className="mt-6 rounded-xl border px-4 py-3 font-mono text-[11.5px] leading-relaxed"
          style={{
            borderColor: 'var(--color-status-severe)',
            color: 'var(--color-status-severe)',
            background: 'rgba(176,69,62,0.06)',
          }}
        >
          {error}
        </p>
      )}

      <div className="mt-10 flex items-center gap-3 border-t border-line-2 pt-6">
        <button
          type="button"
          disabled={step === 0 || running}
          onClick={() => go(step - 1)}
          className="cursor-pointer rounded-full border border-line-3 px-6 py-3 text-[14px] transition hover:border-navy disabled:cursor-not-allowed disabled:opacity-40"
        >
          ← Back
        </button>

        <button
          type="button"
          disabled={blocked || running}
          onClick={() => (last ? run() : go(step + 1))}
          className="cursor-pointer rounded-full bg-navy px-8 py-3 text-[14px] font-medium text-white transition hover:scale-[1.02] hover:bg-navy-dark disabled:cursor-not-allowed disabled:opacity-50"
          style={{ boxShadow: '0 14px 28px -16px rgba(23,26,34,0.6)' }}
        >
          {running ? 'Analysing…' : last ? 'Run assessment' : 'Next →'}
        </button>

        {blocked && (
          <span className="font-mono text-[10.5px] text-faint">
            finish the typing test to continue
          </span>
        )}
        <span className="ml-auto hidden font-mono text-[10px] text-faint sm:block">
          not a clinical diagnosis
        </span>
      </div>
    </section>
  )
}
