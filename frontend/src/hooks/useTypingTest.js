// Measures Typing_Speed_WPM from real keystrokes.
//
// The spec is explicit that this must be measured, never entered: the timer
// starts on the first keystroke and WPM = (characters / 5) / minutes, the
// standard definition. The value is written into the feature vector by the
// wizard; there is no input the user can type a number into.

import { useCallback, useEffect, useRef, useState } from 'react'

export const SAMPLE_SENTENCE =
  'Sleep and steady routine shape how the mind handles pressure each day.'

export function useTypingTest(target = SAMPLE_SENTENCE) {
  const [typed, setTyped] = useState('')
  const [startedAt, setStartedAt] = useState(null)
  const [finishedAt, setFinishedAt] = useState(null)
  const [elapsed, setElapsed] = useState(0)
  const timer = useRef(null)

  // Tick while active so the live WPM readout moves.
  useEffect(() => {
    if (startedAt && !finishedAt) {
      timer.current = setInterval(() => setElapsed((Date.now() - startedAt) / 1000), 100)
      return () => clearInterval(timer.current)
    }
  }, [startedAt, finishedAt])

  const done = finishedAt != null
  const seconds = done ? (finishedAt - startedAt) / 1000 : elapsed

  const wpm =
    startedAt && seconds > 0.5 ? (typed.length / 5) / (seconds / 60) : null

  const onChange = useCallback(
    (value) => {
      if (done) return
      if (!startedAt && value.length > 0) setStartedAt(Date.now())
      setTyped(value)
      // Finish as soon as they match the target length — no submit needed.
      if (value.length >= target.length) setFinishedAt(Date.now())
    },
    [done, startedAt, target.length],
  )

  const reset = useCallback(() => {
    clearInterval(timer.current)
    setTyped('')
    setStartedAt(null)
    setFinishedAt(null)
    setElapsed(0)
  }, [])

  // Character-level correctness, for the coloured prompt.
  const marks = target.split('').map((ch, i) => {
    if (i >= typed.length) return 'pending'
    return typed[i] === ch ? 'right' : 'wrong'
  })

  const correct = marks.filter((m) => m === 'right').length
  const accuracy = typed.length ? correct / typed.length : 1

  return {
    target,
    typed,
    marks,
    onChange,
    reset,
    started: startedAt != null,
    done,
    seconds,
    accuracy,
    wpm: wpm != null ? Math.round(wpm * 10) / 10 : null,
  }
}
