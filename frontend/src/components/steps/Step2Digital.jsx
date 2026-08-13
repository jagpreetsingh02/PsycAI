// Step 2 — device/wearable values plus the live typing test.
//
// Typing_Speed_WPM is measured from keystrokes; there is deliberately no input
// for it. "Sync" fills plausible sample values the user can then edit.

import { useEffect } from 'react'
import { motion } from 'motion/react'
import { useTypingTest } from '../../hooks/useTypingTest'
import InfoButton from '../InfoButton'

const FIELDS = [
  { key: 'Daily_App_Usage_Min', label: 'Daily app usage', unit: 'min', min: 0, max: 900 },
  { key: 'Session_Frequency', label: 'Sessions per day', unit: '', min: 0, max: 60 },
  { key: 'Idle_Time_Min', label: 'Idle time', unit: 'min', min: 0, max: 600 },
  { key: 'Heart_Rate_BPM', label: 'Resting heart rate', unit: 'bpm', min: 30, max: 200 },
  { key: 'HRV_Index', label: 'HRV index', unit: '', min: 0, max: 200 },
  { key: 'Skin_Temperature', label: 'Skin temperature', unit: '°C', min: 30, max: 42 },
  { key: 'GSR_Level', label: 'Skin conductance', unit: 'µS', min: 0, max: 20 },
]

// Plausible ranges for the mock "sync" — deliberately not the training means,
// so a synced run looks like a person rather than the dataset centroid.
const SYNC_RANGES = {
  Daily_App_Usage_Min: [180, 420],
  Session_Frequency: [6, 18],
  Idle_Time_Min: [50, 160],
  Heart_Rate_BPM: [62, 98],
  HRV_Index: [28, 78],
  Skin_Temperature: [33.6, 35.4],
  GSR_Level: [1.2, 4.6],
}

export default function Step2Digital({ values, onChange, typingWpm, onTypingWpm }) {
  const typing = useTypingTest()

  const sync = () => {
    Object.entries(SYNC_RANGES).forEach(([key, [lo, hi]]) => {
      const v = lo + Math.random() * (hi - lo)
      onChange(key, Math.round(v * 10) / 10)
    })
  }

  // Publish the measured WPM once the test completes. In an effect, not during
  // render — writing to parent state mid-render is not allowed.
  useEffect(() => {
    if (typing.done && typing.wpm != null && typingWpm !== typing.wpm) {
      onTypingWpm(typing.wpm)
    }
  }, [typing.done, typing.wpm, typingWpm, onTypingWpm])

  return (
    <div className="space-y-6">
      <div className="psyc-card p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-line-2 pb-3">
          <span className="text-[15px] font-medium">Device &amp; wearable log</span>
          <button
            type="button"
            onClick={sync}
            className="cursor-pointer rounded-full border border-line-3 bg-surface-2 px-4 py-1.5 font-mono text-[11px] tracking-[0.06em] transition hover:border-navy hover:bg-white"
          >
            ⟳ SYNC SAMPLE VALUES
          </button>
        </div>

        <div className="grid gap-2.5 sm:grid-cols-2">
          {FIELDS.map((f) => (
            <label key={f.key} className="flex items-center justify-between gap-3">
              <span className="flex min-w-0 items-center gap-1.5">
                <span className="truncate text-[12.5px] text-slate-700">{f.label}</span>
                <InfoButton feature={f.key} value={values[f.key]} align="left" />
              </span>
              <span className="flex shrink-0 items-baseline gap-1">
                <input
                  type="number"
                  step="any"
                  min={f.min}
                  max={f.max}
                  value={values[f.key] ?? ''}
                  placeholder="—"
                  onChange={(e) =>
                    onChange(f.key, e.target.value === '' ? undefined : Number(e.target.value))
                  }
                  className="w-20 rounded-lg border border-line bg-surface-2 px-2 py-1.5 text-right font-mono text-[12px] transition outline-none focus:border-navy"
                />
                <span className="w-6 font-mono text-[10px] text-faint">{f.unit}</span>
              </span>
            </label>
          ))}
        </div>
        <p className="mt-3 font-mono text-[10.5px] text-faint">
          Anything left blank is imputed with the training mean and flagged on the
          results page.
        </p>
      </div>

      {/* ---- typing test ---- */}
      <div className="psyc-card p-5">
        <div className="mb-1 flex items-center justify-between gap-3">
          <span className="flex items-center gap-2">
            <span className="text-[15px] font-medium text-slate-900">Typing test</span>
            <InfoButton feature="Typing_Speed_WPM" value={typingWpm} align="left" />
          </span>
          <span className="font-mono text-[11px] text-slate-500">
            measures Typing_Speed_WPM
          </span>
        </div>
        <p className="mb-4 font-mono text-[10.5px] text-faint">
          Type the line below. The timer starts on your first keystroke.
        </p>

        <p className="mb-3 rounded-xl border border-line bg-surface-2 p-3.5 font-mono text-[13px] leading-relaxed">
          {typing.target.split('').map((ch, i) => (
            <span
              key={i}
              style={{
                color:
                  typing.marks[i] === 'right'
                    ? 'var(--color-status-healthy)'
                    : typing.marks[i] === 'wrong'
                      ? 'var(--color-status-severe)'
                      : 'var(--color-faint)',
                background:
                  typing.marks[i] === 'wrong' ? 'rgba(176,69,62,0.10)' : 'transparent',
              }}
            >
              {ch}
            </span>
          ))}
        </p>

        <textarea
          rows={2}
          value={typing.typed}
          disabled={typing.done}
          onChange={(e) => typing.onChange(e.target.value)}
          placeholder="Start typing here…"
          className="w-full resize-none rounded-xl border border-line bg-surface px-3.5 py-2.5 font-mono text-[13px] transition outline-none focus:border-navy disabled:opacity-60"
        />

        <div className="mt-3 flex flex-wrap items-center gap-4">
          <span className="flex items-baseline gap-1.5">
            <motion.span
              key={typing.wpm ?? 'idle'}
              initial={{ opacity: 0.5, y: -2 }}
              animate={{ opacity: 1, y: 0 }}
              className="font-display text-2xl"
              style={{ color: typing.done ? 'var(--color-status-healthy)' : 'var(--color-navy)' }}
            >
              {typing.wpm ?? '—'}
            </motion.span>
            <span className="font-mono text-[10px] tracking-[0.1em] text-faint">WPM</span>
          </span>
          <span className="font-mono text-[10.5px] text-faint">
            {typing.seconds.toFixed(1)}s · {(typing.accuracy * 100).toFixed(0)}% accurate
          </span>
          {typing.done && (
            <span
              className="font-mono text-[10.5px]"
              style={{ color: 'var(--color-status-healthy)' }}
            >
              ✓ measured
            </span>
          )}
          {typing.done && typing.wpm > 200 && (
            <span
              className="font-mono text-[10.5px]"
              style={{ color: 'var(--color-status-mild)' }}
            >
              clamped to 200 for the model
            </span>
          )}
          <button
            type="button"
            onClick={typing.reset}
            className="ml-auto cursor-pointer font-mono text-[10.5px] text-muted transition hover:text-navy"
          >
            reset
          </button>
        </div>
      </div>
    </div>
  )
}
