// Step 4 — audio. Upload a wav, or record from the mic.
//
// Browser recordings arrive as webm/opus, which the backend cannot decode, so
// useMicrophone re-encodes to 16 kHz mono WAV before upload.

import { useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { useMicrophone } from '../../hooks/useMediaCapture'
import { extractAudio } from '../../api/client'
import { waveformPeaks } from '../../lib/wav'
import { SAMPLE_SENTENCE } from '../../hooks/useTypingTest'
import ExtractionSummary from '../ExtractionSummary'

export default function Step4Audio({ result, onResult, onSkip }) {
  const [mode, setMode] = useState('mic')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [peaks, setPeaks] = useState(null)
  const fileRef = useRef(null)
  const mic = useMicrophone()

  const send = async (blob) => {
    setBusy(true)
    setError(null)
    try {
      setPeaks(await waveformPeaks(blob).catch(() => null))
      onResult(await extractAudio(blob))
    } catch (err) {
      setError(err.message ?? 'Extraction failed.')
    } finally {
      setBusy(false)
    }
  }

  const stopAndSend = async () => {
    const wav = await mic.stop()
    if (wav) await send(wav)
  }

  const onFile = async (e) => {
    const file = e.target.files?.[0]
    if (file) await send(file)
  }

  return (
    <div className="space-y-5">
      <div className="flex gap-2">
        {[
          ['mic', '🎤 Record'],
          ['upload', '⬆ Upload a .wav'],
        ].map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => {
              setMode(id)
              setError(null)
            }}
            className="cursor-pointer rounded-full border px-4 py-2 text-[13px] transition"
            style={{
              borderColor: mode === id ? 'var(--color-navy)' : 'var(--color-line-3)',
              background: mode === id ? 'var(--color-surface)' : 'transparent',
              color: mode === id ? 'var(--color-ink)' : 'var(--color-muted)',
            }}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="psyc-card p-5">
        {mode === 'mic' ? (
          <>
            <p className="mb-4 rounded-xl border border-line bg-surface-2 p-3.5 text-[14px] leading-relaxed">
              “{SAMPLE_SENTENCE}”
            </p>

            {/* waveform / level display */}
            <div className="flex h-20 items-center justify-center gap-[3px] rounded-xl border border-line bg-surface-2 px-4">
              {(peaks ?? Array.from({ length: 48 }, () => 0.08)).map((p, i) => (
                <motion.span
                  key={i}
                  className="w-[3px] rounded-full"
                  style={{
                    background: mic.recording ? 'var(--color-amber)' : 'var(--color-navy)',
                    opacity: peaks ? 0.85 : 0.25,
                  }}
                  animate={
                    mic.recording
                      ? { height: [6, 10 + Math.random() * 36, 6] }
                      : { height: Math.max(4, p * 56) }
                  }
                  transition={
                    mic.recording
                      ? { duration: 0.6 + Math.random() * 0.5, repeat: Infinity, delay: i * 0.012 }
                      : { duration: 0.4 }
                  }
                />
              ))}
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-2.5">
              {!mic.recording ? (
                <button
                  type="button"
                  disabled={busy}
                  onClick={mic.start}
                  className="cursor-pointer rounded-full bg-navy px-5 py-2.5 text-[13px] font-medium text-white transition hover:bg-navy-dark disabled:opacity-60"
                >
                  ● Start recording
                </button>
              ) : (
                <button
                  type="button"
                  onClick={stopAndSend}
                  className="cursor-pointer rounded-full px-5 py-2.5 text-[13px] font-medium text-white transition"
                  style={{ background: 'var(--color-status-severe)' }}
                >
                  ■ Stop ({mic.seconds.toFixed(1)}s)
                </button>
              )}
              {peaks && !mic.recording && (
                <button
                  type="button"
                  onClick={() => {
                    setPeaks(null)
                    onResult(null)
                    mic.start()
                  }}
                  className="cursor-pointer rounded-full border border-line-3 px-5 py-2.5 text-[13px] transition hover:border-navy"
                >
                  Re-record
                </button>
              )}
              <span className="font-mono text-[10.5px] text-faint">
                aim for 3–5 seconds
              </span>
            </div>
          </>
        ) : (
          <>
            <input
              ref={fileRef}
              type="file"
              accept="audio/wav,audio/x-wav"
              onChange={onFile}
              className="hidden"
            />
            <div
              onClick={() => fileRef.current?.click()}
              className="flex h-32 cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-line-3 bg-surface-2 transition hover:border-navy"
            >
              <span className="text-3xl opacity-40">🎵</span>
              <span className="font-mono text-[11px] text-faint">Click to choose a .wav</span>
            </div>
          </>
        )}

        <AnimatePresence>
          {(mic.error || error) && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              className="mt-3 overflow-hidden"
            >
              <p
                className="rounded-xl border px-3.5 py-2.5 font-mono text-[11px] leading-relaxed"
                style={{
                  borderColor: 'var(--color-status-moderate)',
                  color: 'var(--color-status-moderate)',
                  background: 'rgba(196,106,59,0.07)',
                }}
              >
                {mic.error || error}
              </p>
            </motion.div>
          )}
        </AnimatePresence>

        {busy && (
          <p className="mt-3 font-mono text-[11px] text-muted">Extracting acoustic signals…</p>
        )}
      </div>

      {result && <ExtractionSummary result={result} kind="audio" />}

      <button
        type="button"
        onClick={onSkip}
        className="cursor-pointer font-mono text-[11px] text-muted underline-offset-4 transition hover:text-navy hover:underline"
      >
        Skip this step — the four acoustic features will be imputed
      </button>
    </div>
  )
}
