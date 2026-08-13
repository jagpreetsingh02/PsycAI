// Step 3 — vision. Upload a still, or open the webcam and record a short burst.
//
// A burst is materially better: a single frame cannot yield a blink *rate*, and
// the backend flags that as `static_proxy`. The UI says so before you choose.

import { useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { useWebcam } from '../../hooks/useMediaCapture'
import { extractVision } from '../../api/client'
import ExtractionSummary from '../ExtractionSummary'

export default function Step3Vision({ result, onResult, onSkip }) {
  const [mode, setMode] = useState('camera')
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState(null)
  const [preview, setPreview] = useState(null)
  const fileRef = useRef(null)
  const cam = useWebcam()

  const send = async (blobs, durationS) => {
    setBusy(true)
    setError(null)
    try {
      onResult(await extractVision(blobs, durationS))
    } catch (err) {
      setError(err.message ?? 'Extraction failed.')
    } finally {
      setBusy(false)
      setProgress(0)
    }
  }

  const onFile = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setPreview(URL.createObjectURL(file))
    await send([file], null)
  }

  const recordBurst = async () => {
    setError(null)
    const { frames, durationS } = await cam.captureBurst(4, 12, setProgress)
    if (!frames.length) return setError('Could not read frames from the camera.')
    setPreview(URL.createObjectURL(frames[0]))
    cam.stop()
    await send(frames, durationS)
  }

  const snapStill = async () => {
    const frame = await cam.grabFrame()
    if (!frame) return setError('Could not read a frame from the camera.')
    setPreview(URL.createObjectURL(frame))
    cam.stop()
    await send([frame], null)
  }

  return (
    <div className="space-y-5">
      <div className="flex gap-2">
        {[
          ['camera', '📷 Use camera'],
          ['upload', '⬆ Upload a photo'],
        ].map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => {
              setMode(id)
              setError(null)
              if (id === 'upload') cam.stop()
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
        {mode === 'camera' ? (
          <>
            <div className="relative overflow-hidden rounded-xl border border-line bg-ink/5">
              <video
                ref={cam.videoRef}
                muted
                playsInline
                className="aspect-[4/3] w-full object-cover"
                style={{ transform: 'scaleX(-1)', display: cam.active ? 'block' : 'none' }}
              />
              {!cam.active && (
                <div className="flex aspect-[4/3] w-full flex-col items-center justify-center gap-3">
                  {preview ? (
                    <img src={preview} alt="Captured frame" className="h-full w-full object-cover" />
                  ) : (
                    <>
                      <span className="text-3xl opacity-40">📷</span>
                      <span className="font-mono text-[11px] text-faint">Camera is off</span>
                    </>
                  )}
                </div>
              )}
              {cam.busy && (
                <div className="absolute inset-x-0 bottom-0 h-1 bg-line-2">
                  <motion.div
                    className="h-full bg-amber"
                    animate={{ width: `${progress * 100}%` }}
                    transition={{ duration: 0.2 }}
                  />
                </div>
              )}
            </div>

            <div className="mt-4 flex flex-wrap gap-2.5">
              {!cam.active ? (
                <button
                  type="button"
                  onClick={cam.start}
                  className="cursor-pointer rounded-full bg-navy px-5 py-2.5 text-[13px] font-medium text-white transition hover:bg-navy-dark"
                >
                  Open camera
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    disabled={cam.busy || busy}
                    onClick={recordBurst}
                    className="cursor-pointer rounded-full bg-navy px-5 py-2.5 text-[13px] font-medium text-white transition hover:bg-navy-dark disabled:opacity-60"
                  >
                    {cam.busy ? 'Recording…' : '● Record 4s burst'}
                  </button>
                  <button
                    type="button"
                    disabled={cam.busy || busy}
                    onClick={snapStill}
                    className="cursor-pointer rounded-full border border-line-3 px-5 py-2.5 text-[13px] transition hover:border-navy disabled:opacity-60"
                  >
                    Snap single frame
                  </button>
                  <button
                    type="button"
                    onClick={cam.stop}
                    className="cursor-pointer rounded-full px-3 py-2.5 font-mono text-[11px] text-muted transition hover:text-navy"
                  >
                    stop
                  </button>
                </>
              )}
              {preview && !cam.active && (
                <button
                  type="button"
                  onClick={() => {
                    setPreview(null)
                    onResult(null)
                    cam.start()
                  }}
                  className="cursor-pointer rounded-full border border-line-3 px-5 py-2.5 text-[13px] transition hover:border-navy"
                >
                  Re-take
                </button>
              )}
            </div>
            <p className="mt-3 font-mono text-[10.5px] leading-relaxed text-faint">
              A 4-second burst measures blink rate and head motion. A single frame
              can only estimate them — the result is labelled “estimated”.
            </p>
          </>
        ) : (
          <>
            <input
              ref={fileRef}
              type="file"
              accept="image/png,image/jpeg"
              onChange={onFile}
              className="hidden"
            />
            <div
              onClick={() => fileRef.current?.click()}
              className="flex aspect-[4/3] w-full cursor-pointer flex-col items-center justify-center gap-3 overflow-hidden rounded-xl border border-dashed border-line-3 bg-surface-2 transition hover:border-navy"
            >
              {preview ? (
                <img src={preview} alt="Uploaded" className="h-full w-full object-cover" />
              ) : (
                <>
                  <span className="text-3xl opacity-40">🖼</span>
                  <span className="font-mono text-[11px] text-faint">
                    Click to choose a .jpg or .png
                  </span>
                </>
              )}
            </div>
          </>
        )}

        <AnimatePresence>
          {(cam.error || error) && (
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
                {cam.error || error}
              </p>
            </motion.div>
          )}
        </AnimatePresence>

        {busy && (
          <p className="mt-3 font-mono text-[11px] text-muted">Extracting facial signals…</p>
        )}
      </div>

      {result && <ExtractionSummary result={result} kind="vision" />}

      <button
        type="button"
        onClick={onSkip}
        className="cursor-pointer font-mono text-[11px] text-muted underline-offset-4 transition hover:text-navy hover:underline"
      >
        Skip this step — the four facial features will be imputed
      </button>
    </div>
  )
}
