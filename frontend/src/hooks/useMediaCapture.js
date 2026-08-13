// Webcam and microphone capture.
//
// Permission failures are surfaced as a readable message rather than a thrown
// DOMException, so each step can show a dialog and fall back to file upload.

import { useCallback, useEffect, useRef, useState } from 'react'
import { toWav } from '../lib/wav'

function permissionMessage(err) {
  switch (err?.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Permission denied. Allow access in your browser’s site settings, or upload a file instead.'
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'No device found. Connect one, or upload a file instead.'
    case 'NotReadableError':
      return 'The device is in use by another application. Close it and try again.'
    default:
      return err?.message || 'Could not start capture. Upload a file instead.'
  }
}

/** Webcam preview + single snapshot or a timed frame burst. */
export function useWebcam() {
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const [active, setActive] = useState(false)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setActive(false)
  }, [])

  useEffect(() => stop, [stop])

  const start = useCallback(async () => {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play().catch(() => {})
      }
      setActive(true)
    } catch (err) {
      setError(permissionMessage(err))
    }
  }, [])

  const grabFrame = useCallback(async () => {
    const video = videoRef.current
    if (!video || !video.videoWidth) return null
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvas.getContext('2d').drawImage(video, 0, 0)
    return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'))
  }, [])

  /**
   * Capture `count` frames across `seconds`. A burst is what makes
   * Eye_Blink_Rate and Head_Motion_Index *measured* rather than proxies.
   */
  const captureBurst = useCallback(
    async (seconds = 4, count = 12, onProgress) => {
      setBusy(true)
      const frames = []
      const started = performance.now()
      try {
        for (let i = 0; i < count; i++) {
          const frame = await grabFrame()
          if (frame) frames.push(frame)
          onProgress?.((i + 1) / count)
          if (i < count - 1) {
            await new Promise((r) => setTimeout(r, (seconds * 1000) / count))
          }
        }
      } finally {
        setBusy(false)
      }
      return { frames, durationS: (performance.now() - started) / 1000 }
    },
    [grabFrame],
  )

  return { videoRef, active, error, busy, start, stop, grabFrame, captureBurst, setError }
}

// Preferred, in order: codecs `decodeAudioData` can reliably read back on the
// same browser that recorded them. Leaving `mimeType` unset hands the choice
// to the browser, which has picked containers its own decoder then rejects.
const PREFERRED_MIME_TYPES = [
  'audio/webm;codecs=opus',
  'audio/ogg;codecs=opus',
  'audio/webm',
  'audio/mp4',
]

function pickMimeType() {
  if (typeof MediaRecorder === 'undefined' || !MediaRecorder.isTypeSupported) return undefined
  return PREFERRED_MIME_TYPES.find((t) => MediaRecorder.isTypeSupported(t))
}

/** Microphone recording, re-encoded to WAV for the backend. */
export function useMicrophone() {
  const recorderRef = useRef(null)
  const chunksRef = useRef([])
  const streamRef = useRef(null)
  const [recording, setRecording] = useState(false)
  const [error, setError] = useState(null)
  const [seconds, setSeconds] = useState(0)
  const timer = useRef(null)

  const cleanup = useCallback(() => {
    clearInterval(timer.current)
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
  }, [])

  useEffect(() => cleanup, [cleanup])

  const start = useCallback(async () => {
    setError(null)
    setSeconds(0)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream
      chunksRef.current = []
      const mimeType = pickMimeType()
      const rec = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream)
      rec.ondataavailable = (e) => e.data.size && chunksRef.current.push(e.data)
      rec.start()
      recorderRef.current = rec
      setRecording(true)
      timer.current = setInterval(() => setSeconds((s) => s + 0.1), 100)
    } catch (err) {
      setError(permissionMessage(err))
    }
  }, [])

  const stop = useCallback(
    () =>
      new Promise((resolve) => {
        const rec = recorderRef.current
        if (!rec || rec.state === 'inactive') return resolve(null)
        rec.onstop = async () => {
          clearInterval(timer.current)
          setRecording(false)
          const raw = new Blob(chunksRef.current, { type: rec.mimeType })
          cleanup()
          try {
            resolve(await toWav(raw))
          } catch (err) {
            setError(`Could not encode the recording: ${err.message}`)
            resolve(null)
          }
        }
        rec.stop()
      }),
    [cleanup],
  )

  return { recording, error, seconds, start, stop, setError }
}
