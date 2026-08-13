// MediaRecorder produces webm/opus, which librosa (via libsndfile) cannot read.
// The mic recording is therefore decoded in the browser and re-encoded as
// 16-bit mono PCM WAV at the sample rate the speech model expects.

/** Decode any browser-recorded blob into an AudioBuffer. */
async function decode(blob) {
  const Ctx = window.AudioContext || window.webkitAudioContext
  const ctx = new Ctx()
  const buffer = await blob.arrayBuffer()
  try {
    // Wire both the callback and promise forms: some WebKit builds resolve
    // one and reject/hang the other for the identical bytes, so a plain
    // `await ctx.decodeAudioData(buffer)` can throw "Unable to decode audio
    // data" on a clip the callback form decodes fine.
    return await new Promise((resolve, reject) => {
      const maybePromise = ctx.decodeAudioData(buffer, resolve, reject)
      if (maybePromise && typeof maybePromise.then === 'function') {
        maybePromise.then(resolve, reject)
      }
    })
  } finally {
    ctx.close()
  }
}

/** Naive linear resample to the target rate, mixing down to mono. */
function toMono(buffer, targetRate) {
  const channels = buffer.numberOfChannels
  const src = buffer.getChannelData(0)
  let mixed = src
  if (channels > 1) {
    mixed = new Float32Array(src.length)
    for (let c = 0; c < channels; c++) {
      const data = buffer.getChannelData(c)
      for (let i = 0; i < data.length; i++) mixed[i] += data[i] / channels
    }
  }
  if (buffer.sampleRate === targetRate) return mixed

  const ratio = buffer.sampleRate / targetRate
  const out = new Float32Array(Math.floor(mixed.length / ratio))
  for (let i = 0; i < out.length; i++) {
    const pos = i * ratio
    const lo = Math.floor(pos)
    const hi = Math.min(lo + 1, mixed.length - 1)
    out[i] = mixed[lo] + (mixed[hi] - mixed[lo]) * (pos - lo)
  }
  return out
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const str = (offset, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i))
  }

  str(0, 'RIFF')
  view.setUint32(4, 36 + samples.length * 2, true)
  str(8, 'WAVE')
  str(12, 'fmt ')
  view.setUint32(16, 16, true) // PCM chunk size
  view.setUint16(20, 1, true) // format = PCM
  view.setUint16(22, 1, true) // mono
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true) // byte rate
  view.setUint16(32, 2, true) // block align
  view.setUint16(34, 16, true) // bits per sample
  str(36, 'data')
  view.setUint32(40, samples.length * 2, true)

  let offset = 44
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return new Blob([view], { type: 'audio/wav' })
}

/** Recorded blob -> 16 kHz mono WAV blob the backend can decode. */
export async function toWav(blob, sampleRate = 16000) {
  const decoded = await decode(blob)
  return encodeWav(toMono(decoded, sampleRate), sampleRate)
}

/** Peak-normalised waveform bars for a preview, from a recorded blob. */
export async function waveformPeaks(blob, bars = 48) {
  const decoded = await decode(blob)
  const data = decoded.getChannelData(0)
  const size = Math.floor(data.length / bars) || 1
  const peaks = []
  for (let i = 0; i < bars; i++) {
    let peak = 0
    for (let j = 0; j < size; j++) peak = Math.max(peak, Math.abs(data[i * size + j] || 0))
    peaks.push(peak)
  }
  const max = Math.max(...peaks, 0.01)
  return peaks.map((p) => p / max)
}
