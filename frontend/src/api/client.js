// Thin wrapper over the PsycAI backend.
//
// Several endpoints are still stubs returning 501. `ApiError` carries the
// status so callers can tell "not built yet" (501) apart from "model failed to
// load" (503) and render the right empty state instead of an error.

const BASE = import.meta.env.VITE_API_BASE ?? '/api'

export class ApiError extends Error {
  constructor(status, detail) {
    super(typeof detail === 'string' ? detail : JSON.stringify(detail))
    this.status = status
    this.detail = detail
    this.notImplemented = status === 501
    this.unavailable = status === 503
  }
}

async function request(path, options = {}) {
  let res
  try {
    res = await fetch(`${BASE}${path}`, options)
  } catch (cause) {
    throw new ApiError(0, `Cannot reach the API at ${BASE}. Is the backend running?`)
  }

  const text = await res.text()
  let body
  try {
    body = text ? JSON.parse(text) : null
  } catch {
    body = text
  }

  if (!res.ok) {
    throw new ApiError(res.status, body?.detail ?? body ?? res.statusText)
  }
  return body
}

const postJson = (path, payload) =>
  request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

export const getHealth = () => request('/health')

export const predictTabular = (features) => postJson('/predict/tabular', { features })

export const predictFusion = (features) => postJson('/predict/fusion', { features })

export const generateReport = (assessment, evidence) =>
  postJson('/report', { assessment, evidence })

export const explainShap = (features) => postJson('/explain/shap', { features })

export const explainGradcam = (file) => {
  const form = new FormData()
  form.append('file', file)
  return request('/explain/gradcam', { method: 'POST', body: form })
}

/**
 * Vision extraction. Pass one frame for a still, or a burst plus the wall-clock
 * seconds it spans — only a burst can yield a *measured* blink rate.
 */
export const extractVision = (blobs, durationS) => {
  const form = new FormData()
  blobs.forEach((b, i) => form.append('files', b, `frame${i}.png`))
  if (durationS != null) form.append('duration_s', String(durationS))
  return request('/extract/vision', { method: 'POST', body: form })
}

export const extractAudio = (blob) => {
  const form = new FormData()
  form.append('file', blob, 'clip.wav')
  return request('/extract/audio', { method: 'POST', body: form })
}

/** The orchestrator: collected features + extraction results -> full payload. */
export const assess = ({ features, vision, audio, includeReport = true }) =>
  postJson('/assess', { features, vision, audio, include_report: includeReport })

// ---------------------------------------------------------------------------
// The three Groq-proxied guide endpoints. The browser never holds the API key,
// never names a model, and never sends a system prompt — the backend owns the
// persona. All three answer 503 when GROQ_API_KEY is unset and 429 when the
// per-IP window is exhausted; callers fall back to static copy rather than
// surfacing an error.
// ---------------------------------------------------------------------------

/** One conversational turn from the guide. `messages` is user/assistant only. */
export const chatWithGuide = (messages, context) =>
  postJson('/chat', { messages, context })

/** Plain-language explanation of one of the 18 parameters, for its "i" button. */
export const fetchTooltip = (feature, value) =>
  postJson('/tooltip', { feature, value: value ?? null })

/** The empathetic, user-facing read of a finished assessment. */
export const fetchReportSummary = ({ assessment, evidence, parameters }) =>
  postJson('/report-summary', { assessment, evidence, parameters })
