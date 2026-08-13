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

/** The retrained 21-feature classifier: 18 markers + the three severity scores. */
export const predictTabular = ({ features, depression, anxiety, stress }) =>
  postJson('/predict/tabular', {
    features,
    depression_score: depression,
    anxiety_score: anxiety,
    stress_score: stress,
  })

/** Same inputs, plus SHAP. Carries a `warning` about where its accuracy comes from. */
export const featureShapDemo = ({ features, depression, anxiety, stress }) =>
  postJson('/demo/feature-shap', {
    features,
    depression_score: depression,
    anxiety_score: anxiety,
    stress_score: stress,
  })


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
/**
 * The orchestrator. The classification comes from a DASS-style threshold on the
 * D+A+S composite; the 18 markers ride along as contextual evidence only.
 *
 * The response is normalised into the shape the results components read, so a
 * backend field rename does not ripple through every component.
 */
export const assess = async ({
  depression,
  anxiety,
  stress,
  contextFeatures = {},
  vision,
  audio,
  includeReport = true,
}) => {
  const raw = await postJson('/assess', {
    depression_score: depression,
    anxiety_score: anxiety,
    stress_score: stress,
    context_features: contextFeatures,
    vision,
    audio,
    include_report: includeReport,
  })
  return normalizeAssess(raw)
}

function normalizeAssess(raw) {
  const pa = raw.primary_assessment ?? {}
  const probs = pa.class_probabilities ?? {}
  const confidence = probs[pa.mental_health_status] ?? 0

  return {
    ...raw,
    primary_assessment: { ...pa, confidence, confidence_adjusted: confidence },
    // Components read the weights from evidence_streams; the endpoint returns
    // them at the top level.
    evidence_streams: {
      ...(raw.evidence_streams ?? {}),
      modality_weights: raw.modality_weights ?? {},
    },
    feature_provenance: raw.context_features ?? {},
    // Real SHAP again now that the 21-feature classifier decides the status.
    // Expect Depression/Anxiety/Stress to top the list — they are user-entered,
    // so their attribution is bookkeeping, not insight.
    explainability: raw.explainability ?? {},
    imputed_features: raw.imputed_features ?? [],
  }
}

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
