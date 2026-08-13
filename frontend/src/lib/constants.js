// Shared display constants.
//
// The feature list and class order are authoritative on the backend (they come
// out of the artifacts' meta files); App.jsx pulls them from /health at startup
// and only falls back to FEATURE_GROUPS below if that call fails. Keep this in
// sync with fusion_meta.json["groups"].

export const FEATURE_GROUPS = {
  behavioral: [
    'Sleep_Quality',
    'Social_Engagement',
    'Daily_App_Usage_Min',
    'Typing_Speed_WPM',
    'Session_Frequency',
    'Idle_Time_Min',
  ],
  facial: [
    'Facial_Emotion_Variance',
    'Eye_Blink_Rate',
    'Smile_Intensity',
    'Head_Motion_Index',
  ],
  acoustic: ['MFCC_Mean', 'MFCC_Variance', 'Pitch_Mean', 'Speech_Rate'],
  physiological: ['Heart_Rate_BPM', 'HRV_Index', 'Skin_Temperature', 'GSR_Level'],
}

// Training-set means, recovered from feature_scaler.mean_ in
// fusion_scalers.pkl. Used to prefill the form with a real, in-distribution row.
export const EXAMPLE_ROW = {
  Sleep_Quality: 2.9931,
  Social_Engagement: 2.9562,
  Daily_App_Usage_Min: 251.2153,
  Typing_Speed_WPM: 53.3431,
  Session_Frequency: 10.0534,
  Idle_Time_Min: 92.1334,
  Facial_Emotion_Variance: 0.5496,
  Eye_Blink_Rate: 21.9506,
  Smile_Intensity: 0.4977,
  Head_Motion_Index: 0.5006,
  MFCC_Mean: -0.1645,
  MFCC_Variance: 15.3838,
  Pitch_Mean: 190.7478,
  Speech_Rate: 4.0034,
  Heart_Rate_BPM: 86.8456,
  HRV_Index: 55.4389,
  Skin_Temperature: 34.5003,
  GSR_Level: 2.5238,
}

export const STATUS_COLOR = {
  Healthy: 'var(--color-status-healthy)',
  Mild_Stress: 'var(--color-status-mild)',
  Moderate_Stress: 'var(--color-status-moderate)',
  Severe_Stress: 'var(--color-status-severe)',
}

export const STATUS_EMOJI = {
  Healthy: '😊',
  Mild_Stress: '😟',
  Moderate_Stress: '😰',
  Severe_Stress: '😭',
}

// Faster, more insistent pulse as severity climbs.
export const STATUS_PULSE = {
  Healthy: 2.8,
  Mild_Stress: 2.2,
  Moderate_Stress: 1.5,
  Severe_Stress: 0.9,
}

export const MODALITY_COLOR = {
  behavioral_physiological: 'var(--color-mod-behavioral)',
  speech: 'var(--color-mod-acoustic)',
  behavioral: 'var(--color-mod-behavioral)',
  facial: 'var(--color-mod-facial)',
  acoustic: 'var(--color-mod-acoustic)',
  physiological: 'var(--color-mod-physiological)',
}

export const MODALITY_EMOJI = {
  behavioral_physiological: '🧠',
  speech: '🎤',
  behavioral: '🧠',
  facial: '😊',
  acoustic: '🎤',
  physiological: '❤️',
}

// Scale maxima, mirroring backend config.SEVERITY_MAX.
export const SEVERITY = [
  { key: 'Depression_Score', letter: 'D', label: 'Depression', max: 34, color: 'var(--color-sev-d)' },
  { key: 'Anxiety_Score', letter: 'A', label: 'Anxiety', max: 24, color: 'var(--color-sev-a)' },
  { key: 'Stress_Score', letter: 'S', label: 'Stress', max: 39, color: 'var(--color-sev-s)' },
]

// Confidence fusion emits snake_case modality keys; render them readably.
export const prettyModality = (m) =>
  ({ behavioral_physiological: 'behavioral + physiological' })[m] ?? m

export const prettyStatus = (s) => (s ?? '').replace(/_/g, ' ')

// The regressors are unconstrained and can predict slightly outside the scale,
// which would otherwise overfill or invert a gauge arc.
export const clamp01 = (n) => Math.min(1, Math.max(0, n))
