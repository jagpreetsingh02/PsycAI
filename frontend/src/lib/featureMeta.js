// Display metadata for the 18 parameters.
//
// The authoritative feature list, ordering and modality grouping live in the
// artifacts and reach the app through /health and the /assess payload — this
// file only carries how each parameter is *named and worded* on screen.
//
// `fallback` is the offline explanation shown in an "i" popover before (or
// instead of) the Groq call to /api/tooltip. It mirrors the backend's
// feature_catalog so the panel is never empty when GROQ_API_KEY is unset.

export const FEATURE_META = {
  // behavioral
  Sleep_Quality: {
    label: 'Sleep quality',
    unit: '1–5',
    fallback:
      'How well you have been sleeping over the past two weeks, on a five-point scale. Sleep is one of the earliest things to shift when stress builds.',
  },
  Social_Engagement: {
    label: 'Social engagement',
    unit: '1–5',
    fallback:
      'How much time you have been spending around other people. Pulling back from company is a common early signal.',
  },
  Daily_App_Usage_Min: {
    label: 'Daily app usage',
    unit: 'min',
    fallback:
      'Total minutes of phone activity in a day. Both unusually high and unusually low use can be informative.',
  },
  Typing_Speed_WPM: {
    label: 'Typing speed',
    unit: 'wpm',
    fallback:
      'Your typing rate, measured live in the app. Slowed movement and reaction — psychomotor slowing — tends to pull it down.',
  },
  Session_Frequency: {
    label: 'Session frequency',
    unit: '/day',
    fallback:
      'How many separate times a day you pick up your device. Frequent short checks can track restlessness.',
  },
  Idle_Time_Min: {
    label: 'Idle time',
    unit: 'min',
    fallback:
      'Minutes your device is on but unused. It is a rough proxy for disengagement or difficulty starting things.',
  },

  // facial
  Facial_Emotion_Variance: {
    label: 'Expression variability',
    unit: '0–1',
    fallback:
      'How much your facial expression changes across the captured frames. A flat, unchanging face scores low — clinicians call that blunted affect.',
  },
  Eye_Blink_Rate: {
    label: 'Blink rate',
    unit: '/min',
    fallback:
      'Blinks per minute, counted from how far your eyelids close between frames (the eye aspect ratio). Blink rate shifts with tension and fatigue.',
  },
  Smile_Intensity: {
    label: 'Smile intensity',
    unit: '0–1',
    fallback:
      'How pronounced the smile shape is, from the width and lift of the mouth landmarks. It is a measure of shape, not of mood.',
  },
  Head_Motion_Index: {
    label: 'Head motion',
    unit: '0–1',
    fallback:
      'How much your head shifts between frames. Both unusual stillness and constant movement carry information.',
  },

  // acoustic
  MFCC_Mean: {
    label: 'Voice timbre',
    unit: 'MFCC',
    fallback:
      'The average Mel-Frequency Cepstral Coefficient — a compact numeric summary of the "colour" of your voice, the part that makes it sound bright or dull.',
  },
  MFCC_Variance: {
    label: 'Timbre variability',
    unit: 'MFCC',
    fallback:
      'How much your vocal colour changes while you speak. A flat, monotone delivery scores low.',
  },
  Pitch_Mean: {
    label: 'Average pitch',
    unit: 'Hz',
    fallback:
      'The average fundamental frequency of your voice — how high or low it sits. Tension often raises it.',
  },
  Speech_Rate: {
    label: 'Speech rate',
    unit: 'syl/s',
    fallback:
      'How quickly you produce speech, estimated from the energy pattern of the recording. Both rushing and slowing are meaningful.',
  },

  // physiological
  Heart_Rate_BPM: {
    label: 'Resting heart rate',
    unit: 'bpm',
    fallback:
      'Your beats per minute at rest, from a wearable. A raised resting rate is one of the body’s clearer stress signals.',
  },
  HRV_Index: {
    label: 'Heart rate variability',
    unit: 'index',
    fallback:
      'How much the gap between heartbeats varies. Counter-intuitively, more variation is usually better — it means your nervous system is recovering well.',
  },
  Skin_Temperature: {
    label: 'Skin temperature',
    unit: '°C',
    fallback:
      'Skin temperature at the surface, from a wearable. It drifts with circulation, which stress affects.',
  },
  GSR_Level: {
    label: 'Skin conductance',
    unit: 'µS',
    fallback:
      'Galvanic skin response — tiny changes in sweat-gland activity that track arousal. It rises before you consciously feel tense.',
  },
}

/** Display label for a parameter, falling back to a de-underscored name. */
export const featureLabel = (name) =>
  FEATURE_META[name]?.label ?? String(name).replace(/_/g, ' ')

/** Display unit, or an empty string. */
export const featureUnit = (name) => FEATURE_META[name]?.unit ?? ''

/** Offline explanation used until (or instead of) the Groq tooltip. */
export const featureFallback = (name) =>
  FEATURE_META[name]?.fallback ??
  'One of the eighteen signals the screening model reads.'
