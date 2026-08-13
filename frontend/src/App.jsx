import { useEffect, useState } from 'react'
import Nav from './components/Nav'
import Hero from './components/Hero'
import AssessmentForm from './components/AssessmentForm'
import ResultsPage from './components/ResultsPage'
import { getHealth, predictFusion, predictTabular } from './api/client'

export default function App() {
  const [view, setView] = useState('hero')
  const [health, setHealth] = useState(null)
  const [features, setFeatures] = useState(null)
  const [tabular, setTabular] = useState(null)
  const [fusion, setFusion] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // Feature list and class order are authoritative on the backend.
  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  const groups = health?.models?.fusion?.features ? groupFrom(health) : null
  const classOrder = health?.models?.fusion?.class_order ?? null

  const run = async (values) => {
    setLoading(true)
    setError(null)
    try {
      // Both models score the same row; fusion is the headline, GBM corroborates.
      const [f, t] = await Promise.allSettled([
        predictFusion(values),
        predictTabular(values),
      ])
      if (f.status === 'rejected' && t.status === 'rejected') throw f.reason

      setFusion(f.status === 'fulfilled' ? f.value : null)
      setTabular(t.status === 'fulfilled' ? t.value : null)
      setFeatures(values)
      setView('results')
    } catch (err) {
      setError(err.message ?? 'Screening failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="relative min-h-screen w-full overflow-hidden bg-canvas">
      {/* Hero's ambient wash */}
      <div
        className="pointer-events-none absolute inset-0 z-0"
        style={{
          background:
            'radial-gradient(720px 520px at 82% -8%, rgba(51,54,110,0.10), rgba(51,54,110,0) 70%), radial-gradient(600px 460px at 6% 108%, rgba(217,138,61,0.07), rgba(217,138,61,0) 72%)',
        }}
      />

      <Nav view={view} onNavigate={setView} health={health} />

      {view === 'hero' && <Hero onStart={() => setView('assess')} />}

      {view === 'assess' && (
        <AssessmentForm groups={groups} onSubmit={run} loading={loading} error={error} />
      )}

      {view === 'results' && (
        <ResultsPage
          features={features}
          tabular={tabular}
          fusion={fusion}
          classOrder={classOrder}
          onRestart={() => setView('assess')}
        />
      )}
    </div>
  )
}

// /health reports a flat feature list; regroup it by modality for the form.
function groupFrom(health) {
  const flat = health.models.fusion.features
  const sizes = { behavioral: 6, facial: 4, acoustic: 4, physiological: 4 }
  const out = {}
  let i = 0
  for (const [name, n] of Object.entries(sizes)) {
    out[name] = flat.slice(i, i + n)
    i += n
  }
  return i === flat.length ? out : null
}
