import { useEffect, useMemo, useState } from 'react'
import Nav from './components/Nav'
import Hero from './components/Hero'
import Mascot, { MASCOT_LINES, TOUR } from './components/Mascot'
import Wizard from './pages/Wizard'
import Results from './pages/Results'
import { getHealth } from './api/client'

// Wizard step index -> the stage id the guide's chat context is keyed on.
const STAGE_BY_STEP = { 1: 'self', 2: 'digital', 3: 'vision', 4: 'audio', running: 'running' }

// Which scripted mascot line each view opens on. The wizard overrides it per
// step via onStepChange, so it only needs an entry point.
const LINE_ON_ENTER = { hero: 'welcome', results: 'results', assess: 1 }

export default function App() {
  const [view, setView] = useState('hero')
  const [health, setHealth] = useState(null)
  const [payload, setPayload] = useState(null)
  const [mascotKey, setMascotKey] = useState('welcome')
  const [tour, setTour] = useState({ active: false, step: 0 })

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  const navigate = (next) => {
    setView(next)
    setTour({ active: false, step: 0 })
    setMascotKey(LINE_ON_ENTER[next] ?? 1)
  }

  const complete = (result) => {
    setPayload(result)
    setView('results')
    setMascotKey('results')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  // What the guide knows about where you are. On the results page she also gets
  // the classification and scores, so her answers are about *your* screening
  // rather than the platform in the abstract.
  const guideContext = useMemo(() => {
    const stage = view === 'assess' ? (STAGE_BY_STEP[mascotKey] ?? 'self') : view

    if (view !== 'results' || !payload) return { stage }

    const pa = payload.primary_assessment ?? {}
    return {
      stage,
      status: pa.mental_health_status,
      confidence: pa.confidence_adjusted ?? pa.confidence,
      scores: pa.severity_scores ?? {},
    }
  }, [view, mascotKey, payload])

  return (
    <div className="relative min-h-screen w-full overflow-x-hidden bg-canvas">
      {/* Hero's ambient wash, carried across every view */}
      <div
        className="pointer-events-none fixed inset-0 z-0"
        style={{
          background:
            'radial-gradient(720px 520px at 82% -8%, rgba(51,54,110,0.10), rgba(51,54,110,0) 70%), radial-gradient(600px 460px at 6% 108%, rgba(217,138,61,0.07), rgba(217,138,61,0) 72%)',
        }}
      />

      <Nav view={view} onNavigate={navigate} health={health} />

      {view === 'hero' && (
        <Hero
          onStart={() => navigate('assess')}
          onTour={() => setTour({ active: true, step: 0 })}
          tourStep={tour.active ? tour.step : null}
        />
      )}

      {view === 'assess' && (
        <Wizard
          onComplete={complete}
          onStepChange={(s) => setMascotKey(s === 'running' ? 'running' : s)}
        />
      )}

      {view === 'results' && (
        <Results payload={payload} onRestart={() => navigate('assess')} />
      )}

      <Mascot
        line={MASCOT_LINES[mascotKey]}
        context={guideContext}
        tour={tour}
        onTourNext={() =>
          setTour((t) => ({ active: true, step: Math.min(t.step + 1, TOUR.length - 1) }))
        }
        onTourEnd={() => setTour({ active: false, step: 0 })}
      />
    </div>
  )
}
