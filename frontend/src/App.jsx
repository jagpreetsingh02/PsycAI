import { useEffect, useState } from 'react'
import Nav from './components/Nav'
import Hero from './components/Hero'
import Mascot, { MASCOT_LINES } from './components/Mascot'
import Wizard from './pages/Wizard'
import Results from './pages/Results'
import { getHealth } from './api/client'

export default function App() {
  const [view, setView] = useState('hero')
  const [health, setHealth] = useState(null)
  const [payload, setPayload] = useState(null)
  const [mascotKey, setMascotKey] = useState('welcome')

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  const navigate = (next) => {
    setView(next)
    setMascotKey(next === 'hero' ? 'welcome' : next === 'results' ? 'results' : 1)
  }

  const complete = (result) => {
    setPayload(result)
    setView('results')
    setMascotKey('results')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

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

      {view === 'hero' && <Hero onStart={() => navigate('assess')} />}

      {view === 'assess' && (
        <Wizard
          onComplete={complete}
          onStepChange={(s) => setMascotKey(s === 'running' ? 'running' : s)}
        />
      )}

      {view === 'results' && (
        <Results payload={payload} onRestart={() => navigate('assess')} />
      )}

      <Mascot line={MASCOT_LINES[mascotKey]} />
    </div>
  )
}
