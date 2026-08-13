// Nav lifted from the hero: ring-and-dot mark, Newsreader wordmark, pill CTA.

export default function Nav({ view, onNavigate, health }) {
  const links = [
    { id: 'hero', label: 'Overview' },
    { id: 'assess', label: 'Assessment' },
    { id: 'results', label: 'Results' },
  ]

  return (
    <nav className="relative z-10 mx-auto flex max-w-[1240px] items-center justify-between gap-8 px-6 py-[26px] sm:px-10">
      <button
        onClick={() => onNavigate('hero')}
        className="flex cursor-pointer items-center gap-2.5"
      >
        <span className="flex h-[26px] w-[26px] items-center justify-center rounded-full border-[1.5px] border-navy">
          <span className="h-[9px] w-[9px] rounded-full bg-navy" />
        </span>
        <span className="font-display text-[27px] tracking-[-0.6px] text-ink">PsycAI</span>
      </button>

      <div className="hidden items-center gap-[30px] md:flex">
        {links.map((l) => (
          <button
            key={l.id}
            onClick={() => onNavigate(l.id)}
            className="cursor-pointer text-sm transition-colors"
            style={{ color: view === l.id ? 'var(--color-ink)' : 'var(--color-muted)' }}
          >
            {l.label}
          </button>
        ))}
      </div>

      <div className="flex items-center gap-3.5">
        {health && (
          <span className="hidden items-center gap-2 sm:flex">
            <span
              className="psyc-breathe h-1.5 w-1.5 rounded-full"
              style={{
                background:
                  health.status === 'ok'
                    ? 'var(--color-status-healthy)'
                    : 'var(--color-status-moderate)',
              }}
            />
            <span className="font-mono text-[10.5px] tracking-[0.08em] text-muted">
              {Object.values(health.models).filter((m) => m.loaded).length} /{' '}
              {Object.keys(health.models).length} models
            </span>
          </span>
        )}
        <button
          onClick={() => onNavigate('assess')}
          className="cursor-pointer rounded-full bg-navy px-[22px] py-[11px] text-sm font-medium text-white transition hover:scale-[1.03] hover:bg-navy-dark"
          style={{ boxShadow: '0 8px 20px -12px rgba(23,26,34,0.55)' }}
        >
          Start assessment
        </button>
      </div>
    </nav>
  )
}
