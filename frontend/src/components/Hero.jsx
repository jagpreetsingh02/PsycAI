// The hero, rebuilt as React from PsycAI Hero.html — same type scale, copy,
// signal-convergence panel and travelling-dot animation.

const STREAMS = [
  { name: 'Face', meta: 'EfficientNet-B0 · 7 emotions', glyph: 'ring' },
  { name: 'Voice', meta: 'Log-mel CNN · 8 emotions', glyph: 'bars' },
  { name: 'Behavioral', meta: 'Sleep · HRV · load', glyph: 'diamond' },
]

const LEVELS = [
  { name: 'Healthy', color: 'var(--color-status-healthy)' },
  { name: 'Mild', color: 'var(--color-status-mild)' },
  { name: 'Moderate', color: 'var(--color-status-moderate)' },
  { name: 'Severe', color: 'var(--color-status-severe)' },
]

function Glyph({ kind }) {
  return (
    <span className="flex h-10 w-10 items-center justify-center gap-[3px] rounded-xl border border-line bg-surface-2">
      {kind === 'ring' && <span className="h-4 w-4 rounded-full border-[1.5px] border-navy" />}
      {kind === 'bars' &&
        [8, 16, 11].map((h, i) => (
          <span key={i} className="w-[2px] rounded-sm bg-navy" style={{ height: h }} />
        ))}
      {kind === 'diamond' && <span className="h-3.5 w-3.5 rotate-45 bg-navy" />}
    </span>
  )
}

export default function Hero({ onStart }) {
  return (
    <section className="relative z-10 mx-auto grid max-w-[1240px] items-center gap-12 px-6 pt-[68px] pb-[120px] sm:px-10 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)] lg:gap-[72px]">
      <div className="max-w-[620px]">
        <div className="psyc-fade-up inline-flex items-center gap-[9px] rounded-full border border-line bg-white/70 py-[7px] pr-3.5 pl-[11px]">
          <span className="psyc-breathe h-[7px] w-[7px] rounded-full bg-amber" />
          <span className="font-mono text-[11px] tracking-[0.1em] text-muted uppercase">
            Explainable multimodal screening
          </span>
        </div>

        <h1 className="psyc-fade-up mt-[26px] font-display text-[44px] leading-[1.02] tracking-[-1.2px] text-ink sm:text-[68px] sm:tracking-[-1.8px]">
          Screening that reads face, voice, and behavior — and{' '}
          <em className="text-muted italic">shows its work.</em>
        </h1>

        <p
          className="psyc-fade-up mt-[26px] max-w-[540px] text-[17px] leading-[1.65] text-muted"
          style={{ animationDelay: '0.2s' }}
        >
          PsycAI brings facial cues, vocal markers, and behavioral signals together into
          one stress-level assessment with Depression, Anxiety, and Stress scores — and
          traces every result back to the evidence behind it.
        </p>

        <div
          className="psyc-fade-up mt-[38px] flex flex-wrap items-center gap-3.5"
          style={{ animationDelay: '0.4s' }}
        >
          <button
            onClick={onStart}
            className="cursor-pointer rounded-full bg-navy px-[34px] py-[17px] text-[15px] font-medium text-white transition hover:scale-[1.03] hover:bg-navy-dark"
            style={{ boxShadow: '0 14px 28px -16px rgba(23,26,34,0.6)' }}
          >
            Start assessment
          </button>
          <a
            href="#how"
            className="flex items-center gap-2.5 rounded-full border border-line-3 bg-white/70 px-7 py-4 text-[15px] text-ink transition hover:scale-[1.03] hover:border-navy hover:bg-white"
          >
            How it works <span className="text-[13px] text-muted">→</span>
          </a>
        </div>

        <div
          className="psyc-fade mt-[30px] flex items-center gap-[9px]"
          style={{ animationDelay: '0.6s' }}
        >
          <span className="h-[5px] w-[5px] rounded-full bg-faint" />
          <span className="font-mono text-[11.5px] tracking-[0.04em] text-faint">
            AI screening support — not a clinical diagnosis.
          </span>
        </div>
      </div>

      {/* Signal-convergence panel */}
      <div className="psyc-fade-up psyc-card px-6 pt-[22px] pb-5" style={{ animationDelay: '0.25s' }}>
        <div className="flex items-center justify-between gap-4 border-b border-line-2 pb-[18px]">
          <span className="psyc-eyebrow">Signal convergence</span>
          <span className="flex items-center gap-[7px]">
            <span
              className="psyc-breathe h-1.5 w-1.5 rounded-full"
              style={{ background: 'var(--color-status-healthy)' }}
            />
            <span className="font-mono text-[10.5px] tracking-[0.08em] text-muted">
              3 / 3 streams
            </span>
          </span>
        </div>

        <div className="grid grid-cols-[minmax(0,1fr)_90px_116px] items-center gap-2 pt-[26px] pb-[22px] sm:grid-cols-[minmax(0,1fr)_120px_116px]">
          <div className="flex h-[220px] flex-col justify-between">
            {STREAMS.map((s) => (
              <div key={s.name} className="flex h-10 items-center gap-3">
                <Glyph kind={s.glyph} />
                <span className="flex flex-col gap-[3px]">
                  <span className="text-sm font-medium text-ink">{s.name}</span>
                  <span className="font-mono text-[10.5px] text-faint">{s.meta}</span>
                </span>
              </div>
            ))}
          </div>

          {/* Travelling dots along the convergence lines */}
          <div className="relative h-[220px]">
            {[
              { top: 20, w: 150, rot: 36.87, delay: 0, color: 'var(--color-navy)' },
              { top: 110, w: 120, rot: 0, delay: 1.1, color: 'var(--color-amber)' },
              { top: 200, w: 150, rot: -36.87, delay: 2.2, color: 'var(--color-navy)' },
            ].map((l, i) => (
              <div
                key={i}
                className="absolute left-0 h-px origin-left"
                style={{
                  top: l.top,
                  width: l.w,
                  transform: `rotate(${l.rot}deg)`,
                  background:
                    'linear-gradient(90deg, rgba(51,54,110,0.10), rgba(51,54,110,0.45))',
                }}
              >
                <span
                  className="psyc-travel absolute top-1/2 left-0 h-[5px] w-[5px] rounded-full"
                  style={{
                    background: l.color,
                    '--psyc-run': `${l.w}px`,
                    animationDelay: `${l.delay}s`,
                  }}
                />
              </div>
            ))}
          </div>

          <div className="relative flex h-[220px] items-center justify-center">
            <span className="psyc-ring absolute h-[104px] w-[104px] rounded-full border border-navy/35" />
            <span
              className="psyc-ring absolute h-[104px] w-[104px] rounded-full border border-navy/25"
              style={{ animationDelay: '1.7s' }}
            />
            <span
              className="relative flex h-[104px] w-[104px] flex-col items-center justify-center gap-1 rounded-full border border-line bg-white"
              style={{ boxShadow: '0 18px 34px -24px rgba(23,26,34,0.55)' }}
            >
              <span className="psyc-eyebrow text-[9.5px]">Level</span>
              <span
                className="font-display text-2xl tracking-[-0.4px]"
                style={{ color: 'var(--color-status-mild)' }}
              >
                Mild
              </span>
              <span className="font-mono text-[10px] text-muted">conf 0.47</span>
            </span>
          </div>
        </div>

        <div className="flex flex-wrap gap-2 border-t border-line-2 pt-[18px]">
          {LEVELS.map((l) => (
            <span
              key={l.name}
              className="flex items-center gap-[7px] rounded-full border px-3 py-1.5 text-[12.5px]"
              style={{ borderColor: 'var(--color-line)', color: 'var(--color-muted)' }}
            >
              <span className="h-1.5 w-1.5 rounded-full" style={{ background: l.color }} />
              {l.name}
            </span>
          ))}
        </div>
      </div>
    </section>
  )
}
