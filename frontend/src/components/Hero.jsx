import HeroSlideshow from './HeroSlideshow'

// The hero, rebuilt as React from PsycAI Hero.html — same type scale, copy,
// signal-convergence panel and travelling-dot animation.
//
// "How it works" used to be `<a href="#how">`, pointing at an anchor that has
// never existed on this page — the click did nothing. It now hands the tour to
// the guide, who narrates it in the bubble while the slideshow follows along.

export default function Hero({ onStart, onTour, tourStep }) {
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
            type="button"
            onClick={onStart}
            className="cursor-pointer rounded-full bg-navy px-[34px] py-[17px] text-[15px] font-medium text-white transition hover:scale-[1.03] hover:bg-navy-dark"
            style={{ boxShadow: '0 14px 28px -16px rgba(23,26,34,0.6)' }}
          >
            Start assessment
          </button>
          <button
            type="button"
            onClick={onTour}
            className="flex cursor-pointer items-center gap-2.5 rounded-full border border-line-3 bg-white/70 px-7 py-4 text-[15px] text-slate-900 transition hover:scale-[1.03] hover:border-navy hover:bg-white"
          >
            How it works <span className="text-[13px] text-muted">→</span>
          </button>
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

      <HeroSlideshow tourStep={tourStep} />
    </section>
  )
}
