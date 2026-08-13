// STAGE 3c — the Groq narrative modal.
//
// /report returns 503 when GROQ_API_KEY is unset, which is the common case in
// dev; that is shown as a calm setup note, not a failure.

import { AnimatePresence, motion } from 'motion/react'

export default function ReportModal({ show, onClose, report, loading, error, disclaimer }) {
  return (
    <AnimatePresence>
      {show && (
        <motion.div
          className="fixed inset-0 z-50 flex items-center justify-center bg-ink/40 p-4 backdrop-blur-sm"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
        >
          <motion.div
            className="max-h-[85vh] w-full max-w-lg overflow-y-auto rounded-[22px] border border-line bg-surface p-8"
            initial={{ scale: 0.94, opacity: 0, y: 12 }}
            animate={{ scale: 1, opacity: 1, y: 0 }}
            exit={{ scale: 0.94, opacity: 0, y: 12 }}
            transition={{ type: 'spring', damping: 26, stiffness: 300 }}
            onClick={(e) => e.stopPropagation()}
            style={{ boxShadow: '0 40px 80px -60px rgba(23,26,34,0.55)' }}
          >
            <span className="psyc-eyebrow">Screening summary</span>
            <h2 className="mt-2 mb-6 font-display text-[28px] tracking-[-0.6px]">
              Assessment Report
            </h2>

            {loading && (
              <div className="flex items-center gap-2.5 py-6">
                <span className="psyc-breathe h-1.5 w-1.5 rounded-full bg-amber" />
                <span className="font-mono text-[11.5px] tracking-[0.08em] text-muted">
                  Generating narrative…
                </span>
              </div>
            )}

            {error && (
              <div className="rounded-xl border border-dashed border-line-3 bg-surface-2 px-4 py-3">
                <p className="font-mono text-[11.5px] leading-relaxed text-muted">{error}</p>
              </div>
            )}

            {report && !loading && (
              <>
                <p className="text-[15px] leading-[1.7] text-ink">{report.narrative}</p>

                {report.key_findings?.length > 0 && (
                  <div className="mt-6">
                    <h3 className="psyc-eyebrow mb-2.5">Key findings</h3>
                    <ul className="space-y-2">
                      {report.key_findings.slice(0, 3).map((f, i) => (
                        <li key={i} className="flex gap-2.5 text-[13.5px] leading-relaxed text-muted">
                          <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-amber" />
                          {f}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {report.recommendation && (
                  <div className="mt-6 rounded-xl border border-line bg-surface-2 p-4">
                    <h3 className="psyc-eyebrow mb-1.5">Recommendation</h3>
                    <p className="text-[13.5px] leading-relaxed text-ink">
                      {report.recommendation}
                    </p>
                  </div>
                )}
              </>
            )}

            <div className="mt-6 border-t border-line-2 pt-4">
              <p className="font-mono text-[10.5px] leading-relaxed text-faint">
                {report?.disclaimer ??
                  disclaimer ??
                  'Screening support only — not a medical diagnosis. Results are decision-support evidence for a qualified professional.'}
              </p>
            </div>

            <button
              onClick={onClose}
              className="mt-6 w-full cursor-pointer rounded-full bg-navy py-2.5 text-sm font-medium text-white transition hover:bg-navy-dark"
            >
              Close
            </button>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
