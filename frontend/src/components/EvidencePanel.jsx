// STAGE 3b — the Evidence sheet.
//
// SHAP and Grad-CAM are still 501 on the backend, so each block renders a
// "pending" state rather than an error. The feature table and the tabular-vs-
// fusion comparison are real today.

import { AnimatePresence, motion } from 'motion/react'
import { STATUS_COLOR, prettyStatus } from '../lib/constants'

function Pending({ children }) {
  return (
    <p className="rounded-xl border border-dashed border-line-3 bg-surface-2 px-4 py-3 font-mono text-[11.5px] leading-relaxed text-faint">
      {children}
    </p>
  )
}

function Section({ title, children }) {
  return (
    <div className="mb-6">
      <h3 className="psyc-eyebrow mb-3">{title}</h3>
      {children}
    </div>
  )
}

export default function EvidencePanel({ show, onClose, features, tabular, fusion, shap, gradcam }) {
  return (
    <AnimatePresence>
      {show && (
        <motion.div
          className="fixed inset-0 z-40 flex items-end justify-center bg-ink/40 backdrop-blur-sm sm:items-center"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
        >
          <motion.div
            className="max-h-[85vh] w-full max-w-lg overflow-y-auto rounded-t-[22px] border border-line bg-surface p-6 sm:rounded-[22px]"
            initial={{ y: '100%', opacity: 0.6 }}
            animate={{ y: 0, opacity: 1 }}
            exit={{ y: '100%', opacity: 0.6 }}
            transition={{ type: 'spring', damping: 30, stiffness: 260 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-6 flex items-baseline justify-between">
              <h2 className="font-display text-2xl tracking-[-0.5px]">Evidence</h2>
              <span className="psyc-eyebrow">Why this result</span>
            </div>

            <Section title="Feature importance (SHAP)">
              {shap?.length ? (
                <div className="space-y-2">
                  {shap.slice(0, 8).map(({ feature, value }) => (
                    <div key={feature} className="flex items-center gap-3">
                      <span className="w-40 shrink-0 truncate font-mono text-[11px] text-muted">
                        {feature}
                      </span>
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-line-2">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.min(100, Math.abs(value) * 100)}%`,
                            background: value >= 0 ? 'var(--color-navy)' : 'var(--color-amber)',
                          }}
                        />
                      </div>
                      <span className="w-10 text-right font-mono text-[11px] text-muted">
                        {value.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <Pending>
                  /explain/shap is not implemented yet (501). Per-feature
                  contributions will appear here once the endpoint ships.
                </Pending>
              )}
            </Section>

            <Section title="Facial attribution (Grad-CAM)">
              {gradcam ? (
                <img
                  src={`data:image/png;base64,${gradcam}`}
                  alt="Grad-CAM attribution overlay"
                  className="w-full rounded-xl border border-line"
                />
              ) : (
                <Pending>
                  /explain/gradcam is not implemented yet (501). Requires an
                  uploaded face image.
                </Pending>
              )}
            </Section>

            <Section title="Model comparison">
              <div className="overflow-hidden rounded-xl border border-line">
                <table className="w-full font-mono text-[11.5px]">
                  <thead>
                    <tr className="border-b border-line bg-surface-2 text-faint">
                      <th className="p-2 text-left font-normal">Model</th>
                      <th className="p-2 text-left font-normal">Class</th>
                      <th className="p-2 text-right font-normal">Conf</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ['Fusion (MTL)', fusion],
                      ['Tabular (GBM)', tabular],
                    ].map(([name, m]) =>
                      m ? (
                        <tr key={name} className="border-b border-line-2 last:border-0">
                          <td className="p-2 text-muted">{name}</td>
                          <td
                            className="p-2"
                            style={{ color: STATUS_COLOR[m.predicted_class] }}
                          >
                            {prettyStatus(m.predicted_class)}
                          </td>
                          <td className="p-2 text-right text-ink">
                            {(m.confidence * 100).toFixed(0)}%
                          </td>
                        </tr>
                      ) : null,
                    )}
                  </tbody>
                </table>
              </div>
              <p className="mt-2 font-mono text-[10.5px] leading-relaxed text-faint">
                Two independently trained models over the same 18 features.
                Disagreement is itself evidence — treat a split as low certainty.
              </p>
            </Section>

            <Section title="Input features">
              <div className="max-h-48 space-y-1 overflow-y-auto rounded-xl border border-line bg-surface-2 p-3 font-mono text-[11px]">
                {Object.entries(features ?? {}).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-3">
                    <span className="truncate text-muted">{k}</span>
                    <span className="shrink-0 text-ink">{Number(v).toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </Section>

            <button
              onClick={onClose}
              className="mt-2 w-full cursor-pointer rounded-full border border-line-3 py-2.5 text-sm font-medium text-ink transition hover:bg-surface-2"
            >
              Close
            </button>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
