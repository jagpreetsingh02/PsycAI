// STAGE 3b — the Evidence sheet, rendered entirely from the /assess payload.

import { AnimatePresence, motion } from 'motion/react'
import { STATUS_COLOR, prettyStatus } from '../lib/constants'

const SOURCE_LABEL = {
  measured: 'measured',
  static_proxy: 'estimated',
  imputed: 'imputed',
  self_reported: 'self-reported',
}
const SOURCE_COLOR = {
  measured: 'var(--color-status-healthy)',
  static_proxy: 'var(--color-status-mild)',
  imputed: 'var(--color-faint)',
  self_reported: 'var(--color-navy)',
}

function Section({ title, children }) {
  return (
    <div className="mb-6">
      <h3 className="psyc-eyebrow mb-3">{title}</h3>
      {children}
    </div>
  )
}

export default function EvidencePanel({ show, onClose, payload }) {
  const shap = payload?.explainability?.top_shap ?? []
  const provenance = payload?.feature_provenance ?? {}
  const ev = payload?.evidence_streams ?? {}
  const maxShap = Math.max(...shap.map((s) => Math.abs(s.value)), 1e-6)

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

            <Section title="Attribution">
              {shap.length ? (
                <div className="space-y-2">
                  {shap.map((s) => (
                    <div key={s.feature} className="flex items-center gap-2.5">
                      <span className="w-36 shrink-0 truncate font-mono text-[10.5px] text-muted">
                        {s.feature}
                      </span>
                      <span className="h-2 flex-1 overflow-hidden rounded-full bg-line-2">
                        <span
                          className="block h-full rounded-full"
                          style={{
                            width: `${(Math.abs(s.value) / maxShap) * 100}%`,
                            background:
                              s.value >= 0 ? 'var(--color-navy)' : 'var(--color-amber)',
                          }}
                        />
                      </span>
                      <span className="w-12 text-right font-mono text-[10.5px] text-ink">
                        {s.value >= 0 ? '+' : ''}
                        {s.value.toFixed(3)}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="rounded-xl border border-dashed border-line-3 bg-surface-2 px-4 py-3 font-mono text-[11px] leading-relaxed text-faint">
                  {payload?.explainability?.note ??
                    'No per-feature attribution for this assessment.'}
                </p>
              )}
            </Section>

            {(ev.facial_expert || ev.speech_expert) && (
              <Section title="Corroborating experts">
                <div className="space-y-2">
                  {[
                    ['Face', ev.facial_expert],
                    ['Speech', ev.speech_expert],
                  ].map(([label, x]) =>
                    x && !x.error ? (
                      <div
                        key={label}
                        className="rounded-xl border border-line bg-surface-2 px-3.5 py-2.5 font-mono text-[11px]"
                      >
                        <span className="text-muted">{label}:</span>{' '}
                        <span className="text-ink">{x.emotion}</span> →{' '}
                        <span className="text-ink">{prettyStatus(x.stress_level)}</span>{' '}
                        <span className="text-faint">
                          ({(x.confidence * 100).toFixed(0)}%)
                        </span>
                      </div>
                    ) : null,
                  )}
                </div>
                <p className="mt-2 font-mono text-[10px] leading-relaxed text-faint">
                  Trained on separate, unlinked datasets. They corroborate the
                  assessment by confidence weighting — they never set the status.
                </p>
              </Section>
            )}

            {payload?.baseline_tabular && (
              <Section title="Model comparison">
                <div className="overflow-hidden rounded-xl border border-line">
                  <table className="w-full font-mono text-[11px]">
                    <tbody>
                      {[
                        ['Fusion (MTL)', payload.primary_assessment.mental_health_status,
                         payload.primary_assessment.confidence],
                        ['Tabular (GBM)', payload.baseline_tabular.predicted_class,
                         payload.baseline_tabular.confidence],
                      ].map(([name, cls, conf]) => (
                        <tr key={name} className="border-b border-line-2 last:border-0">
                          <td className="p-2 text-muted">{name}</td>
                          <td className="p-2" style={{ color: STATUS_COLOR[cls] }}>
                            {prettyStatus(cls)}
                          </td>
                          <td className="p-2 text-right text-ink">
                            {(conf * 100).toFixed(0)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="mt-2 font-mono text-[10px] leading-relaxed text-faint">
                  Two independently trained models over the same 18 features.
                  Disagreement means low certainty.
                </p>
              </Section>
            )}

            <Section title="Contextual markers">
              <div className="max-h-56 space-y-1.5 overflow-y-auto rounded-xl border border-line bg-surface-2 p-3 font-mono text-[10.5px]">
                {Object.entries(provenance).map(([name, p]) => (
                  <div key={name} className="flex items-baseline justify-between gap-2">
                    <span className="truncate text-muted">{name}</span>
                    <span className="flex shrink-0 items-baseline gap-2">
                      <span className="text-ink">{p.value}</span>
                      <span
                        className="w-[64px] text-right text-[9px] tracking-[0.04em] uppercase"
                        style={{ color: SOURCE_COLOR[p.source] ?? 'var(--color-faint)' }}
                      >
                        {SOURCE_LABEL[p.source] ?? p.source}
                      </span>
                    </span>
                  </div>
                ))}
              </div>
            </Section>

            {payload?.notes?.length > 0 && (
              <p className="mb-4 font-mono text-[10px] leading-relaxed text-faint">
                {payload.notes.join(' · ')}
              </p>
            )}

            <button
              onClick={onClose}
              className="mt-2 w-full cursor-pointer rounded-full border border-line-3 py-2.5 text-sm font-medium transition hover:bg-surface-2"
            >
              Close
            </button>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
