// The 18-parameter dashboard on the results page.
//
// Everything here is read from the /assess payload — `feature_provenance` for
// values and how each one was obtained, `explainability.shap` for influence,
// `evidence_streams.modality_weights` for the gate split. Nothing is hardcoded,
// and the modality grouping comes from the payload's own provenance records,
// which the backend fills from fusion_meta.json.
//
// Each row carries two affordances: an "i" button that explains what the marker
// *is* (Groq-generated, via InfoButton), and a hover/click popover that shows
// what it *did* to this result.

import { useMemo, useState } from 'react'
import { motion } from 'motion/react'
import { MODALITY_COLOR, MODALITY_EMOJI } from '../lib/constants'
import { featureLabel, featureUnit } from '../lib/featureMeta'
import InfoButton from './InfoButton'
import EvidenceTrigger from './EvidenceTrigger'

const SOURCE_LABEL = {
  measured: 'measured',
  static_proxy: 'estimated',
  imputed: 'imputed',
  self_reported: 'self-reported',
}
const SOURCE_COLOR = {
  measured: 'var(--color-status-healthy)',
  static_proxy: 'var(--color-status-mild)',
  imputed: 'var(--color-muted)',
  self_reported: 'var(--color-navy)',
}

/** Group the provenance records by modality, ranked inside each by |SHAP|. */
function useGroups(payload) {
  return useMemo(() => {
    const provenance = payload?.feature_provenance ?? {}
    const shapBy = Object.fromEntries(
      (payload?.explainability?.shap ?? []).map((s) => [s.feature, s.value]),
    )
    const weights = payload?.evidence_streams?.modality_weights ?? {}

    const byModality = {}
    for (const [name, p] of Object.entries(provenance)) {
      const modality = p.modality ?? 'other'
      byModality[modality] ??= []
      byModality[modality].push({ name, shap: shapBy[name] ?? 0, ...p })
    }

    const maxShap = Math.max(
      ...Object.values(shapBy).map((v) => Math.abs(v)),
      1e-6,
    )

    // Order the groups the way the gate ranked them: the most influential
    // signal group reads first.
    const groups = Object.entries(byModality)
      .map(([modality, rows]) => ({
        modality,
        weight: weights[modality] ?? 0,
        // Derived from the rows rather than read from the payload: a group
        // counts as provided only if something in it was actually supplied or
        // measured. An all-imputed group must not read as collected evidence.
        provided: rows.some((r) => r.source !== 'imputed'),
        rows: rows.sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap)),
      }))
      .sort((a, b) => b.weight - a.weight)

    return { groups, maxShap }
  }, [payload])
}

/* -------------------------------------------------------------------------- */

function ModalitySplit({ groups }) {
  const total = groups.reduce((sum, g) => sum + g.weight, 0)
  if (!total) return null

  return (
    <div className="mb-7">
      <div className="flex h-3 w-full overflow-hidden rounded-full bg-line-2">
        {groups.map((g, i) => (
          <motion.span
            key={g.modality}
            className="block h-full first:rounded-l-full last:rounded-r-full"
            style={{
              background: MODALITY_COLOR[g.modality] ?? 'var(--color-navy)',
              opacity: g.provided ? 1 : 0.4,
            }}
            initial={{ width: 0 }}
            animate={{ width: `${(g.weight / total) * 100}%` }}
            transition={{ duration: 0.9, delay: 0.08 * i, ease: 'easeOut' }}
          />
        ))}
      </div>

      <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2">
        {groups.map((g) => (
          <span key={g.modality} className="flex items-center gap-1.5">
            <span
              className="h-2 w-2 rounded-full"
              style={{
                background: MODALITY_COLOR[g.modality] ?? 'var(--color-navy)',
                opacity: g.provided ? 1 : 0.4,
              }}
            />
            <span className="text-[12.5px] text-slate-700 capitalize">{g.modality}</span>
            <span className="font-mono text-[11.5px] text-slate-900">
              {((g.weight / total) * 100).toFixed(0)}%
            </span>
          </span>
        ))}
      </div>
    </div>
  )
}

function ParameterRow({ row, maxShap }) {
  const unit = featureUnit(row.name)
  const share = Math.abs(row.shap) / maxShap
  const pushes = row.shap >= 0

  return (
    <div className="group grid grid-cols-[1fr_auto] items-center gap-x-3 gap-y-1.5 py-2">
      <span className="flex min-w-0 items-center gap-1.5">
        <span className="truncate text-[13px] text-slate-900">{featureLabel(row.name)}</span>
        <InfoButton feature={row.name} value={row.value} align="left" />
      </span>

      <span className="flex shrink-0 items-baseline gap-2">
        <span className="font-mono text-[12.5px] text-slate-900">{row.value}</span>
        <span className="w-11 text-left font-mono text-[10px] text-slate-500">{unit}</span>
        <span
          className="w-[70px] text-right font-mono text-[9px] tracking-[0.05em] uppercase"
          style={{ color: SOURCE_COLOR[row.source] ?? 'var(--color-muted)' }}
        >
          {SOURCE_LABEL[row.source] ?? row.source}
        </span>
      </span>

      {/* Influence, signed: navy pushed toward the reported class, amber away. */}
      <span className="col-span-2 flex items-center gap-2">
        <span className="h-1 flex-1 overflow-hidden rounded-full bg-line-2">
          <motion.span
            className="block h-full rounded-full"
            style={{ background: pushes ? 'var(--color-navy)' : 'var(--color-amber)' }}
            initial={{ width: 0 }}
            animate={{ width: `${share * 100}%` }}
            transition={{ duration: 0.7, ease: 'easeOut' }}
          />
        </span>
        <span className="w-14 shrink-0 text-right font-mono text-[9.5px] text-slate-500">
          {pushes ? '+' : ''}
          {row.shap.toFixed(3)}
        </span>
      </span>
    </div>
  )
}

/* -------------------------------------------------------------------------- */

export default function ParameterDashboard({ payload }) {
  const { groups, maxShap } = useGroups(payload)
  const [open, setOpen] = useState(() => new Set())

  if (!groups.length) return null

  const toggle = (modality) =>
    setOpen((prev) => {
      const next = new Set(prev)
      if (next.has(modality)) next.delete(modality)
      else next.add(modality)
      return next
    })

  const imputed = payload?.imputed_features?.length ?? 0

  return (
    <section className="border-t border-line-2 py-10">
      <div className="mb-5 flex flex-wrap items-baseline justify-between gap-3">
        <div>
          <h2 className="font-display text-[26px] tracking-[-0.5px] text-slate-900">
            The eighteen parameters
          </h2>
          <p className="mt-1 text-[13px] text-slate-600">
            Every value the model saw, what it did to the result, and where it came
            from. Tap <span className="font-mono text-[11.5px]">i</span> on any row to
            have your guide explain it.
          </p>
        </div>
        <span className="psyc-eyebrow shrink-0">
          {18 - imputed} / 18 provided
        </span>
      </div>

      <ModalitySplit groups={groups} />

      <div className="space-y-2.5">
        {groups.map((g) => {
          const expanded = open.has(g.modality)
          const color = MODALITY_COLOR[g.modality] ?? 'var(--color-navy)'
          return (
            <div
              key={g.modality}
              className="overflow-hidden rounded-2xl border border-line bg-white"
            >
              <button
                type="button"
                onClick={() => toggle(g.modality)}
                aria-expanded={expanded}
                className="flex w-full cursor-pointer items-center gap-3 px-4 py-3.5 text-left transition hover:bg-canvas"
              >
                <span className="text-lg leading-none">{MODALITY_EMOJI[g.modality] ?? '•'}</span>
                <span className="min-w-0 flex-1">
                  <span className="block text-[14px] font-medium text-slate-900 capitalize">
                    {g.modality}
                  </span>
                  <span className="block font-mono text-[10.5px] text-slate-500">
                    {g.rows.length} parameters
                    {!g.provided && ' · not captured, filled with training means'}
                  </span>
                </span>

                <span className="flex shrink-0 items-center gap-2.5">
                  <span className="hidden h-1.5 w-16 overflow-hidden rounded-full bg-line-2 sm:block">
                    <span
                      className="block h-full rounded-full"
                      style={{
                        width: `${g.weight * 100}%`,
                        background: color,
                        opacity: g.provided ? 1 : 0.4,
                      }}
                    />
                  </span>
                  <span className="font-mono text-[12px] text-slate-900">
                    {(g.weight * 100).toFixed(0)}%
                  </span>
                  <motion.span
                    className="font-mono text-[11px] text-slate-500"
                    animate={{ rotate: expanded ? 180 : 0 }}
                    transition={{ duration: 0.2 }}
                  >
                    ▾
                  </motion.span>
                </span>
              </button>

              {expanded && (
                <motion.div
                  className="border-t border-line-2 px-4 pt-1 pb-3"
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  transition={{ duration: 0.25 }}
                >
                  {g.rows.map((row) => (
                    <ParameterRow key={row.name} row={row} maxShap={maxShap} />
                  ))}

                  <EvidenceTrigger
                    payload={payload}
                    modality={g.modality}
                    align="left"
                    title={`${g.modality} — ${(g.weight * 100).toFixed(1)}% of the gate`}
                    subtitle={
                      g.provided
                        ? 'Ranked by influence on this classification'
                        : 'Skipped — these values were imputed with training means'
                    }
                  >
                    <span className="mt-1 font-mono text-[10.5px] text-slate-500">
                      compare against the gate →
                    </span>
                  </EvidenceTrigger>
                </motion.div>
              )}
            </div>
          )
        })}
      </div>

      <p className="mt-4 font-mono text-[10px] leading-relaxed text-slate-500">
        Influence bars are SHAP contributions from the gradient-boosting baseline;
        navy pushed toward the reported class, amber pushed away. Group percentages
        are the fusion model’s own attention gate.
      </p>
    </section>
  )
}
