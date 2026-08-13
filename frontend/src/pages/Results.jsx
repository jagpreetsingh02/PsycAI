// The three-stage results flow. Every number comes from the /assess payload —
// nothing on this page is hardcoded.

import { useState } from 'react'
import { motion } from 'motion/react'
import ClassificationCard from '../components/ClassificationCard'
import SeverityGauges from '../components/SeverityGauges'
import ModalityBar from '../components/ModalityBar'
import NarrativeSummary from '../components/NarrativeSummary'
import ParameterDashboard from '../components/ParameterDashboard'
import EvidencePanel from '../components/EvidencePanel'
import ReportModal from '../components/ReportModal'

const stage = (delay) => ({
  initial: { opacity: 0, y: 20 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.6, delay },
})

export default function Results({ payload, onRestart }) {
  const [showEvidence, setShowEvidence] = useState(false)
  const [showReport, setShowReport] = useState(false)
  if (!payload) return null

  const imputed = payload.imputed_features ?? []


  return (
    <div className="relative z-10 mx-auto max-w-[820px] px-6 pb-32 sm:px-10">
      <div className="flex items-baseline justify-between border-b border-line pb-4">
        <div>
          <span className="psyc-eyebrow">Assessment results</span>
          <p className="mt-1 font-mono text-[11px] text-faint">
            {new Date().toLocaleString()}
          </p>
        </div>
        <button
          onClick={onRestart}
          className="cursor-pointer font-mono text-[11.5px] text-muted transition hover:text-navy"
        >
          ← New assessment
        </button>
      </div>

      <motion.div {...stage(0)}>
        <ClassificationCard payload={payload} />
      </motion.div>

      <motion.div {...stage(0.3)} className="border-t border-line-2">
        <SeverityGauges payload={payload} />
      </motion.div>

      <motion.div {...stage(0.6)} className="border-t border-line-2">
        <ModalityBar payload={payload} />
      </motion.div>

      <NarrativeSummary payload={payload} />

      <ParameterDashboard payload={payload} />


      {imputed.length > 0 && (
        <motion.p
          {...stage(0.75)}
          className="rounded-xl border border-dashed border-line-3 bg-surface-2 px-4 py-3 font-mono text-[10.5px] leading-relaxed text-muted"
        >
          {imputed.length} of 21 features were not provided and were filled with
          training means ({imputed.slice(0, 4).join(', ')}
          {imputed.length > 4 ? `, +${imputed.length - 4} more` : ''}). They are
          listed as “imputed” in the evidence sheet.
        </motion.p>
      )}

      <motion.div
        {...stage(0.9)}
        className="flex flex-wrap justify-center gap-3 border-t border-line-2 py-10"
      >
        <button
          onClick={() => setShowEvidence(true)}
          className="cursor-pointer rounded-full border border-line-3 bg-white/70 px-7 py-[13px] text-sm font-medium transition hover:scale-[1.03] hover:border-navy hover:bg-white"
        >
          📊 Evidence
        </button>
        <button
          onClick={() => setShowReport(true)}
          className="cursor-pointer rounded-full bg-navy px-7 py-[13px] text-sm font-medium text-white transition hover:scale-[1.03] hover:bg-navy-dark"
          style={{ boxShadow: '0 14px 28px -16px rgba(23,26,34,0.6)' }}
        >
          📄 Report
        </button>
      </motion.div>

      <p className="pb-4 text-center font-mono text-[10.5px] leading-relaxed text-faint">
        {payload.disclaimer}
      </p>

      <EvidencePanel
        show={showEvidence}
        onClose={() => setShowEvidence(false)}
        payload={payload}
      />
      <ReportModal
        show={showReport}
        onClose={() => setShowReport(false)}
        report={payload.report}
        error={payload.report_error}
        disclaimer={payload.disclaimer}
      />
    </div>
  )
}
