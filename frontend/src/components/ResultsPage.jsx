// The three-stage results flow.

import { useState } from 'react'
import { motion } from 'motion/react'
import ClassificationCard from './ClassificationCard'
import SeverityGauges from './SeverityGauges'
import ModalityBar from './ModalityBar'
import EvidencePanel from './EvidencePanel'
import ReportModal from './ReportModal'
import { generateReport } from '../api/client'

const stage = (delay) => ({
  initial: { opacity: 0, y: 20 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.6, delay },
})

export default function ResultsPage({ features, tabular, fusion, classOrder, onRestart }) {
  const [showEvidence, setShowEvidence] = useState(false)
  const [showReport, setShowReport] = useState(false)
  const [report, setReport] = useState(null)
  const [reportLoading, setReportLoading] = useState(false)
  const [reportError, setReportError] = useState(null)

  // Fusion is the headline; the GBM is corroboration in the Evidence sheet.
  const primary = fusion ?? tabular
  if (!primary) return null

  const openReport = async () => {
    setShowReport(true)
    if (report || reportLoading) return

    setReportLoading(true)
    setReportError(null)
    try {
      const weights = fusion?.modality_weights ?? {}
      const topMarkers = Object.entries(weights)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([k]) => k)

      setReport(
        await generateReport(
          {
            mental_health_status: primary.predicted_class,
            class_probabilities: primary.class_probs,
            severity_scores: primary.scores,
          },
          { modality_weights: weights, top_markers: topMarkers },
        ),
      )
    } catch (err) {
      setReportError(
        err.unavailable
          ? 'The narrative service is not configured. Add GROQ_API_KEY to backend/.env and restart the API to enable written reports.'
          : (err.message ?? 'Could not generate the report.'),
      )
    } finally {
      setReportLoading(false)
    }
  }

  return (
    <div className="relative z-10 mx-auto max-w-[820px] px-6 pb-24 sm:px-10">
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
        <ClassificationCard data={primary} classOrder={classOrder} />
      </motion.div>

      <motion.div {...stage(0.3)} className="border-t border-line-2">
        <SeverityGauges scores={primary.scores} />
      </motion.div>

      {fusion?.modality_weights && (
        <motion.div {...stage(0.6)} className="border-t border-line-2">
          <ModalityBar weights={fusion.modality_weights} />
        </motion.div>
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
          onClick={openReport}
          className="cursor-pointer rounded-full bg-navy px-7 py-[13px] text-sm font-medium text-white transition hover:scale-[1.03] hover:bg-navy-dark"
          style={{ boxShadow: '0 14px 28px -16px rgba(23,26,34,0.6)' }}
        >
          📄 Report
        </button>
      </motion.div>

      <p className="pb-4 text-center font-mono text-[10.5px] leading-relaxed text-faint">
        {primary.disclaimer}
      </p>

      <EvidencePanel
        show={showEvidence}
        onClose={() => setShowEvidence(false)}
        features={features}
        tabular={tabular}
        fusion={fusion}
      />
      <ReportModal
        show={showReport}
        onClose={() => setShowReport(false)}
        report={report}
        loading={reportLoading}
        error={reportError}
      />
    </div>
  )
}
