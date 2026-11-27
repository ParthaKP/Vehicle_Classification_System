import { useState } from "react"
import { useNavigate } from "react-router-dom"
import { api, errorMessage } from "../api/client"
import type { BatchResult } from "../api/types"
import UploadDropzone from "../components/UploadDropzone"
import { Button, ErrorBanner, EmptyState, formatPercent, PageHeading, Panel } from "../components/UI"

export default function BatchPage() {
  const [files, setFiles] = useState<File[]>([])
  const [result, setResult] = useState<BatchResult | null>(null)
  const [error, setError] = useState("")
  const [processing, setProcessing] = useState(false)
  const navigate = useNavigate()

  const select = (next: File[]) => { setFiles(next); setResult(null); setError("") }
  const classify = async () => {
    if (!files.length) return
    setProcessing(true); setError(""); setResult(null)
    try { setResult(await api.predictBatch(files)) }
    catch (cause) { setError(errorMessage(cause)) }
    finally { setProcessing(false) }
  }

  return <>
    <PageHeading title="Batch classification" description="Classify several images in one request and review each result independently." action={<span className="limit-note">Upload limit is enforced by the API</span>} />
    {error && <ErrorBanner message={error} />}
    <div className="batch-grid">
      <Panel title="Batch input" subtitle="Unsupported or invalid images return an item-level error.">
        <UploadDropzone multiple files={files} onFiles={select} />
        {files.length > 0 && <div className="batch-file-summary"><strong>{files.length} image{files.length === 1 ? "" : "s"} selected</strong><button className="text-button" onClick={() => select([])}>Clear all</button></div>}
        <Button className="full-button" disabled={!files.length || processing} onClick={() => void classify()}>
          {processing ? <><span className="button-spinner" />Classifying {files.length} images…</> : `Classify ${files.length || ""} selected images`}
        </Button>
        {processing && <p className="processing-note">The backend is validating files and running batched CNN inference. This can take a moment.</p>}
      </Panel>
      <Panel title="Batch summary" subtitle="Results are persisted one successful prediction at a time.">
        {result ? <div className="batch-summary">
          <div className="batch-summary-number"><strong>{result.successful}</strong><span>successful</span></div>
          <div className="batch-summary-number failed-number"><strong>{result.failed}</strong><span>failed</span></div>
          <div className="batch-summary-total">of {result.results.length} submitted</div>
        </div> : processing ? <div className="loading-state"><span className="spinner" />Processing the submitted images…</div> :
          <EmptyState title="No batch results yet" message="Choose multiple images to get started." />}
      </Panel>
    </div>
    {result && <Panel title="Individual results" subtitle="Predictions and validation errors returned by the backend." className="batch-results-panel">
      <div className="batch-results">{result.results.map((item, index) =>
        <article className={`batch-result ${item.success ? "" : "batch-result-error"}`} key={item.filename + index}>
          <div className="batch-result-status">{item.success ? <span className="success-mark">✓</span> : <span className="failure-mark">!</span>}</div>
          <div className="batch-result-main"><strong>{item.filename}</strong>{item.success && item.prediction
            ? <span>{item.prediction.predicted_class} · {formatPercent(item.prediction.confidence)} confidence · {item.prediction.processing_time_ms.toFixed(1)} ms · Top: {item.prediction.top_three.map((row) => row.class_name).join(", ")}</span>
            : <span className="error-text">{item.error || "The image could not be classified."}</span>}</div>
          {item.success && item.prediction && <button className="text-button" onClick={() => navigate(`/history?prediction=${item.prediction?.id}`)}>View record</button>}
        </article>)}</div>
    </Panel>}
  </>
}
