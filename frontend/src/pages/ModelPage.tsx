import { useEffect, useState } from "react"
import { api, errorMessage } from "../api/client"
import type { ModelMetrics } from "../api/types"
import { ComparisonChart, ConfusionMatrix, PerClassChart } from "../components/Charts"
import { ErrorBanner, formatPercent, Loading, PageHeading, Panel, StatCard } from "../components/UI"

export default function ModelPage() {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null)
  const [error, setError] = useState("")
  const [loading, setLoading] = useState(true)
  const load = async () => {
    setLoading(true); setError("")
    try { setMetrics(await api.modelMetrics()) }
    catch (cause) { setError(errorMessage(cause)) }
    finally { setLoading(false) }
  }
  useEffect(() => { void load() }, [])
  return <>
    <PageHeading title="Model performance" description="Measured evaluation results from the saved held-out test comparison." action={metrics ? <span className="model-tag">{metrics.model_name} · ACTIVE</span> : undefined} />
    {error && <ErrorBanner message={error} onRetry={() => void load()} />}
    {loading && !metrics ? <Loading label="Loading saved model evaluation…" /> : metrics && <>
      <div className="stat-grid stat-grid-four">
        <StatCard label="Test accuracy" value={formatPercent(metrics.accuracy, 2)} detail={`${metrics.test_image_count.toLocaleString()} held-out images`} icon="◎" />
        <StatCard label="Macro precision" value={formatPercent(metrics.macro_precision, 2)} detail="Equal weight per category" icon="⌖" />
        <StatCard label="Macro recall" value={formatPercent(metrics.macro_recall, 2)} detail="Equal weight per category" icon="↗" />
        <StatCard label="Macro F1" value={formatPercent(metrics.macro_f1, 2)} detail="Equal weight per category" icon="◇" />
      </div>
      <div className="model-facts">
        <span>Selected model<strong>{metrics.model_name}</strong></span>
        <span>Model file size<strong>{metrics.model_size_megabytes.toFixed(2)} MiB</strong></span>
        <span>Measured latency<strong>{metrics.milliseconds_per_image.toFixed(2)} ms / image</strong></span>
        <span>Throughput<strong>{metrics.images_per_second.toFixed(2)} images / sec</strong></span>
      </div>
      <Panel title="CNN versus MobileNetV2" subtitle="Actual saved test-set metrics; higher is better">
        <ComparisonChart models={metrics.comparison} />
        <div className="comparison-cards">{Object.values(metrics.comparison).map((model) =>
          <article key={model.model_name} className={model.model_name === metrics.model_name ? "comparison-card comparison-selected" : "comparison-card"}>
            <span>{model.model_name}{model.model_name === metrics.model_name && <b> ACTIVE</b>}</span>
            <strong>{formatPercent(model.accuracy, 2)} <small>accuracy</small></strong>
            <small>Macro F1 {formatPercent(model.macro_f1, 2)} · {model.milliseconds_per_image.toFixed(1)} ms/image · {model.model_size_megabytes.toFixed(1)} MiB</small>
          </article>)}</div>
      </Panel>
      <div className="analytics-grid">
        <Panel title="Per-class performance" subtitle="Precision, recall and F1 from the saved report"><PerClassChart metrics={metrics.per_class} /></Panel>
        <Panel title="Confusion matrix" subtitle="Rows are actual classes; columns are model predictions">
          <ConfusionMatrix labels={metrics.confusion_matrix_labels} matrix={metrics.confusion_matrix} />
        </Panel>
      </div>
      <p className="data-source-note">Metrics are loaded from the generated model evaluation report. The test comparison was used to select the active model.</p>
    </>}
  </>
}
