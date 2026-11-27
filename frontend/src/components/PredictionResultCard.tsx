import type { Prediction } from "../api/types"
import { formatDate, formatPercent, Panel } from "./UI"
import { ProbabilityChart } from "./Charts"

export default function PredictionResultCard({ prediction, previewUrl, showChart = true }: {
  prediction: Prediction; previewUrl?: string; showChart?: boolean
}) {
  return <div className="result-layout">
    <Panel title="Classification result" subtitle={`Prediction #${prediction.id} · ${prediction.model_name}`}>
      {previewUrl && <img src={previewUrl} alt={prediction.original_filename} className="result-preview" />}
      <div className="result-prediction"><div><span className="eyebrow">PREDICTED CATEGORY</span><h3>{prediction.predicted_class}</h3></div>
        <div className="confidence-badge">{formatPercent(prediction.confidence)}<small>confidence</small></div></div>
      <div className="top-three"><span className="muted-label">TOP THREE</span>
        {prediction.top_three.map((item, index) => <div className="top-three-row" key={item.class_name}>
          <span className="rank-chip">{index + 1}</span><strong>{item.class_name}</strong><span>{formatPercent(item.confidence, 2)}</span>
        </div>)}</div>
      <div className="result-meta"><span>Processing time<strong>{prediction.processing_time_ms.toFixed(1)} ms</strong></span><span>Recorded<strong>{formatDate(prediction.timestamp)}</strong></span></div>
    </Panel>
    {showChart && <Panel title="Class probabilities" subtitle="Confidence scores returned by the trained model"><ProbabilityChart probabilities={prediction.probabilities} /></Panel>}
  </div>
}
