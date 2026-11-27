import { useEffect, useState } from "react"
import { api, errorMessage } from "../api/client"
import type { AnalyticsOverview, ModelInfo, TrendResponse } from "../api/types"
import { DistributionChart, TrendChart } from "../components/Charts"
import { EmptyState, ErrorBanner, formatDate, formatPercent, Loading, PageHeading, Panel, StatCard } from "../components/UI"

export default function DashboardPage() {
  const [overview, setOverview] = useState<AnalyticsOverview | null>(null)
  const [trend, setTrend] = useState<TrendResponse | null>(null)
  const [model, setModel] = useState<ModelInfo | null>(null)
  const [error, setError] = useState("")
  const [loading, setLoading] = useState(true)
  const load = async () => {
    setLoading(true); setError("")
    try {
      const [summary, trends, info] = await Promise.all([api.overview(), api.trends(30), api.modelInfo()])
      setOverview(summary); setTrend(trends); setModel(info)
    } catch (cause) { setError(errorMessage(cause)) }
    finally { setLoading(false) }
  }
  useEffect(() => { void load() }, [])
  const categories = Object.entries(overview?.vehicle_counts || {}).sort((a, b) => b[1] - a[1])
  const leading = categories.find(([, count]) => count > 0)
  return <>
    <PageHeading title="Operations dashboard" description="Live classification activity and fleet category signals." action={<span className="live-label"><i /> LIVE DATA</span>} />
    {error && <ErrorBanner message={error} onRetry={() => void load()} />}
    {loading && !overview ? <Loading label="Loading live dashboard…" /> : overview && <>
      <div className="stat-grid stat-grid-four">
        <StatCard label="Classifications" value={overview.total_predictions.toLocaleString()} detail="Successful model predictions" icon="↗" />
        <StatCard label="Leading category" value={leading?.[0] || "—"} detail={leading ? `${leading[1].toLocaleString()} recorded predictions` : "No predictions yet"} icon="◇" />
        <StatCard label="Average confidence" value={formatPercent(overview.average_confidence)} detail="Across stored predictions" icon="◎" />
        <StatCard label="Active model" value={model?.active_model || "Unavailable"} detail={model ? `${model.input_dimensions[0]} × ${model.input_dimensions[1]} input` : "Model readiness unavailable"} icon="⌘" />
      </div>
      <div className="dashboard-grid">
        <Panel title="Vehicle categories" subtitle="Stored predictions by class">
          {overview.total_predictions ? <DistributionChart counts={overview.vehicle_counts} /> : <EmptyState title="No classifications yet" message="Classify an image to start building your live category distribution." />}
        </Panel>
        <Panel title="Classification activity" subtitle="Daily predictions · last 30 days">
          {trend?.series.length ? <TrendChart data={trend.series} /> : <EmptyState title="No trend data yet" message="Daily activity will appear after successful predictions are saved." />}
        </Panel>
      </div>
      <Panel title="Recent predictions" subtitle="Latest records saved to SQLite" className="recent-panel">
        {overview.recent_activity.length ? <div className="recent-list">{overview.recent_activity.slice(0, 6).map((item) =>
          <div className="recent-row" key={item.id}><div className="recent-avatar">{item.predicted_class.slice(0, 1).toUpperCase()}</div>
            <div className="recent-name"><strong>{item.predicted_class}</strong><small>{item.original_filename}</small></div>
            <span className="recent-confidence">{formatPercent(item.confidence)}</span><time>{formatDate(item.timestamp)}</time></div>)}</div>
          : <EmptyState title="Nothing here yet" message="Your completed image classifications will show here." />}
      </Panel>
    </>}
  </>
}
