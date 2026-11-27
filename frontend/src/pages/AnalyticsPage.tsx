import { useEffect, useState } from "react"
import { api, errorMessage } from "../api/client"
import type { AnalyticsOverview, TrendResponse } from "../api/types"
import { ConfidenceChart, DistributionChart, TrendChart } from "../components/Charts"
import { EmptyState, ErrorBanner, formatPercent, Loading, PageHeading, Panel, StatCard } from "../components/UI"

export default function AnalyticsPage() {
  const [overview, setOverview] = useState<AnalyticsOverview | null>(null)
  const [trend, setTrend] = useState<TrendResponse | null>(null)
  const [error, setError] = useState("")
  const [loading, setLoading] = useState(true)
  const load = async () => {
    setLoading(true); setError("")
    try { const [summary, trendData] = await Promise.all([api.overview(), api.trends(90)]); setOverview(summary); setTrend(trendData) }
    catch (cause) { setError(errorMessage(cause)) }
    finally { setLoading(false) }
  }
  useEffect(() => { void load() }, [])
  return <>
    <PageHeading title="Classification analytics" description="Explore category distribution, confidence and daily volume from persisted model predictions." />
    {error && <ErrorBanner message={error} onRetry={() => void load()} />}
    {loading && !overview ? <Loading label="Loading database analytics…" /> : overview && <>
      <div className="stat-grid stat-grid-three">
        <StatCard label="Total predictions" value={overview.total_predictions.toLocaleString()} detail="Database records" icon="↗" />
        <StatCard label="Average confidence" value={formatPercent(overview.average_confidence)} detail="Across all stored results" icon="◎" />
        <StatCard label="Active categories" value={Object.values(overview.vehicle_counts).filter((count) => count > 0).length} detail="Categories with predictions" icon="◇" />
      </div>
      <div className="analytics-grid">
        <Panel title="Category-wise counts" subtitle="All saved predictions"><DistributionChart counts={overview.vehicle_counts} /></Panel>
        <Panel title="Confidence distribution" subtitle="Stored predicted-class confidence in 20-point bands">
          {overview.total_predictions ? <ConfidenceChart distribution={overview.confidence_distribution} /> : <EmptyState title="No confidence data" message="A confidence distribution appears after the first saved classification." />}
        </Panel>
      </div>
      <Panel title="Prediction trends" subtitle="Daily saved predictions · last 90 days">
        {trend?.series.length ? <TrendChart data={trend.series} /> : <EmptyState title="No trend data" message="The chart will fill from prediction timestamps as classifications are saved." />}
      </Panel>
      <p className="data-source-note">All counts and confidence buckets are calculated by the API from SQLite prediction records.</p>
    </>}
  </>
}
