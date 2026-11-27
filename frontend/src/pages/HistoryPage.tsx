import { useEffect, useState } from "react"
import { useSearchParams } from "react-router-dom"
import { api, errorMessage } from "../api/client"
import type { ModelInfo, Prediction, PredictionPage as PredictionPageData } from "../api/types"
import { Button, EmptyState, ErrorBanner, formatDate, formatPercent, Loading, PageHeading, Panel } from "../components/UI"
import { ProbabilityChart } from "../components/Charts"

const PAGE_SIZE = 12

export default function HistoryPage() {
  const [params, setParams] = useSearchParams()
  const [search, setSearch] = useState(params.get("search") || "")
  const [className, setClassName] = useState("")
  const [page, setPage] = useState<PredictionPageData | null>(null)
  const [classes, setClasses] = useState<string[]>([])
  const [selected, setSelected] = useState<Prediction | null>(null)
  const [loading, setLoading] = useState(true)
  const [detailLoading, setDetailLoading] = useState(false)
  const [error, setError] = useState("")
  const [detailError, setDetailError] = useState("")
  const offset = Number(params.get("offset") || "0")
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1

  useEffect(() => {
    let active = true
    const timer = window.setTimeout(async () => {
      setLoading(true); setError("")
      try {
        const [data, info] = await Promise.all([
          api.history({ offset, limit: PAGE_SIZE, class_name: className || undefined, search: search.trim() || undefined }),
          api.modelInfo(),
        ])
        if (active) { setPage(data); setClasses(info.supported_classes) }
      } catch (cause) { if (active) setError(errorMessage(cause)) }
      finally { if (active) setLoading(false) }
    }, 180)
    return () => { active = false; window.clearTimeout(timer) }
  }, [offset, className, search])

  useEffect(() => {
    const id = Number(params.get("prediction"))
    if (!id) return
    let active = true
    setDetailLoading(true)
    api.prediction(id).then((row) => { if (active) setSelected(row) })
      .catch((cause) => { if (active) setDetailError(errorMessage(cause)) })
      .finally(() => { if (active) setDetailLoading(false) })
    return () => { active = false }
  }, [params])

  const updateSearch = (value: string) => { setSearch(value); setParams(value ? { search: value, offset: "0" } : {}) }
  const updatePage = (nextOffset: number) => setParams({
    ...(search ? { search } : {}), offset: String(nextOffset),
  })
  const openDetail = async (id: number) => {
    setDetailLoading(true); setDetailError("")
    try { const row = await api.prediction(id); setSelected(row); setParams({ ...(search ? { search } : {}), offset: String(offset), prediction: String(id) }) }
    catch (cause) { setDetailError(errorMessage(cause)) }
    finally { setDetailLoading(false) }
  }
  const closeDetail = () => { setSelected(null); setParams(search ? { search, offset: String(offset) } : { offset: String(offset) }) }
  const pages = Math.max(1, Math.ceil((page?.total || 0) / PAGE_SIZE))

  return <>
    <PageHeading title="Prediction history" description="Search and inspect classifications saved by the backend." />
    {error && <ErrorBanner message={error} />}
    <Panel title="Saved predictions" subtitle={`${page?.total ?? "—"} matching records`}>
      <div className="history-filters">
        <label className="search-control"><span>⌕</span><input value={search} onChange={(event) => updateSearch(event.target.value)} placeholder="Search filename, category or ID" /></label>
        <select className="select-control" value={className} onChange={(event) => { setClassName(event.target.value); updatePage(0) }} aria-label="Filter by category">
          <option value="">All categories</option>{classes.map((item) => <option key={item} value={item}>{item}</option>)}
        </select>
      </div>
      {loading ? <Loading label="Loading saved predictions…" /> : page?.items.length ? <>
        <div className="table-scroll"><table className="data-table"><thead><tr><th>ID</th><th>Filename</th><th>Category</th><th>Confidence</th><th>Model</th><th>Date and time</th><th /></tr></thead>
          <tbody>{page.items.map((row) => <tr key={row.id} onClick={() => void openDetail(row.id)} className="clickable-row">
            <td className="id-cell">#{row.id}</td><td className="filename-cell">{row.original_filename}</td>
            <td><span className="class-pill">{row.predicted_class}</span></td><td>{formatPercent(row.confidence)}</td>
            <td>{row.model_name}</td><td>{formatDate(row.timestamp)}</td><td><button className="text-button" onClick={(event) => { event.stopPropagation(); void openDetail(row.id) }}>Details</button></td>
          </tr>)}</tbody></table></div>
        <div className="pagination"><span>Page {currentPage} of {pages}</span><div><Button variant="secondary" disabled={offset <= 0} onClick={() => updatePage(Math.max(0, offset - PAGE_SIZE))}>Previous</Button><Button variant="secondary" disabled={offset + PAGE_SIZE >= (page?.total || 0)} onClick={() => updatePage(offset + PAGE_SIZE)}>Next</Button></div></div>
      </> : <EmptyState title="No matching predictions" message="Completed classifications will be listed here. Try clearing the filters or classify an image." />}
    </Panel>
    {detailError && <ErrorBanner message={detailError} />}
    {(selected || detailLoading) && <div className="modal-backdrop" role="presentation" onClick={(event) => { if (event.target === event.currentTarget) closeDetail() }}>
      <section className="detail-modal" role="dialog" aria-modal="true" aria-label="Prediction details">
        <div className="modal-heading"><div><p className="eyebrow">SAVED PREDICTION</p><h2>{selected ? `Record #${selected.id}` : "Loading record…"}</h2></div><button className="icon-button" onClick={closeDetail} aria-label="Close details">×</button></div>
        {detailLoading && !selected ? <Loading /> : selected && <>
          <div className="detail-facts"><span>Filename<strong>{selected.original_filename}</strong></span><span>Category<strong>{selected.predicted_class}</strong></span><span>Confidence<strong>{formatPercent(selected.confidence)}</strong></span><span>Model<strong>{selected.model_name}</strong></span><span>Processing<strong>{selected.processing_time_ms.toFixed(1)} ms</strong></span><span>Timestamp<strong>{formatDate(selected.timestamp)}</strong></span></div>
          <h3 className="subheading">Class probabilities</h3><ProbabilityChart probabilities={selected.probabilities} />
        </>}
      </section>
    </div>}
  </>
}
