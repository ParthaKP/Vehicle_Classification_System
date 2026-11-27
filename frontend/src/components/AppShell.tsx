import { useEffect, useState } from "react"
import { NavLink, Outlet } from "react-router-dom"
import { api } from "../api/client"
import type { Health } from "../api/types"

const navigation = [
  { to: "/", label: "Dashboard", icon: "▦", end: true },
  { to: "/classify", label: "Classify image", icon: "＋" },
  { to: "/batch", label: "Batch classify", icon: "▧" },
  { to: "/history", label: "Prediction history", icon: "◷" },
  { to: "/analytics", label: "Analytics", icon: "⌁" },
  { to: "/model", label: "Model performance", icon: "⌘" },
]

export default function AppShell() {
  const [health, setHealth] = useState<Health | null>(null)
  const [disconnected, setDisconnected] = useState(false)
  const [dark, setDark] = useState(() => localStorage.getItem("vcs-theme") === "dark")

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark)
    localStorage.setItem("vcs-theme", dark ? "dark" : "light")
  }, [dark])

  useEffect(() => {
    let active = true
    const check = async () => {
      try {
        const result = await api.health()
        if (active) { setHealth(result); setDisconnected(false) }
      } catch {
        if (active) setDisconnected(true)
      }
    }
    void check()
    const timer = window.setInterval(check, 30000)
    return () => { active = false; window.clearInterval(timer) }
  }, [])

  const available = !disconnected && health?.backend_status === "ok"
  const statusText = disconnected ? "API disconnected" : health ? (health.model_available && health.database_status === "ok" ? "All systems online" : "Service needs attention") : "Connecting to API"

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">V</div><div><strong>VCS<span>.</span></strong><small>INTELLIGENCE PLATFORM</small></div></div>
      <p className="nav-caption">WORKSPACE</p>
      <nav className="main-nav" aria-label="Main navigation">
        {navigation.map((item) => <NavLink key={item.to} to={item.to} end={item.end} className={({ isActive }) => `nav-link ${isActive ? "nav-active" : ""}`}>
          <span className="nav-icon">{item.icon}</span><span>{item.label}</span>
        </NavLink>)}
      </nav>
      <div className="sidebar-footer"><span className="sidebar-dot" />MODEL-POWERED INFERENCE</div>
    </aside>
    <div className="main-column">
      <header className="topbar">
        <div className={`connection-pill ${available ? "connected" : disconnected ? "disconnected" : ""}`}><span className="connection-dot" />{statusText}</div>
        <div className="topbar-right"><span className="topbar-label">INTELLIGENT TRANSPORTATION</span>
          <button className="theme-toggle" onClick={() => setDark((value) => !value)} aria-label={dark ? "Switch to light theme" : "Switch to dark theme"} title="Toggle theme">{dark ? "☀" : "☾"}</button>
          <div className="user-mark">ML</div>
        </div>
      </header>
      {disconnected && <div className="connection-alert">The API is unreachable. Start the FastAPI service to load data and classify images.</div>}
      {health && !disconnected && (!health.model_available || health.database_status !== "ok") && <div className="connection-alert">Backend status: {health.status}. Model: {health.model_status}; database: {health.database_status}.</div>}
      <main className="content"><Outlet /></main>
      <footer className="app-footer"><span>Vehicle Classification System</span><span>Powered by trained CNN inference</span></footer>
    </div>
    <nav className="mobile-nav" aria-label="Mobile navigation">
      {navigation.map((item) => <NavLink key={item.to} to={item.to} end={item.end} className={({ isActive }) => `mobile-nav-link ${isActive ? "nav-active" : ""}`}><span>{item.icon}</span><small>{item.label}</small></NavLink>)}
    </nav>
  </div>
}
