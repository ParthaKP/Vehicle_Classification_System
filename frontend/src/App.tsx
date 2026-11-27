import { Route, Routes, useNavigate } from "react-router-dom"
import AppShell from "./components/AppShell"
import AnalyticsPage from "./pages/AnalyticsPage"
import BatchPage from "./pages/BatchPage"
import ClassifyPage from "./pages/ClassifyPage"
import DashboardPage from "./pages/DashboardPage"
import HistoryPage from "./pages/HistoryPage"
import ModelPage from "./pages/ModelPage"
import { Button, PageHeading } from "./components/UI"

function NotFound() {
  const navigate = useNavigate()
  return <><PageHeading title="Page not found" description="This route is not part of the vehicle intelligence workspace." /><Button onClick={() => navigate("/")}>Return to dashboard</Button></>
}

export default function App() {
  return <Routes><Route element={<AppShell />}>
    <Route index element={<DashboardPage />} />
    <Route path="/classify" element={<ClassifyPage />} />
    <Route path="/batch" element={<BatchPage />} />
    <Route path="/history" element={<HistoryPage />} />
    <Route path="/analytics" element={<AnalyticsPage />} />
    <Route path="/model" element={<ModelPage />} />
    <Route path="*" element={<NotFound />} />
  </Route></Routes>
}
