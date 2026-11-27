import axios from "axios"
import type {
  AnalyticsOverview, BatchResult, Health, ModelInfo, ModelMetrics,
  Prediction, PredictionPage, TrendResponse,
} from "./types"

const baseURL = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api").replace(/\/$/, "")
export const http = axios.create({ baseURL, timeout: 90000 })

export function errorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail
    if (typeof detail === "string") return detail
    if (!error.response) return "The backend could not be reached. Check that the API is running."
    return `Request failed (${error.response.status}). Please try again.`
  }
  return error instanceof Error ? error.message : "An unexpected error occurred."
}

export const api = {
  health: async () => (await http.get<Health>("/health")).data,
  modelInfo: async () => (await http.get<ModelInfo>("/model/info")).data,
  modelMetrics: async () => (await http.get<ModelMetrics>("/model/metrics")).data,
  overview: async () => (await http.get<AnalyticsOverview>("/analytics/overview")).data,
  trends: async (days = 30) => (await http.get<TrendResponse>("/analytics/trends", { params: { days } })).data,
  history: async (params: { offset?: number; limit?: number; class_name?: string; search?: string } = {}) =>
    (await http.get<PredictionPage>("/predictions", { params })).data,
  prediction: async (id: number) => (await http.get<Prediction>(`/predictions/${id}`)).data,
  predict: async (file: File) => {
    const body = new FormData()
    body.append("file", file)
    return (await http.post<Prediction>("/predict", body)).data
  },
  predictBatch: async (files: File[]) => {
    const body = new FormData()
    files.forEach((file) => body.append("files", file))
    return (await http.post<BatchResult>("/predict/batch", body)).data
  },
}
