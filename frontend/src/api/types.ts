export interface Health {
  backend_status: string
  database_status: string
  model_available: boolean
  model_status: string
  status: string
}

export interface ModelInfo {
  active_model: string
  supported_classes: string[]
  input_dimensions: number[]
  normalization: string
}

export interface TopPrediction {
  class_name: string
  confidence: number
}

export interface Prediction {
  id: number
  original_filename: string
  predicted_class: string
  confidence: number
  probabilities: Record<string, number>
  top_three: TopPrediction[]
  model_name: string
  processing_time_ms: number
  timestamp: string
}

export interface BatchItem {
  filename: string
  success: boolean
  prediction: Prediction | null
  error: string | null
}

export interface BatchResult {
  results: BatchItem[]
  successful: number
  failed: number
}

export interface PredictionPage {
  items: Prediction[]
  total: number
  offset: number
  limit: number
}

export interface TrendDay {
  date: string
  total: number
  vehicle_counts: Record<string, number>
}

export interface TrendResponse {
  interval: string
  days: number
  series: TrendDay[]
}

export interface AnalyticsOverview {
  total_predictions: number
  vehicle_counts: Record<string, number>
  average_confidence: number | null
  confidence_distribution: Record<string, number>
  recent_activity: Prediction[]
}

export interface ClassMetric {
  precision: number
  recall: number
  f1_score: number
  support: number
}

export interface ModelEvaluation {
  model_name: string
  model_path: string
  test_image_count: number
  accuracy: number
  macro_precision: number
  macro_recall: number
  macro_f1: number
  weighted_precision: number
  weighted_recall: number
  weighted_f1: number
  per_class: Record<string, ClassMetric>
  confusion_matrix_labels: string[]
  confusion_matrix: number[][]
  milliseconds_per_image: number
  images_per_second: number
  model_size_megabytes: number
}

export interface ModelMetrics extends ModelEvaluation {
  comparison: Record<string, ModelEvaluation>
}
