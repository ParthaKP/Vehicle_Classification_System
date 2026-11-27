import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts"
import type { ModelEvaluation, TrendDay } from "../api/types"

const palette = ["#13b8a6", "#5485ed", "#f5a84a", "#9a78e8", "#ef7283", "#48a7c7"]
const axis = { fill: "#8290a5", fontSize: 11 }

export function DistributionChart({ counts }: { counts: Record<string, number> }) {
  const data = Object.entries(counts).map(([name, count]) => ({ name, count }))
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%">
    <BarChart data={data} margin={{ top: 8, right: 8, bottom: 8, left: -18 }}>
      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--chart-grid)" />
      <XAxis dataKey="name" tick={axis} axisLine={false} tickLine={false} interval={0} />
      <YAxis tick={axis} axisLine={false} tickLine={false} allowDecimals={false} />
      <Tooltip cursor={{ fill: "var(--chart-hover)" }} />
      <Bar dataKey="count" name="Predictions" radius={[5, 5, 0, 0]}>
        {data.map((entry, index) => <Cell key={entry.name} fill={palette[index % palette.length]} />)}
      </Bar>
    </BarChart>
  </ResponsiveContainer></div>
}

export function TrendChart({ data }: { data: TrendDay[] }) {
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%">
    <LineChart data={data} margin={{ top: 8, right: 12, bottom: 8, left: -18 }}>
      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--chart-grid)" />
      <XAxis dataKey="date" tick={axis} axisLine={false} tickLine={false} />
      <YAxis tick={axis} axisLine={false} tickLine={false} allowDecimals={false} />
      <Tooltip />
      <Line type="monotone" dataKey="total" name="Classifications" stroke="#13b8a6" strokeWidth={3} dot={{ r: 3 }} activeDot={{ r: 5 }} />
    </LineChart>
  </ResponsiveContainer></div>
}

export function ConfidenceChart({ distribution }: { distribution: Record<string, number> }) {
  const data = Object.entries(distribution).map(([range, count]) => ({ range, count }))
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%">
    <BarChart data={data} margin={{ top: 8, right: 8, bottom: 8, left: -18 }}>
      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--chart-grid)" />
      <XAxis dataKey="range" tick={axis} axisLine={false} tickLine={false} />
      <YAxis tick={axis} axisLine={false} tickLine={false} allowDecimals={false} />
      <Tooltip />
      <Bar dataKey="count" name="Predictions" fill="#5485ed" radius={[5, 5, 0, 0]} />
    </BarChart>
  </ResponsiveContainer></div>
}

export function ProbabilityChart({ probabilities }: { probabilities: Record<string, number> }) {
  const data = Object.entries(probabilities).map(([name, value]) => ({ name, value: value * 100 })).sort((a, b) => b.value - a.value)
  return <div className="probability-chart"><ResponsiveContainer width="100%" height={Math.max(210, data.length * 39)}>
    <BarChart data={data} layout="vertical" margin={{ top: 4, right: 22, bottom: 4, left: 8 }}>
      <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="var(--chart-grid)" />
      <XAxis type="number" domain={[0, 100]} tickFormatter={(value) => `${value}%`} tick={axis} axisLine={false} tickLine={false} />
      <YAxis type="category" dataKey="name" width={88} tick={axis} axisLine={false} tickLine={false} />
      <Tooltip formatter={(value) => [`${Number(value).toFixed(2)}%`, "Probability"]} />
      <Bar dataKey="value" name="Probability" fill="#13b8a6" radius={[0, 5, 5, 0]} />
    </BarChart>
  </ResponsiveContainer></div>
}

export function ComparisonChart({ models }: { models: Record<string, ModelEvaluation> }) {
  const data = Object.values(models).map((model) => ({
    model: model.model_name,
    Accuracy: model.accuracy,
    "Macro precision": model.macro_precision,
    "Macro recall": model.macro_recall,
    "Macro F1": model.macro_f1,
  }))
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%">
    <BarChart data={data} margin={{ top: 8, right: 10, bottom: 8, left: -8 }}>
      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--chart-grid)" />
      <XAxis dataKey="model" tick={axis} axisLine={false} tickLine={false} />
      <YAxis domain={[0, 1]} tickFormatter={(value) => `${Math.round(Number(value) * 100)}%`} tick={axis} axisLine={false} tickLine={false} />
      <Tooltip formatter={(value) => [`${(Number(value) * 100).toFixed(2)}%`]} />
      <Legend />
      <Bar dataKey="Accuracy" fill="#13b8a6" radius={[4, 4, 0, 0]} />
      <Bar dataKey="Macro precision" fill="#5485ed" radius={[4, 4, 0, 0]} />
      <Bar dataKey="Macro recall" fill="#f5a84a" radius={[4, 4, 0, 0]} />
      <Bar dataKey="Macro F1" fill="#9a78e8" radius={[4, 4, 0, 0]} />
    </BarChart>
  </ResponsiveContainer></div>
}

export function PerClassChart({ metrics }: { metrics: ModelEvaluation["per_class"] }) {
  const data = Object.entries(metrics).map(([name, metric]) => ({ name, Precision: metric.precision, Recall: metric.recall, F1: metric.f1_score }))
  return <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%">
    <BarChart data={data} margin={{ top: 8, right: 8, bottom: 8, left: -8 }}>
      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--chart-grid)" />
      <XAxis dataKey="name" tick={axis} axisLine={false} tickLine={false} interval={0} />
      <YAxis domain={[0, 1]} tick={axis} axisLine={false} tickLine={false} />
      <Tooltip formatter={(value) => [`${(Number(value) * 100).toFixed(2)}%`]} />
      <Legend />
      <Bar dataKey="Precision" fill="#13b8a6" />
      <Bar dataKey="Recall" fill="#5485ed" />
      <Bar dataKey="F1" fill="#f5a84a" />
    </BarChart>
  </ResponsiveContainer></div>
}

export function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const maximum = Math.max(1, ...matrix.flat())
  return <div className="matrix-scroll"><table className="matrix-table">
    <thead><tr><th>Actual ↓ / Predicted →</th>{labels.map((label) => <th key={label}>{label}</th>)}</tr></thead>
    <tbody>{matrix.map((row, rowIndex) => <tr key={labels[rowIndex]}><th>{labels[rowIndex]}</th>{row.map((value, columnIndex) => {
      const intensity = value / maximum
      return <td key={labels[columnIndex]} style={{ backgroundColor: `rgba(19, 184, 166, ${0.08 + intensity * 0.72})`, color: intensity > 0.55 ? "#063b36" : "var(--text-primary)" }}>{value}</td>
    })}</tr>)}</tbody>
  </table></div>
}
