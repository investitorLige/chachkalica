// Types and URL helpers for the eval pages: model preview, hard images,
// compare evals, head to head (console/eval_pages.py).

import { api } from "@/lib/api"

/** A box as the classic preview / hard-images endpoints send it (normalised centre xywh). */
export type Box = { cx: number; cy: number; w: number; h: number; class_name?: string; class_id?: number; confidence?: number }

// ── model preview (GET /api/models/preview) ──
export type PreviewContext = {
  model: { pk: number; name: string; arch: string }
  dataset: { pk: number; name: string }
  pipeline: string
  pipeline_label: string
  settings: { key: string; value: string }[]
  label_source: string
  annotator: string
  has_labels: boolean
  label_dir: string
  images: string[]
  query: string
  urls: { data: string; image: string; thumb: string; classic: string }
}
export type PreviewFrame = {
  predictions: Box[]
  ground_truth: Box[]
  classes: Record<string, string>
  image: string
  index: number
  count: number
}

// ── hard images (GET /api/hard-images) ──
export type HardRow = {
  name: string
  difficulty: number | null; precision: number | null; recall: number | null; f1: number | null
  missed: number | null; false_positives: number | null; wrong_class: number | null
  loc_error: number | null; localization_penalty: number | null; total_errors: number | null
  num_predictions: number | null; num_ground_truth: number | null
}
export type HardContext = {
  source: "model" | "eval" | "run"
  title: string
  subject: string
  query: string
  run_choices: { run_name: string; count: number }[]
  run_name?: string | null
  dataset: { pk: number; name: string } | null
  metric: string; metric_description: string
  iou_threshold: number | null; score_threshold: number | null
  operating_nms_threshold: number | null; max_display_predictions: number | null
  images: HardRow[]
  urls: { data: string; image: string; classic: string; thumb?: string; tag_analytics?: string }
}
export type HardFrame = Omit<HardRow, "name"> & {
  predictions: Box[]; ground_truth: Box[]; image: string; image_token: string; index: number; count: number
}

// ── compare (GET /api/evals/compare, /api/evals/head-to-head) ──
export type Column = {
  id: number | string; kind: "base" | "pipeline"; orig_id: number
  model: string; arch: string; dataset: string; evaluated_at: string | null
  hard_images_url: string | null; tag_analytics_url: string | null; tag_analytics_note: string
  console_hard_images: string | null; console_tag_analytics: string | null
}
export type Cell = { value: number | null; is_best: boolean }
export type ConfusionData = {
  labels: string[]; background_index: number; floor: number
  matched: [number, number, number, number][]; false_positives: [number, number, number][]; misses: number[]
}
export type ConfusionCard = {
  id: number | string; model: string; arch: string; dataset: string; axis: string[]
  iou_threshold: number | null; conf_threshold: number | null
  rows: { label: string; is_background: boolean; cells: { value: number; is_diagonal: boolean; is_background: boolean; intensity: number }[] }[]
  interactive: ConfusionData | null
}
export type CompareBase = {
  columns: Column[]
  overall_rows: { label: string; cells: Cell[] }[]
  class_rows: { class_name: string; ap50: Cell[]; ap50_95: Cell[] }[]
  confusion_matrices: ConfusionCard[]
  eval_tokens: string
  tag_compare_url: string
  classic: string
}
export type Compare = CompareBase & { title: string; messages: { level: string; text: string }[] }

export type Delta = { a: number | null; b: number | null; delta: number | null; a_text: string; b_text: string; delta_text: string; better: "a" | "b" | null | "" }
export type PairRow = {
  image: string; gt: number; found_a: number; found_b: number; fp_a: number; fp_b: number
  errors_a: number; errors_b: number; gain: number
}
export type Paired = {
  iou: number; score_threshold_a: number; score_threshold_b: number
  boxes: { both: number; only_a: number; only_b: number; neither: number; total: number; net: number; p_value: number | null; chance_note: string }
  false_positives: { a: number; b: number }
  class_rows: { class_name: string; both: number; only_a: number; only_b: number; neither: number; net: number; p_value: number | null }[]
  images: { shared: number; only_in_a: number; only_in_b: number; b_better: number; a_better: number; tied_wrong: number; clean: number }
  b_better: PairRow[]; a_better: PairRow[]
  unpaired_boxes: number; limit: number
}
export type H2H = {
  a: Column; b: Column
  overview: { rows: (Delta & { key: string; label: string })[]; verdict: string }
  class_deltas: { class_name: string; ap50: Delta; ap50_95: Delta; precision: Delta; recall: Delta }[]
  paired: Paired | null; paired_error: string | null
  warnings: string[]
  image_url_a: string; image_url_b: string
}
export type HeadToHead =
  | { refused: true; problems: string[]; eval_a: string; eval_b: string; classic: string }
  | (CompareBase & { refused: false; title: string; h2h: H2H })

// ── tag-analytics/compare/ (classic JSON, lazy) ──
export type CompareTags = {
  curve_tags: { name: string; label: string; kind: string; unit: string; scale: string; x_format: string; metrics: [string, string][] }[]
  tags: { name: string; label: string; kind: string; source?: string }[]
  columns: string[]
  frame_metrics: [string, string][]; box_metrics: [string, string][]; person_metrics: [string, string][]
  notes: string[]
}
export type CompareConfidence = {
  series: {
    label: string; dataset: string; thresholds: number[]
    precision: (number | null)[]; recall: (number | null)[]; f1: (number | null)[]
    best: { threshold: number; f1: number; precision?: number; recall?: number } | null
    score_threshold: number
    operating: { precision: number | null; recall: number | null; f1: number | null }
  }[]
  notes?: string[]
}
export type CompareMeasure = {
  name: string; label: string; unit: string; kind: string; metric: string; metric_label: string
  scale: string; x_format: string; metrics: [string, string][]
  series: { label: string; absent: boolean; detail?: string; overall?: number | null; points: { x: number; n: number; value: number | null; low?: number | null; high?: number | null }[] }[]
  notes?: string[]
}
export type CompareTag = {
  tag: string; label: string; metric: string; metric_label: string; kind: string; population_label: string
  columns: { label: string; absent: boolean }[]
  rows: { value: string; cells: { value: number | null; population: number | null; absent: boolean; is_best?: boolean; mismatched_kind?: boolean }[] }[]
  warnings?: string[]; notes?: string[]; error?: string
}

/** GET the classic tag-analytics/compare/ endpoint for these eval tokens. */
export function tagCompare<T>(url: string, tokens: string, params: Record<string, string>) {
  return api.get<T>(`${url}?${new URLSearchParams({ evals: tokens, ...params })}`)
}

/** Series colours, in fixed order (the console's chart tokens). */
export const SERIES = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)"]

/** Colours for drawn boxes: ground truth and predictions. */
export const GT_COLOR = "var(--state-ok)"
export const PRED_COLOR = "var(--chart-2)"
