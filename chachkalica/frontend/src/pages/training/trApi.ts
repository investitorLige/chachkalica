// Types for the training group's native pages. Every shell comes from
// console/training_pages.py, which reads the classic admin view's own context;
// live data (polls, images) comes straight from the classic endpoints.

import { api, classicUrl } from "@/lib/api"
import type { Epoch } from "@/lib/types"

type Msg = { level: string; text: string }

/** `_report_data`: the live report's poll payload (classic `report/metrics/`). */
export type ReportData = {
  status: string
  total_epochs: number | null
  runs: { run_name: string; epochs: Epoch[]; has_hard_images: boolean; hard_image_count: number; query: string }[]
}

export type TrainingReportCtx = {
  pk: number
  label: string
  status: string
  status_display: string
  experiment: string | null
  experiment_pk: number | null
  resource: "training.trainingrun" | "training.finetuningrun"
  started_at: string | null
  finished_at: string | null
  last_error: string
  report: ReportData
  hard_images: {
    metric: string
    metric_description: string
    iou_threshold: number | null
    score_threshold: number | null
    operating_nms_threshold: number | null
    max_display_predictions: number | null
  }
  urls: { metrics: string; hard_data: string; hard_image: string; classic: string; classic_change: string }
}

/** Normalized centre box, as the trainer writes them. */
export type NBox = { cx: number; cy: number; w: number; h: number; class_name?: string; confidence?: number }

export type HardImage = {
  predictions: NBox[]
  ground_truth: NBox[]
  image: string
  image_token: string
  difficulty: number | null
  precision: number | null
  recall: number | null
  f1: number | null
  missed: number | null
  false_positives: number | null
  wrong_class: number | null
  loc_error: number | null
  localization_penalty: number | null
  total_errors: number | null
  num_predictions: number | null
  num_ground_truth: number | null
  index: number
  count: number
}

export type CropEntry = {
  crop_image?: string
  crop_label?: string
  labels?: number
  full_frame?: boolean
  source_image_path?: string
  source_labels?: number
  source_labels_dropped?: number
  crop_size?: [number, number]
  offset?: [number, number]
}

export type CropSummary = {
  frames?: number
  frames_with_people?: number
  frames_without_people?: number
  full_frame_fallback?: boolean
  person_crops?: number
  full_frames?: number
  labels_dropped?: number
  labels_total?: number
  frames_with_dropped_labels?: number
}

export type CropReviewCtx = {
  pk: number
  label: string
  status: string
  status_display: string
  awaiting_review: boolean
  cropping: boolean
  resource: string
  datasets: { key: string; role: string; name: string; active: boolean }[]
  selected: { key: string; role: string; name: string; summary: CropSummary } | null
  filters: { key: string; label: string; active: boolean }[]
  cards: { entry: CropEntry; source_name: string; image_url: string; boxes: (NBox & { cls: number; name: string })[] }[]
  matched: number
  page: number
  pages: number
  page_size: number
  urls: { classic: string; classic_change: string }
  messages?: Msg[]
}

export type BestEpochCtx = {
  pk: number
  run_name: string
  run_pk: number
  model_arch: string
  train_dataset_name: string
  checkpoint: string
  run_dir: string
  best_epoch: number | null
  best_loss: number | null
  map50: number | null
  map50_95: number | null
  error: string
  entry: Record<string, unknown> | null
  entry_yaml: string
  val: Record<string, unknown> | null
  val_yaml: string
  test: Record<string, unknown> | null
  test_yaml: string
  urls: { classic: string; classic_list: string }
}

export type Pctl = { mean?: number | null; p50?: number | null; p90?: number | null; p99?: number | null; min?: number | null; max?: number | null }

export type InfRun = {
  status: string
  status_display?: string
  images_processed: number
  images_total: number | null
  errors_count: number
  detections_total: number
  last_error: string
  terminal: boolean
  fps: number | null
  p50_ms: number | null
  timing_source: string | null
}

export type InfRow = {
  pk: number
  seq: number
  image: string
  detections: number
  model_ms: number | null
  request_ms: number | null
  error: string
}

export type InferenceReportCtx = {
  pk: number
  title: string
  dataset: string
  dataset_pk: number | null
  model_label: string
  model_source: string
  model_source_display: string
  pipeline: string
  image_limit: number | null
  warmup: number | null
  run: InfRun
  timings: {
    fps?: number | null
    timing_source?: string
    model_ms?: Pctl | null
    request_ms?: Pctl | null
    request_fps?: number | null
    wall_fps?: number | null
    images_timed?: number | null
    warmup?: number | null
  }
  stage_rows: { name: string; share: number; percent: number; mean_ms: number | null }[]
  geometry: { label: string; value: unknown }[]
  rows: InfRow[]
  shown: number
  total_rows: number
  row_limit: number
  thumb_width: number
  only_detections: boolean
  live_append: boolean
  last_seq: number
  urls: { progress: string; image: string; classic: string; classic_list: string }
  messages?: Msg[]
}

/** GET a classic admin JSON endpoint (section-prefixed). */
export const classicGet = <T,>(url: string, q: Record<string, string | number>) =>
  api.get<T>(`${classicUrl(url)}?${new URLSearchParams(Object.fromEntries(Object.entries(q).map(([k, v]) => [k, String(v)])))}`)

export const fixed = (v: number | null | undefined, d = 1) => (v == null || !Number.isFinite(v) ? "—" : v.toFixed(d))

export const PANEL = "rounded-md border border-graphite-800 bg-graphite-900"
