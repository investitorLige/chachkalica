// Types for the report pages (console/report_pages.py and the classic JSON endpoints they reuse).

import { toast } from "sonner"

export type Msg = { level: string; text: string }

export function toastMessages(msgs: Msg[] | undefined) {
  for (const m of msgs ?? []) {
    if (m.level === "error") toast.error(m.text)
    else if (m.level === "warning") toast.warning(m.text)
    else toast.success(m.text)
  }
}

// ── bundle benchmarks ───────────────────────────────────────────────────────

export type Stage = {
  id: string
  label: string
  depth?: number
  ms?: number | null
  pct?: number | null
  coverage?: string
  calls_per_frame?: number | null
}

export type KernelRow = {
  name: string
  full_name?: string
  time_pct?: number | null
  total_ms?: number | null
  instances?: number | null
  avg_us?: number | null
  med_us?: number | null
}

export type Cell = {
  batch: number
  concurrency: number
  error?: string
  latency_ms?: { p50?: number; p90?: number; p99?: number; mean?: number; std?: number; samples?: number }
  latency_source?: string
  fps?: number | null
  fps_per_stream?: number | null
  frames?: number | null
  detections_mean?: number | null
  gpu_busy_pct?: number | null
  util_method?: string
  mem?: { load_delta_mb?: number | null; torch_peak_mb?: number | null; nvml_peak_mb?: number | null; host_rss_peak_mb?: number | null }
  power?: { mean_w?: number | null; peak_w?: number | null; mean_sm_clock_mhz?: number | null; throttle_reasons?: string[] }
  coldstart?: { build_runtime_ms?: number | null; detector_load_ms?: number | null; model_load_ms?: number | null; first_call_ms?: number | null }
  instruments?: {
    t1_wall_ms?: number | null; t2_cuda_event_ms?: number | null; t3_cupti_device_ms?: number | null
    t4_bare_model_ms?: number | null; spread_pct?: number | null; disagree?: boolean; notes?: string[]
  }
  model_calls_per_frame?: number | null
  stages?: Stage[]
  stage_pass_total_ms?: number | null
  instrumentation_overhead_ms?: number | null
  stage_diagnostics?: { plan_source?: string; probes_absent?: string[] }
}

export type BenchResult = {
  cells?: Cell[]
  bundle?: { fmt?: string; pipeline?: string; classes?: Record<string, string>; max_batch?: number | null; size_mb?: number | null }
  env?: { device?: string; gpu?: string; driver?: string; torch?: string; tensorrt?: string; onnxruntime?: string; onnx_providers?: string[] }
  config?: { image_count?: number; warmup?: number; calls?: number; images?: string }
  generated?: string
  duration_s?: number | null
  warnings?: string[]
  bare_model?: { tool?: string; error?: string }
  nsys?: {
    available?: boolean
    reason?: string
    profiled_cell?: { batch?: number; calls?: number }
    kernel_count?: number
    kernel_total_ms?: number | null
    report_file?: string
    directory?: string
    kernels?: KernelRow[]
    memory?: KernelRow[]
    api?: KernelRow[]
    counters?: string
    version?: string
  }
}

export type BenchReport = {
  pk: number
  title: string
  bundle_name: string
  bundle_path: string
  fmt: string
  status: string
  last_error: string
  contended: boolean
  batch_sizes: string
  concurrency: string
  created_at: string
  started_at: string | null
  finished_at: string | null
  result: BenchResult | null
  nsys_url: string
  classic: string
}

export type CompareRun = { id: number; label: string; fmt: string; created: string; contended: boolean; result: BenchResult }
export type BenchCompare = { title: string; runs: CompareRun[]; classic: string }

// ── VLM dataset run ─────────────────────────────────────────────────────────

export type VlmRow = {
  pk: number
  seq: number
  image: string
  text: string
  error: string
  latency_ms: number | null
  has_label: boolean
  gt: string[]
  predicted: string[]
  matched: boolean | null
  scores?: Record<string, number | null>
}

export type PerClass = { name: string; precision: number | null; recall: number | null; f1: number | null; tp: number; fp: number; fn: number; support: number }

export type VlmMetrics = {
  graded_images?: number
  exact_matches?: number
  exact_match_accuracy?: number | null
  micro?: { f1?: number | null; precision?: number | null; recall?: number | null }
  macro?: { f1?: number | null }
  unlabeled_images?: number
  per_class?: PerClass[]
  confidence?: VlmConfidence
}

/** One threshold sweep: a class, or the image-level alert. */
export type VlmSweep = {
  positives: number
  negatives: number
  ap: number | null
  auc: number | null
  tp: number
  fp: number
  fn: number
  precision: number | null
  recall: number | null
  f1: number | null
  best: { f1: number | null; threshold: number | null; precision: number | null; recall: number | null }
  /** Curve points like a base eval's: value plus the `<key>_conf` threshold that gets it. */
  points?: Record<string, number | null>
  curve: { t: number[]; p: (number | null)[]; r: (number | null)[]; f1: (number | null)[] }
}

export type VlmConfidence = {
  threshold: number
  images: number
  map: number | null
  per_class: (VlmSweep & { name: string; unscored: number })[]
  alert: VlmSweep | null
}

export type Confusion = {
  columns: string[]
  total: number
  rows: { actual: string; total: number; cells: { value: number; intensity: number; is_diagonal: boolean }[] }[]
}

export type VlmRun = {
  pk: number
  title: string
  dataset: string
  dataset_pk: number | null
  model_label: string
  image_limit: number
  grade: boolean
  negation_aware: boolean
  scored: boolean
  score_threshold: number
  unlabeled_as_negative: boolean
  classes: string[]
  prompt: string
  status: string
  status_display: string
  last_error: string
  images_processed: number
  images_total: number | null
  errors_count: number
  created_at: string
  is_terminal: boolean
  metrics: VlmMetrics
  confusion: Confusion | null
  alias_rows: { name: string; aliases: string }[]
  rows: VlmRow[]
  shown: number
  total_rows: number
  row_limit: number
  only_mismatches: boolean
  live_append: boolean
  last_seq: number
  urls: { progress: string; image: string; classic: string }
}

export type VlmProgress = {
  run: {
    status: string
    images_processed: number
    images_total: number | null
    errors_count: number
    last_error: string
    terminal: boolean
    graded_images: number | null
    exact_matches: number | null
    exact_match_accuracy: number | null
  }
  results: VlmRow[]
}

// ── VLM correction review ───────────────────────────────────────────────────

export type TagSpec = { name: string; widget?: string; choices?: string[]; max_rating?: number }

export type ReviewShell = {
  pk: number
  title: string
  dataset: string
  dataset_pk: number | null
  annotator: string
  label_source: string
  model_label: string
  propose_new_boxes: boolean
  output_annotator: string | null
  output_annotator_pk: number | null
  output_dir: string
  status: string
  status_display: string
  is_terminal: boolean
  classes: string[]
  tag_specs: TagSpec[]
  page_size: number
  urls: { data: string; image: string; apply: string; save: string; classic: string }
}

export type ProposalKind = "relabel" | "remove" | "box_tag" | "frame_tag" | "new_box"

export type Proposal = {
  id: string
  kind: ProposalKind | string
  confidence: number | null
  box?: number
  from?: unknown
  to?: unknown
  tag?: string
  class?: string
  tags?: Record<string, unknown>
  bbox?: [number, number, number, number]
}

export type Custom = { custom: unknown }
export type Pick = "keep" | "vlm" | Custom

export type ReviewFrame = {
  pk: number
  image: string
  task_id: number | null
  status: string
  error: string
  top_confidence: number | null
  proposals: {
    width?: number
    height?: number
    boxes?: { class: string; bbox: [number, number, number, number]; polygon?: number[] | null }[]
    items?: Proposal[]
  }
  applied: string[]
  choices: Record<string, Pick>
  flagged: boolean
}

export type ReviewData = {
  run: {
    status: string
    terminal: boolean
    frames_done: number
    frames_total: number | null
    errors_count: number
    last_error: string
    propose_new_boxes: boolean
    open: number
    counts: Record<string, number>
    flagged: number
  }
  total: number
  offset: number
  frames: ReviewFrame[]
}

export type ApplyResult = {
  results: Record<string, { status: string; applied?: string[]; error?: string }>
  written: number
  output: string | null
}

// ── GenAug build ────────────────────────────────────────────────────────────

export type BuildCounters = {
  status: string
  terminal: boolean
  last_error: string
  waiting_reason: string
  images_total: number
  images_selected: number
  variants_planned: number
  variants_attempted: number
  variants_accepted: number
  variants_rejected: number
  variants_errored: number
  variants_cached: number
  acceptance_rate: number | null
}

export type ManifestRecord = {
  source?: string
  generated?: string
  cache?: string
  augmentation?: string
  seed?: number | string
  cached?: boolean
  references?: string[]
  error?: string
  accepted?: boolean
  validation?: { reason?: string } | null
}

export type BuildReport = {
  pk: number
  title: string
  output_name: string
  source_dataset: string
  source_dataset_pk: number
  output_dataset_pk: number | null
  prompt_count: number
  fraction: number
  variants_per_image: number
  editor: string
  transformer: string
  lightning: boolean
  keep_labels: boolean
  created_at: string
  counters: BuildCounters
  summary: string
  records: ManifestRecord[]
  urls: { progress: string; image: string; studio: string | null; classic: string }
}
