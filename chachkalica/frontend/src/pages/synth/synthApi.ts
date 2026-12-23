// Types for /api/synth/* (synthgen/console_api.py).

export type Bucket = "missed" | "low" | "known" | "failed" | "unscored"

export type Box = { cls: string; conf?: number; box: [number, number, number, number] }

export type SliceRow = {
  key: string; n: number; missed: number; low: number; known: number
  miss_pct: number; signal_pct: number; mean_score: number
}
export type Slice = { key: string; label: string; kind: "category" | "number" | "size" | "band"; rows: SliceRow[]; spread: number }

export type Frame = {
  pk: number; key: string; file: string; bucket: Bucket; score: number | null
  attrs: Record<string, string | number | boolean>; metrics: Record<string, number>
  detections: Box[]; labels: Box[]; width: number | null; height: number | null
  prompt: string; seed: number | null; rejected: boolean; migrated_dataset: string
  slices: Record<string, string>
  size: { box: [number, number, number, number]; source: "label" | "dataset" | "detection"; width_pct: number; area_pct: number } | null
}

export type RunSummary = {
  pk: number; title: string; folder: string; created_on: string | null; scenario: string; round: number | null
  frame_count: number; missed: number; low: number; known: number; failed: number
  signal_pct: number | null; miss_pct: number | null; status: string
  scored: boolean; unscored: number
}

export type Migration = {
  pk: number; dataset_name: string; new_dataset: boolean; buckets: string[]; frames: number
  status: string; copied: number; labelled: number; unlabelled: number; error: string
  created_at: string; finished_at: string | null; dataset_pk: number | null
  export?: ExportProfile | null
}

export type ExportProfile = {
  preset?: string; height: number | number[]; codec: string; bitrate_kbps: number | number[]
  fps: number; frames: number; noise: number
}

export type RunReport = RunSummary & {
  node: { pk: number; name: string }
  problems: string[]; summary: string; notes: string; synced_at: string | null; image_count: number
  known_at: number; threshold: number
  meta: {
    generator?: Record<string, unknown>; detector?: Record<string, unknown>
    band?: { metric?: string; min?: number; max?: number; label?: string; unit?: string }
    cast?: Record<string, unknown>; source?: Record<string, unknown>
    links?: { label: string; url: string }[]; timing?: { duration_s?: number; failures?: number }
    tags?: string[]; parent?: string; dimensions?: string[]
    scorings?: Scoring[]
  }
  jobs: Job[]
  made_by: Job | null
  can_launch: boolean
  counts: { rejected: number; migrated: number; with_labels: number }
  slices: Slice[]
  band: { metric: string; label: string; unit: string; min: number | null; max: number | null; n: number; outside: number; lo: number; hi: number; median: number } | null
  histogram: { lo: number; hi: number; n: number }[]
  frames: Frame[]
  migrations: Migration[]
  history: RunSummary[]
  datasets: { pk: number; name: string }[]
  default_dataset_name: string
  default_class: string
  export_presets: Record<string, ExportProfile>
  default_export: string
  messages?: { level: string; text: string }[]
}

export const imageUrl = (pk: number, thumb = false) => `/api/synth/frames/${pk}/image${thumb ? "?thumb=1" : ""}`

export const BUCKET_LABEL: Record<Bucket, string> = {
  missed: "missed", low: "found, low", known: "already known", failed: "failed", unscored: "not scored",
}

export type Scoring = {
  at: string; detector: Record<string, unknown>; known_at: number; job: string | null
  frames: number; scored: number; duration_s: number; folder: string
}

export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled" | "lost"

export type Job = {
  pk: number; kind: "generate" | "score"; job_id: string; folder: string; title: string
  status: JobStatus; frame_count: number
  progress: { done: number | null; total: number | null; message: string }
  error: string; exit_code: number | null; cancel_requested: boolean
  created_at: string; started_at: string | null; finished_at: string | null
  node: { pk: number; name: string }
  run: { pk: number; title: string } | null
  detector: string | null
  preview: boolean
}
export type JobFrame = {
  key: string; file: string; prompt: string; seed: number | null; attrs: Record<string, string>
  width: number | null; height: number | null; failed: boolean
}
export type JobFrames = { status: JobStatus; frames: JobFrame[]; problems?: string[]; error?: string }

export type Runner = {
  alive?: boolean; age_s?: number | null; kinds?: string[]; busy?: string | null
  host?: string; user?: string; delivery?: string; live?: boolean; error?: string
}

export type JobDetail = Job & {
  params: Record<string, unknown>; log: string; refreshed_at: string | null
  runner: Runner | null
  messages?: { level: string; text: string }[]
}

export type LaunchNode = { pk: number; name: string; can_launch: boolean; in_gpu_pool: boolean; runner: Runner | null }

export type Generator = {
  model: string; label: string; lora: string | null; lora_scale: number; steps: number; cfg: number
  width: number; height: number; seed: number; sampler: string
}

export type PromptSpec = {
  template: string; negative: string; attributes: Record<string, string[]>
  mode: "grid" | "random"; repeats: number; count: number; seed_mode: "increment" | "random"; shuffle?: boolean
}

export type GenerateContext = {
  kind: "generate"; nodes: LaunchNode[]; max_frames: number; today: string
  parents: { folder: string; title: string }[]
  defaults: {
    node: number | null
    run: { title: string; summary: string; scenario: string; round: number | null; tags: string[]; parent: string }
    generator: Generator; prompt: PromptSpec; extra: Record<string, unknown>
  }
}

export type Detector = {
  name: string; weights: string; script: string; threshold: number; classes: string[]; target_class: string | null
}
export type Band = { metric: string; min: number; max: number; label: string; unit: string }

export type ScoreContext = {
  kind: "score"; nodes: LaunchNode[]
  runs: (RunSummary & { node: { pk: number; name: string }; detector: string | null; launchable: boolean; busy: boolean })[]
  defaults: { run: number | null; detector: Detector; known_at: number; band: Band | null; only: "all" | "unscored"; extra: Record<string, unknown> }
}

export type Preview = {
  total: number; combinations: number; missing: string[]; unused: string[]; warnings: string[]
  sample: { id: string; prompt: string; negative_prompt: string; seed: number; attrs: Record<string, string> }[]
}

/** One frame through an export profile (camera degradation); an object URL for an <img>. */
export async function exportPreview(framePk: number, exportProfile: string | ExportProfile): Promise<{ url: string; settings: Record<string, unknown> }> {
  const { csrf, getSection } = await import("@/lib/api")
  const res = await fetch(`/api/synth/frames/${framePk}/export-preview`, {
    method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-CSRFToken": csrf(), ...(getSection() ? { "X-Section": getSection() } : {}) },
    body: JSON.stringify({ export: exportProfile }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.error || `HTTP ${res.status}`)
  }
  const settings = JSON.parse(res.headers.get("X-Export-Settings") || "{}")
  return { url: URL.createObjectURL(await res.blob()), settings }
}
