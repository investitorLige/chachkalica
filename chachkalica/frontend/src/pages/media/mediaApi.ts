// Types and helpers for the console's video and camera pages (console/media_pages.py).
// Video bytes keep coming from the classic stream/ and mjpeg/ endpoints.

import { areaFor, routes } from "@/lib/nav"
import type { NavArea } from "@/lib/types"
import type { Compare } from "@/pages/videos/veaApi"

/** One label set over a clip: `boxes[frame] = [[label, x, y, w, h, tags], …]`, x/y top-left, fractions of the frame. */
export type LabelSource = {
  name: string
  fps: number | null
  frames: number | null
  classes: string[]
  boxes: Record<string, [string, number, number, number, number, string][]>
}

export type VideoPlayCtx = {
  pk: number
  name: string
  filename: string
  negative: boolean
  source_url: string
  status: string
  status_display: string
  last_error: string
  incidents_marked: boolean
  exists: boolean
  label_sources: LabelSource[]
  urls: { stream: string; classic: string; change: string }
}

export type InferencePlayCtx = {
  pk: number
  resource: "videos.inferencejob" | "videos.marketingvideo"
  marketing: boolean
  video: { pk: number; name: string }
  model_label: string
  pipeline: string
  score_threshold: number
  frames_processed: number | null
  frames_total: number | null
  status: string
  status_display: string
  last_error: string
  exists: boolean
  output_filename: string
  urls: { stream: string; classic: string }
}

export type VlmPlayCtx = {
  pk: number
  name: string
  filename: string
  source_url: string
  status: string
  status_display: string
  last_error: string
  duration_seconds: number | null
  source_fps: number | null
  width: number | null
  height: number | null
  exists: boolean
  runs: { pk: number; model: string; fps: number; status: string; alerts: number; created_at: string; url: string }[]
  urls: { stream: string; classic: string }
}

export type Segment = { id?: number; label: string; start: number; end: number; note: string }

export type SegmentsCtx = {
  pk: number
  name: string
  negative: boolean
  exists: boolean
  incidents_marked: boolean
  can_change: boolean
  segments: Segment[]
  classes: string[]
  urls: { stream: string; classic: string; change: string }
}

export type CameraLiveCtx = {
  pk: number
  name: string
  status: string
  status_display: string
  last_error: string
  last_checked_at: string | null
  annotated: boolean
  inference: null | {
    enabled: boolean
    model_label: string
    pipeline: string
    status: string
    status_display: string
    last_error: string
    last_latency_ms: number | null
    last_inference_at: string | null
    last_box_count: number | null
    target_fps: number
  }
  boxes: { class_name: string | null; confidence: number | null }[]
  urls: { mjpeg: string; classic: string; change: string }
}

export type RunCard = {
  pk: number
  title: string
  model_label: string
  pipeline: string
  frame_stride: number
  score_threshold: number
  prediction_floor: number
  status: string
  status_display: string
  test_set: string
  analytics: string
}

export type CompareCtx = {
  a: RunCard
  b: RunCard
  problems: string[]
  warnings: string[]
  gt_choices: { value: string; label: string }[]
  common_clips: number
  clips?: { video_id: number; name: string; negative: boolean; fps: number | null }[]
  default_variants: string
  urls: { data: string; rules: string; best: string; classic: string }
}

/** One k-of-n at one confidence, from the server's search (``compare/best/``). */
export type SearchHit = {
  conf: number; k: number; n: number; gap: number; window_s: number | null
  false_alarms: number; per_hour: number | null; caught: number; event_recall: number | null; median_latency: number | null
}
export type RuleSearch = {
  clips: number; has_truth: boolean; max_n: number; rules_tried: number; confidences: number
  quiet_hours: number; incidents: number; best: SearchHit[]; fewest: SearchHit[]
}

/** Both runs' k-of-n rule sweeps (``compare/rules/``); variants[0] on each side is the rule on screen. */
export type CompareRules = {
  clips: number
  has_truth: boolean
  floor: { a: number; b: number }
  conf: { a: number; b: number }
  a: Compare["variants"]
  b: Compare["variants"]
}

type SweepPoint = { conf: number; false_alarms: number; per_hour: number | null }
type OperatingPoint = { conf: number; event_recall: number | null; false_alarms: number; per_hour: number | null; median_latency: number | null }
type Side<T> = { a: T; b: T }

export type IncidentRow = {
  video_id: number; clip: string; start: number; end: number; classes: string[]
  caught_a: boolean; caught_b: boolean; latency_a: number | null; latency_b: number | null
  outcome: "both" | "only_a" | "only_b" | "neither"
}
export type TrackRow = {
  video_id: number; clip: string; number: number; label: string; first_seen: number; visible_s: number
  recall_a: number; recall_b: number; delta: number; ttd_a: number | null; ttd_b: number | null
  dropouts_a: number; dropouts_b: number
}
export type ClipRow = {
  video_id: number; name: string; negative: boolean; labelled: boolean; duration_s: number
  incidents: number | null; alerts_a: number; alerts_b: number
  false_a: number | null; false_b: number | null; caught_a: number | null; caught_b: number | null
}

export type CompareData = {
  clips: number
  rules: Side<{ conf: number; k: number; n: number; gap: number; min_area: number; classes: string[] | null; window_s: number | null }>
  classes: string[]
  floor: Side<number>
  overview: {
    rows: { key: string; label: string; a: number | null; b: number | null; delta: number | null; a_text: string; b_text: string; delta_text: string; better: "a" | "b" | null }[]
    verdict: string
  }
  sweep: Side<SweepPoint[]>
  negative_hours: number
  operating: Side<OperatingPoint[]> | null
  labelled_kind: "segments" | "tracks" | null
  incidents: null | { both: number; only_a: number; only_b: number; neither: number; total: number; p_value: number | null; chance_note: string; rows: IncidentRow[] }
  tracks: TrackRow[] | null
  clip_rows: ClipRow[]
}

/** The console route of a resource list or detail, through whichever area holds it. */
export function resourceRoute(areas: NavArea[] | undefined, key: string, fallbackArea: string, pk?: string | number): string {
  const area = areaFor(areas, key) ?? fallbackArea
  return pk == null ? routes.list(area, key) : routes.detail(area, key, pk)
}

export const PANEL = "rounded-md border border-graphite-800 bg-graphite-900"
