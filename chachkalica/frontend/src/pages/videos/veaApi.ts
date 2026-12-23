// Types and URL helpers for the video eval "Alerts & false alarms" page.
// Every number comes from the classic admin's JSON endpoints
// (videos.services.video_analytics), so the alert rule has one implementation.

import { api, classicUrl } from "@/lib/api"

export type VeaContext = {
  pk: number
  title: string
  model_label: string
  pipeline: string
  test_set: string
  test_set_pk: number | null
  frame_stride: number
  standard_stride: number
  standard_dets_per_second: number
  /** What scored the clips: "deepstream" runs carry NvSORT track ids. */
  backend: "deepstream" | "trainer"
  score_threshold: number
  prediction_floor: number
  status: string
  status_display: string
  has_results: boolean
  gt_choices: { value: string; label: string }[]
  scoring_links: { label: string; url: string }[]
  default_variants: string
  /** A VLM run: every alert is one frame (1 of 1); only the confidence is tuned. */
  single_frame?: boolean
  clips?: ClipRef[]
  urls: { data: string; rules: string; best: string; frames: string; timeline: string; thumb: string; stream: string; segments: string; classic: string; tracker: string }
}

export type AlertEvent = { start: number; end: number; peak: number; peak_f: number; classes: string[] }
export type Incident = { start: number; end: number; classes: string[]; caught: boolean; latency: number | null }

export type Clip = {
  video_id: number
  name: string
  negative: boolean
  fps: number | null
  duration_s: number
  frames_scored: number
  errors: number
  alerts: number
  alerts_per_hour: number | null
  alert_share: number | null
  false_alarms: number | null
  false_alarms_per_hour: number | null
  events: AlertEvent[]
  incidents: Incident[] | null
  /** [t, peak confidence] per scored frame, thinned. Null in the page's own
   * report (``timeline=0``); ClipDetail fetches it as a ClipTimeline. */
  timeline: [number, number][] | null
  error_times: number[] | null
}

export type ClipTimeline = { video_id: number; timeline: [number, number][]; error_times: number[] }

export type Track = {
  video_id: number
  clip: string
  number: number
  label: string
  visible_s: number
  recall: number
  time_to_detect: number | null
  first_seen: number
  dropouts: number
  longest_miss_s: number | null
}

export type Report = {
  rule: { conf: number; k: number; n: number; gap: number; min_area: number; classes: string[] | null; window_s: number | null; per_track?: boolean }
  /** Per-track rules only: tracked objects at the rule's confidence, and how many reach k of n alone. */
  tracking?: { targets: number; alerting: number; tracker: { name: string; sha1: string } | null } | null
  classes: string[]
  floor: number
  negative: {
    clips: number
    hours: number
    false_alarms: number
    per_hour: number | null
    alert_share: number | null
    by_class: Record<string, number>
    sweep: { conf: number; false_alarms: number; per_hour: number | null }[]
  }
  labelled: null | {
    annotator: string
    kind: "segments" | "tracks"
    clips: number
    incidents: number
    caught: number
    event_recall: number | null
    latency: { median: number | null; max: number | null; mean: number | null }
    false_alarms: number
    quiet_hours: number
    all_quiet_hours: number
    all_false_alarms: number
    all_per_hour: number | null
    tracks: Track[]
    track_summary: { tracks: number; found: number; mean_recall: number | null; median_time_to_detect: number | null; dropouts: number }
    operating: { conf: number; event_recall: number | null; false_alarms: number; per_hour: number | null; median_latency: number | null }[]
  }
  footage?: {
    total_hours: number
    negative_hours: number
    positive_hours: number | null
    labelled_quiet_hours: number | null
    unjudged_hours: number
  }
  clips: Clip[]
}

export type RulePoint = {
  conf: number
  false_alarms: number
  per_hour: number | null
  false_alert_s: number
  alert_share: number | null
  event_recall: number | null
  median_latency: number | null
}

export type Compare = {
  clips: number
  has_truth: boolean
  variants: { k: number; n: number; gap: number; current: boolean; window_s: number | null; incidents: number; quiet_hours: number; points: RulePoint[] }[]
}

/** One k-of-n at one confidence, from the server's search (``analytics/best/``). */
export type BestHit = {
  conf: number; k: number; n: number; gap: number; window_s: number | null
  false_alarms: number; per_hour: number | null; false_alert_s: number; alert_share: number | null
  caught: number; event_recall: number | null; median_latency: number | null
}

export type BestGoal = "silent" | "under_rate" | "least_noise" | "fastest"

export type BestRules = {
  clips: number; has_truth: boolean; max_n: number; rules_tried: number; confidences: number
  quiet_hours: number; incidents: number; max_per_hour: number; min_recall: number
  best_recall: number | null; silent_found: boolean
  goals: Record<BestGoal, BestHit[]>
  /** The best k of n at each sweep confidence on its own. */
  by_conf?: { conf: number; silent: BestHit | null; fewest: BestHit | null; under_rate: BestHit | null }[]
}

export type FrameBoxes = { interval: number; frames: [number, [string, number, number, number, number, number][]][] }

export type Rule = { conf: number; k: number; n: number; gap: number; min_area: number; classes: string[] | null; gt: string; per_track: boolean }

export function ruleQuery(r: Rule): URLSearchParams {
  const p = new URLSearchParams({ conf: r.conf.toFixed(3), k: String(r.k), n: String(r.n), gap: String(r.gap), min_area: String(r.min_area) })
  if (r.classes !== null) p.set("classes", r.classes.join(","))
  if (r.per_track) p.set("count", "tracks")
  if (r.gt) p.set("gt", r.gt)
  return p
}

export const veaGet = <T,>(url: string, q?: URLSearchParams) => api.get<T>(classicUrl(url) + (q ? `?${q}` : ""))

/** The section bar's keys (``videos.admin._section``): which clips, at what stride. */
export const SECTION_KEYS = ["clips", "clip_q", "clip_kind", "stride"] as const
export type ClipRef = { video_id: number; name: string; negative: boolean; fps: number | null }

/** ``q`` with the page's section (from the URL) added -- every data, sweep and
 * search request carries it, so the react-query key changes with it too. */
export function withSection(q: URLSearchParams, page: URLSearchParams): URLSearchParams {
  for (const k of SECTION_KEYS) { const v = page.get(k); if (v) q.set(k, v) }
  return q
}

/** Category colours by slot, the console's chart set first. */
export const SERIES = [
  "var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)",
  "var(--chart-5)", "var(--state-warn)", "var(--state-err)", "var(--tape)",
]
export const seriesColor = (slot: number) => (slot >= 0 ? SERIES[slot % SERIES.length] : "var(--graphite-400)")

/** A CSS colour (custom properties included) resolved for canvas drawing. */
export function resolveColor(css: string): string {
  const m = css.match(/^var\((--[^)]+)\)$/)
  if (!m) return css
  const v = getComputedStyle(document.documentElement).getPropertyValue(m[1]).trim()
  return v ? resolveColor(v) : "#9ca3af"
}

export function clock(s: number | null | undefined): string {
  if (s == null) return "—"
  const m = Math.floor(s / 60)
  const r = s - m * 60
  return `${m}:${r < 10 ? "0" : ""}${r.toFixed(1)}`
}
export const hours = (h: number | null | undefined) => (h == null ? "—" : h >= 1 ? `${h.toFixed(2)} h` : `${(h * 60).toFixed(1)} min`)
export const secs = (x: number | null | undefined) => (x == null ? "—" : `${x.toFixed(x < 10 ? 2 : 1)} s`)
export const pctf = (x: number | null | undefined) => (x == null ? "—" : `${(100 * x).toFixed(1)}%`)
export const rate = (x: number | null | undefined) => (x == null ? "—" : x.toFixed(2))
