import { api, classicUrl } from "@/lib/api"

/** The classic Tag analytics JSON endpoints, same origin, scoped to the current section. */
export const taUrl = (path: string, query: string, extra = "") =>
  classicUrl(`/admin/eval_pipelines/combinedeval/tag-analytics/${path}?${query}${extra ? `&${extra}` : ""}`)

export const taData = <T,>(query: string, params: Record<string, string | number | undefined>) => {
  const p = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") p.set(k, String(v))
  return api.get<T>(taUrl("data/", query, p.toString()))
}

export type Metric = { value: number | null; low: number | null; high: number | null }

export type ScopeOption = {
  name: string; label: string; kind: "frame" | "box"; source: string; group: string
  values: string[]; numeric: boolean; min: number | null; max: number | null
  x_format: string; unit: string; cuts: { value: string; min: number; max: number; count: number }[]
}
export type ScopeState = {
  options: ScopeOption[]
  error: string
  applied: null | {
    conditions: { tag: string; label: string; kind: string; op: string; value: unknown }[]
    frames_with_match: boolean
    before: { images: number; gt: number; predictions: number }
    after: { images: number; gt: number; predictions: number }
    ignored_predictions: number
  }
}

export type TaContext = {
  title: string
  dataset: string
  kind: string
  fatal: string | null
  query: string
  source: string
  source_choices: { name: string; frames: number }[]
  hidden_tags: string[]
  scope?: ScopeState | null
  is_video: boolean
  classic: string
  sources?: { key: string; label: string; state: "ok" | "partial" | "missing"; detail: string; can_measure?: boolean; cause?: string }[]
  report?: {
    overall: Record<string, number | null> & { images: number; gt: number; predictions: number }
    overall_boxes?: Record<string, number | null>
    tags: { name: string; label: string; kind: string; source: string; usable: boolean; values: string[]; counts: Record<string, number>; answered: number; total: number }[]
    score_threshold: number
    score_floor: number
    score_cut?: number
    at_eval_cut?: boolean
    iou_thresholds: number[]
    match_iou?: number
    default_iou?: number
    iou_what_if?: boolean
    ap_label?: string
    frame_metrics: [string, string][]
    box_metrics: [string, string][]
    person_metrics: [string, string][]
    check: { agrees: boolean; checks: { label: string; stored: number; computed: number; difference: number }[] } | null
  }
  curve_tags?: { name: string; label: string; kind: string; unit: string; scale: "log" | "linear"; x_format: string; metrics: [string, string][] }[]
  bars?: {
    name: string; label: string; kind: string; population: string; metrics: [string, string][]; headline: string
    overall: Record<string, number | null>
    rows: { value: string; empty: boolean; no_gt: boolean; population: number; small: boolean; gt: number; metrics: Record<string, number | null> }[]
  }[]
  tag_glossary?: Record<string, string>
}

export type Scorecard = {
  score_cut: number; score_threshold: number; score_floor: number; at_eval_threshold: boolean
  columns: { key: string; label: string; swept: boolean }[]
  groups: {
    name: string; label: string; kind: string; source: string; unit: string; headline_metric: string; population_label: string
    worst: number | null; best: number | null; overall: number | null
    rows: { value: string; population: number; gt: number; empty: boolean; no_ground_truth: boolean; headline: number | null; delta: number | null; metrics: Record<string, number | null>; intensity: Record<string, number | null> }[]
  }[]
}

export type Curve = {
  name: string; label: string; kind: string; unit: string; scale: "log" | "linear"; mode: "bins" | "discrete" | "empty"; x_format: string
  caution: string; measured: number; total: number
  points: ({ x: number | string; lo?: number; hi?: number; n: number } & Record<string, Metric | number | string | undefined>)[]
  overall: Record<string, Metric>
  distribution: { edges?: number[]; values?: (string | number)[]; counts: number[]; excluded?: number }
  metrics: [string, string][]
}

export type Confidence = {
  thresholds: number[]; score_threshold: number; score_floor: number; iou: number; gt: number
  overall: { precision: number[]; recall: number[]; f1: number[]; predictions: number[] }
  best: { threshold: number; f1: number; precision: number; recall: number } | null
  per_class: { class_id: number; class_name: string; gt: number; ap50: number | null; pr: { recall: number[]; precision: number[] }; operating: { recall: number; precision: number } | null }[]
}

export type Cross = {
  tag_a: string; tag_b: string; metric: string; metric_label: string; kind: string; population_label: string
  columns: string[]; metrics: [string, string][]
  rows: { label: string; cells: { value: number | null; population: number; row: string; column: string; intensity: number | null }[] }[]
}

export type MemberItem = {
  image: string; ref: number; errors: number; value?: number | string
  gt?: number; missed?: number | boolean; false_positives?: number
  gt_row?: number; class?: string; found?: boolean
  box?: number[] | null; false_alarms?: number; score?: number
}
export type Members = { kind: "frame" | "box" | "person" | "prediction"; score_cut: number; total: number; errors: number; matching: number; offset: number; items: MemberItem[] }

/** The gallery's crop or full-frame URL for one member, as tag_members.js builds it. */
export function memberImage(query: string, kind: Members["kind"], it: MemberItem, full = false) {
  const p = new URLSearchParams({ image: it.image })
  if (kind === "box" && it.gt_row != null) {
    p.set("gt_row", String(it.gt_row))
    p.set("state", it.found ? "found" : "missed")
  } else if ((kind === "person" || kind === "prediction") && it.box) {
    p.set("box", it.box.join(","))
    p.set("state", it.errors ? "error" : "ok")
  }
  if (full) p.set("full", "1")
  return taUrl("image/", query, p.toString())
}

export function fmtX(v: number | string | undefined, x_format: string) {
  if (v === undefined || v === null) return "—"
  if (typeof v === "string") return v
  if (x_format === "px") return v >= 1000 ? `${(v / 1000).toFixed(1)}k px` : `${Math.round(v)} px`
  if (x_format === "fraction") return `${Math.round(v * 100)}%`
  return Math.abs(v) >= 100 ? String(Math.round(v)) : v.toFixed(Math.abs(v) < 1 ? 2 : 1)
}

// ── What drives errors (tag-analytics/drivers/data/) ──
type Shape = { start: number; end: number; min: number; max: number; swing: number; shape: string; from_x: number; to_x: number; verdict: "clear" | "weak" | "none"; p_value: number }
export type Trend = {
  key: string; label: string; n: number; coverage: number; log: boolean; x_format: string; unit: string; scope: string; mode: string
  bins: { x: number | string; lo?: number; hi?: number; n: number; events: number; rate: number; low: number; high: number }[]
  histogram: { edges?: number[]; counts: number[] } | null
  rho: number | null; baseline: number
  smooth: (Shape & { x: number[]; rate: number[]; low: number[]; high: number[] }) | null
  test: Shape | null
}
export type Effect = {
  feature: string; label: string; level: string | null; missing: boolean; missing_label: string | null
  from: string; to: string; odds_ratio: number; low: number; high: number; p_value: number; rate_from: number; rate_to: number
  alone: { odds_ratio: number; low: number; high: number; p_value: number; rate_from: number; rate_to: number } | null
  confounded: boolean
}
export type ModelCurve =
  | { feature: string; label: string; kind: "numeric"; x: number[]; rate: number[]; observed: { x: number; rate: number; low?: number; high?: number; n?: number }[]; log: boolean; x_format: string; unit: string }
  | { feature: string; label: string; kind: "categorical"; bars: { level: string; rate: number; observed: number; n: number }[] }
export type Pair = {
  x: { key: string; label: string; log: boolean; x_format: string; unit: string; values: number[] }
  y: { key: string; label: string; log: boolean; x_format: string; unit: string; values: number[] }
  model: number[][]
  observed: { x_labels: string[]; y_labels: string[]; cells: { rate: number | null; n: number; low: number | null; high: number | null }[][] }
  baseline: number
}
export type Drivers = {
  population: "miss" | "false_alarm"; population_label: string; outcome: string
  rows: number; rows_total: number; events: number; baseline: number; class_name: string; score_cut: number; iou: number
  notes: string[]; skipped: { label: string; why: string }[]
  classes: { id: number; name: string }[]
  trends: Trend[]
  regression: { available: boolean; why?: string; effects?: Effect[]; rows?: number; pseudo_r2?: number; auc_in_sample?: number; left_out?: { label: string; why: string }[] }
  model: { available: boolean; why?: string; auc?: number; rows?: number; holdout?: number; importance?: { feature: string; label: string; drop: number; spread: number }[]; curves?: ModelCurve[]; numeric?: { key: string; label: string }[]; default_pair?: [string, string] | null; left_out?: { label: string; why: string }[] }
  curves: { available: boolean; why?: string; baseline?: number; curves?: unknown[] }
  rules: { available: boolean; why?: string; leaves?: { conditions: string[]; n: number; events: number; rate: number; low: number; high: number; share_rows: number; share_events: number; lift: number }[]; baseline?: number; events?: number }
  correlation: { labels: string[]; rho: (number | null)[][]; n: number[][]; tangled: { a: string; b: string; rho: number }[]; keys: string[] }
  summary: { kind: string; html: string; direction?: "up" | "down" }[]
  pair?: Pair
  glossary: Record<string, string>
}

export const driversData = <T,>(query: string, params: Record<string, string | number | undefined>) => {
  const p = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") p.set(k, String(v))
  return api.get<T>(taUrl("drivers/data/", query, p.toString()))
}

/** The summary lines are server-written HTML; keep only emphasis, drop everything else. */
export function safeSummary(html: string) {
  // Keep <b>/<i> (and the muted "q" span as <i>), escape everything else, so
  // text like "long side < 94 px" survives as text instead of reading as a tag.
  const keep: string[] = []
  const marked = html
    .replace(/<span class=['"]q['"]>/g, "<i>").replace(/<\/span>/g, "</i>")
    .replace(/<\/?(b|strong|i|em)>/g, (m) => { keep.push(m); return `\u0000${keep.length - 1}\u0000` })
    .replace(/<\/?[a-zA-Z][^>]*>/g, "")
  const esc = marked.replace(/&(?![a-z]+;|#\d+;)/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  return esc.replace(/\u0000(\d+)\u0000/g, (_, i) => keep[Number(i)])
}
