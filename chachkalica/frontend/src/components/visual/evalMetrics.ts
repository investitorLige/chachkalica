/**
 * The metric vocabulary the eval matrices and tables pick from — one list for
 * dataset and video evals (backend: console/eval_metrics.py).
 */
export type MetricValues = Record<string, unknown>

export type MetricDef = {
  key: string
  label: string
  /** Short header / button text. */
  short?: string
  group: string
  hint: string
  better: "high" | "low"
  kind: "ratio" | "pct" | "count" | "seconds"
  /** Field holding the confidence the value needs, shown as "@0.42". */
  confKey?: string
  /** What a null means for this metric (default "—"). */
  missing?: string
  /** A short extra beside the value in a cell (e.g. the k-of-n rule). */
  sub?: (v: MetricValues) => string | null
}

const rule = (r: unknown) => {
  const x = r as { k?: number; n?: number; conf?: number } | null | undefined
  if (x?.k == null || x?.n == null) return null
  return `${x.k}/${x.n}${x.conf != null ? ` @${x.conf.toFixed(2)}` : ""}`
}

const SHARED: MetricDef[] = [
  { key: "map50", label: "mAP50", group: "Accuracy", better: "high", kind: "ratio", hint: "Mean average precision at IoU 0.5" },
  { key: "map50_95", label: "mAP50–95", group: "Accuracy", better: "high", kind: "ratio", hint: "Mean AP averaged over IoU 0.5–0.95" },
  { key: "worst_ap50", label: "Worst-class AP50", short: "Worst AP50", group: "Accuracy", better: "high", kind: "ratio", hint: "AP50 of the weakest class with ground truth" },
  { key: "precision", label: "Precision", group: "At best F1", better: "high", kind: "ratio", confKey: "f1_conf", hint: "Precision at the confidence that maximises F1 (a merged dataset's parts: at the merged eval's own)" },
  { key: "recall", label: "Recall", group: "At best F1", better: "high", kind: "ratio", confKey: "f1_conf", hint: "Recall at the confidence that maximises F1" },
  { key: "f1", label: "F1", group: "At best F1", better: "high", kind: "ratio", confKey: "f1_conf", hint: "Best F1 over the confidence sweep" },
  { key: "p_at_r95", label: "Precision @ recall ≥ 95%", short: "P@R95", group: "Curve points", better: "high", kind: "ratio", confKey: "p_at_r95_conf", missing: "n/r", hint: "Best precision at any confidence that keeps recall ≥ 95%. n/r = recall never reaches 95%" },
  { key: "p_at_r90", label: "Precision @ recall ≥ 90%", short: "P@R90", group: "Curve points", better: "high", kind: "ratio", confKey: "p_at_r90_conf", missing: "n/r", hint: "Best precision at any confidence that keeps recall ≥ 90%. n/r = recall never reaches 90%" },
  { key: "r_at_p95", label: "Recall @ precision ≥ 95%", short: "R@P95", group: "Curve points", better: "high", kind: "ratio", confKey: "r_at_p95_conf", missing: "n/r", hint: "Best recall at any confidence that keeps precision ≥ 95%" },
  { key: "r_at_p90", label: "Recall @ precision ≥ 90%", short: "R@P90", group: "Curve points", better: "high", kind: "ratio", confKey: "r_at_p90_conf", missing: "n/r", hint: "Best recall at any confidence that keeps precision ≥ 90%" },
  { key: "r_at_p100", label: "Recall @ 0 false positives", short: "R@0FP", group: "Curve points", better: "high", kind: "ratio", confKey: "r_at_p100_conf", missing: "n/r", hint: "Best recall at any confidence with no false positives (precision 100%). n/r = even the top detection is wrong" },
  { key: "max_recall", label: "Max recall", group: "Curve points", better: "high", kind: "ratio", confKey: "max_recall_conf", hint: "The most the model finds over the stored confidences, at the highest confidence that still reaches it" },
  { key: "fppi", label: "False positives / image", short: "FP/img", group: "Errors", better: "low", kind: "count", hint: "False positives per image (per frame on video) at the operating confidence" },
]

export const DATASET_METRICS: MetricDef[] = [
  ...SHARED,
  { key: "false_alarm_images", label: "Images with a false alarm", short: "FA imgs", group: "Errors", better: "low", kind: "pct", hint: "Share of images with any detection at the operating confidence. Only for negatives-only parts of a merged dataset (no boxes to find)" },
]

export const VIDEO_METRICS: MetricDef[] = [
  { key: "silent_recall", label: "Catch @ 0 false alarms (best k of n)", short: "Catch @0 FA", group: "Alerts", better: "high", kind: "pct",
    hint: "Share of incidents caught by the best k-of-n rule (n ≤ 20, any confidence) that raises no false alarm",
    sub: (v) => rule(v.silent_rule), missing: "none silent" },
  { key: "silent_latency", label: "Detect time @ 0 FA", short: "Detect s", group: "Alerts", better: "low", kind: "seconds",
    hint: "Median time from an incident starting to its first alert, under the best silent rule", sub: (v) => rule(v.silent_rule) },
  { key: "catch_1fah", label: "Catch @ ≤ 1 false alarm/h", short: "Catch @1/h", group: "Alerts", better: "high", kind: "pct",
    hint: "Share of incidents caught by the best rule raising at most one false alarm per hour of quiet footage", sub: (v) => rule(v.catch_1fah_rule) },
  { key: "catch_fa5", label: "Catch @ ≤ 5% false alarms (best k of n)", short: "Catch @5% FA", group: "Alerts", better: "high", kind: "pct",
    hint: "Share of incidents caught by the best k-of-n rule (n ≤ 20, any confidence) whose alerts are at most 5% false (alert precision ≥ 95%). The alert-level twin of recall @ precision ≥ 95%",
    sub: (v) => rule(v.catch_fa5_rule), missing: "none" },
  { key: "catch_fa10", label: "Catch @ ≤ 10% false alarms (best k of n)", short: "Catch @10% FA", group: "Alerts", better: "high", kind: "pct",
    hint: "Share of incidents caught by the best k-of-n rule (n ≤ 20, any confidence) whose alerts are at most 10% false (alert precision ≥ 90%). The alert-level twin of recall @ precision ≥ 90%",
    sub: (v) => rule(v.catch_fa10_rule), missing: "none" },
  { key: "best_catch", label: "Best catch (any false alarms)", short: "Best catch", group: "Alerts", better: "high", kind: "pct",
    hint: "The most incidents any k-of-n rule catches, false alarms allowed" },
  ...SHARED.map((m) => ({ ...m, group: `Frames · ${m.group}` })),
  { key: "pos_frame_hit", label: "Frame hit rate (positive clips)", short: "Hit frames", group: "Frames · Errors", better: "high", kind: "pct",
    hint: "Share of scored frames on positive clips with a detection at the operating confidence" },
  { key: "neg_frame_alarm", label: "Frame alarm rate (negative clips)", short: "Alarm frames", group: "Frames · Errors", better: "low", kind: "pct",
    hint: "Share of scored frames on negative clips with any detection at the operating confidence" },
]

/** A text VLM run's curve point is its one answer, not a swept confidence. */
const answerPoint = (v: MetricValues) => (v.answer_point ? "answer" : null)

/** VLM dataset runs (backend: console/summary.py vlm_metrics). Image-level. */
export const VLM_METRICS: MetricDef[] = [
  { key: "map", label: "mAP", group: "Confidence sweep", better: "high", kind: "ratio", missing: "text run", hint: "Mean per-class AP over the confidence sweep, image level. Only confidence-scored (yes/no) runs have one" },
  { key: "best_f1", label: "Best F1", group: "Confidence sweep", better: "high", kind: "ratio", confKey: "best_conf", missing: "text run", hint: "F1 at the P(yes) threshold that maximises it, any class counting as an alert" },
  { key: "best_precision", label: "Precision @ best F1", short: "P @best", group: "Confidence sweep", better: "high", kind: "ratio", confKey: "best_conf", missing: "text run", hint: "Precision at the best-F1 threshold" },
  { key: "best_recall", label: "Recall @ best F1", short: "R @best", group: "Confidence sweep", better: "high", kind: "ratio", confKey: "best_conf", missing: "text run", hint: "Recall at the best-F1 threshold" },
  { key: "auc", label: "ROC AUC", group: "Confidence sweep", better: "high", kind: "ratio", missing: "text run", hint: "Chance a random positive image outscores a random negative one" },
  { key: "p_at_r95", label: "Precision @ recall ≥ 95%", short: "P@R95", group: "Curve points", better: "high", kind: "ratio", confKey: "p_at_r95_conf", sub: answerPoint, missing: "n/r", hint: "Best precision at any P(yes) threshold that keeps recall ≥ 95%. n/r = recall never reaches 95%. \"answer\" = a text run's single yes/no point" },
  { key: "p_at_r90", label: "Precision @ recall ≥ 90%", short: "P@R90", group: "Curve points", better: "high", kind: "ratio", confKey: "p_at_r90_conf", sub: answerPoint, missing: "n/r", hint: "Best precision at any P(yes) threshold that keeps recall ≥ 90%. n/r = recall never reaches 90%. \"answer\" = a text run's single yes/no point" },
  { key: "r_at_p95", label: "Recall @ precision ≥ 95%", short: "R@P95", group: "Curve points", better: "high", kind: "ratio", confKey: "r_at_p95_conf", sub: answerPoint, missing: "n/r", hint: "Best recall at any P(yes) threshold that keeps precision ≥ 95%. n/r = precision never reaches 95%. \"answer\" = a text run's single yes/no point, which has no threshold to move" },
  { key: "r_at_p90", label: "Recall @ precision ≥ 90%", short: "R@P90", group: "Curve points", better: "high", kind: "ratio", confKey: "r_at_p90_conf", sub: answerPoint, missing: "n/r", hint: "Best recall at any P(yes) threshold that keeps precision ≥ 90%. n/r = precision never reaches 90%. \"answer\" = a text run's single yes/no point, which has no threshold to move" },
  { key: "r_at_p100", label: "Recall @ 0 false positives", short: "R@0FP", group: "Curve points", better: "high", kind: "ratio", confKey: "r_at_p100_conf", sub: answerPoint, missing: "n/r", hint: "Best recall at any P(yes) threshold with no false alarms. n/r = even the top-scored image is wrong. \"answer\" = a text run's single yes/no point" },
  { key: "precision", label: "Precision", group: "Operating point", better: "high", kind: "ratio", hint: "Precision at the run's threshold (scored runs) or its text answers" },
  { key: "recall", label: "Recall", group: "Operating point", better: "high", kind: "ratio", hint: "Recall at the run's threshold (scored runs) or its text answers" },
  { key: "f1", label: "F1", group: "Operating point", better: "high", kind: "ratio", hint: "F1 at the run's threshold (scored runs) or its text answers" },
  { key: "accuracy", label: "Exact-match accuracy", short: "Accuracy", group: "Operating point", better: "high", kind: "pct", hint: "Share of graded images whose claimed classes are exactly the labeled ones" },
  { key: "false_alarm_rate", label: "False-alarm rate", short: "False alarms", group: "Operating point", better: "low", kind: "pct", hint: "Share of images with nothing labeled where something was claimed" },
]

/** A confidence as a cell suffix: 0.42, or 4e-6 for a VLM's peaked P(yes). */
export function fmtConf(c: number): string {
  return c > 0 && c < 0.01 ? c.toExponential(0) : c.toFixed(2)
}

export function metricValue(v: MetricValues | undefined, key: string): number | null {
  const x = v?.[key]
  return typeof x === "number" && Number.isFinite(x) ? x : null
}

export function fmtMetric(def: MetricDef, x: number | null): string {
  if (x == null) return def.missing ?? "—"
  switch (def.kind) {
    case "pct": return `${(x * 100).toFixed(1)}%`
    case "seconds": return `${x.toFixed(2)} s`
    case "count": return x < 10 ? x.toFixed(3) : x.toFixed(1)
    default: return x.toFixed(3)
  }
}

/** 0–1, higher = better, for the colour ramp. */
export function goodness(def: MetricDef, x: number): number {
  if (def.kind === "seconds") return 1 / (1 + x / 2)
  if (def.kind === "count") return 1 / (1 + x)
  const v = Math.min(1, Math.max(0, x))
  return def.better === "low" ? 1 - v : v
}

export function groups(defs: MetricDef[]): [string, MetricDef[]][] {
  const out = new Map<string, MetricDef[]>()
  for (const d of defs) out.set(d.group, [...(out.get(d.group) ?? []), d])
  return [...out]
}

/** Cumulative counts per 0.01 confidence bucket from ``floor`` up (backend: console/eval_metrics.py sweep_counts). */
export type Sweep = { floor: number; gt: number; images: number; tp: number[]; fp: number[]; fa?: number[] }

/** The frame / image metrics a confidence cut changes, read from a cell's ``sweep``. */
const SWEEP_AT_CONF_KEYS = new Set(["precision", "recall", "f1", "fppi", "false_alarm_images"])
/**
 * A video eval's alert metrics that have a best rule at each swept confidence
 * (``alert_by_conf``, 0.05 apart). The share-of-false-alerts goals and best
 * catch stay the best over every confidence.
 */
const ALERT_AT_CONF_KEYS = new Set(["silent_recall", "silent_latency", "catch_1fah"])
/** The metrics a confidence cut changes; everything else (mAP, curve points) is the whole curve. */
export const AT_CONF_KEYS = new Set([...SWEEP_AT_CONF_KEYS, ...ALERT_AT_CONF_KEYS])

type AlertRule = { k: number; n: number; conf: number; event_recall: number | null; median_latency: number | null; per_hour?: number | null }
type AlertAtConf = { conf: number; silent: AlertRule | null; under: AlertRule | null }

/** A video cell's alert metrics re-read at the swept confidence nearest ``conf``. */
function alertsAtConfidence(out: MetricValues, v: MetricValues, conf: number) {
  if (!("incidents" in v)) return
  const rows = v.alert_by_conf as AlertAtConf[] | undefined
  for (const k of ALERT_AT_CONF_KEYS) out[k] = null
  out.silent_rule = out.catch_1fah_rule = null
  if (!Array.isArray(rows) || !rows.length) {
    out.alert_conf_missing = true
    return
  }
  const e = rows.reduce((a, b) => (Math.abs(b.conf - conf) < Math.abs(a.conf - conf) - 1e-9 ? b : a))
  out.alert_conf = e.conf
  if (e.silent) {
    out.silent_recall = e.silent.event_recall
    out.silent_latency = e.silent.median_latency
    out.silent_rule = e.silent
  }
  if (e.under) {
    out.catch_1fah = e.under.event_recall
    out.catch_1fah_rule = e.under
  }
}

/**
 * One cell's values re-read at a fixed confidence from its ``sweep``: precision,
 * recall, F1, false positives per image (and, on a negatives-only part, images
 * with a false alarm), plus the raw counts. Below the lowest stored confidence
 * there is nothing to read, so those come back empty with ``below_floor`` set.
 */
export function atConfidence(v: MetricValues | undefined, conf: number): MetricValues | undefined {
  if (!v) return v
  const s = v.sweep as Sweep | undefined
  const out: MetricValues = { ...v, at_conf: conf }
  delete out.f1_conf
  alertsAtConfidence(out, v, conf)
  if (!s || !Array.isArray(s.tp)) {
    // Never mix a cell's own best-F1 numbers into a table read at one confidence.
    for (const k of SWEEP_AT_CONF_KEYS) out[k] = null
    out.no_sweep = true
    return out
  }
  const i = Math.round(conf * 100) - s.floor
  if (i < 0 || i >= s.tp.length) {
    for (const k of SWEEP_AT_CONF_KEYS) out[k] = null
    out.below_floor = s.floor / 100
    return out
  }
  const tp = s.tp[i], fp = s.fp[i]
  const p = tp + fp ? tp / (tp + fp) : null
  const r = s.gt ? tp / s.gt : null
  out.precision = p
  out.recall = r
  out.f1 = p != null && r != null ? (p + r ? (2 * p * r) / (p + r) : 0) : null
  out.fppi = s.images ? fp / s.images : null
  out.tp_count = tp
  out.fp_count = fp
  out.fn_count = s.gt - tp
  if (s.fa && s.images) out.false_alarm_images = s.fa[i] / s.images
  return out
}

/** The picker's defs with the at-a-confidence ones relabelled for a fixed cut. */
export function defsAtConfidence(defs: MetricDef[], conf: number): MetricDef[] {
  const at = `At confidence ${conf.toFixed(2)}`
  const hints: Record<string, string> = {
    precision: `Precision with every prediction at or above ${conf.toFixed(2)} kept`,
    recall: `Recall with every prediction at or above ${conf.toFixed(2)} kept`,
    f1: `F1 with every prediction at or above ${conf.toFixed(2)} kept`,
    fppi: `False positives per image at ${conf.toFixed(2)} (a wrong class counts as one)`,
    false_alarm_images: `Share of images with any detection at ${conf.toFixed(2)}. Only for negatives-only parts of a merged dataset`,
    silent_recall: `Share of incidents caught by the best k-of-n rule (n ≤ 20) with no false alarm, its confidence fixed at the swept step nearest ${conf.toFixed(2)} (steps are 0.05 apart; the cell shows the one used)`,
    silent_latency: `Median time to the first alert under that silent rule at the step nearest ${conf.toFixed(2)}`,
    catch_1fah: `Share of incidents caught by the best rule raising at most one false alarm per quiet hour, its confidence fixed at the swept step nearest ${conf.toFixed(2)}`,
  }
  const moved = defs.filter((d) => AT_CONF_KEYS.has(d.key)).map((d) => ({ ...d, group: at, confKey: undefined, hint: hints[d.key] ?? d.hint }))
  return [...moved, ...defs.filter((d) => !AT_CONF_KEYS.has(d.key))]
}

// ── one chosen k-of-n rule (video) ─────────────────────────────────────────

/**
 * A k-of-n alert rule picked on the video matrix. ``k`` null = only the
 * window is capped: each cell gets the best k of n with n ≤ ``n`` (at the
 * picked confidence, or at any).
 */
export type KofN = { k: number | null; n: number }

/** "3/5", or "≤8" for a max-n rule. */
export const ruleTag = (r: KofN) => (r.k == null ? `≤${r.n}` : `${r.k}/${r.n}`)
/** The query string one rule is read with (``at-rule`` / ``at-fa-rate``). */
export const ruleQuery = (r: KofN) => (r.k == null ? `max_n=${r.n}` : `k=${r.k}&n=${r.n}`)

/**
 * One rule at one swept confidence (backend: console/eval_metrics.py
 * rule_by_conf, or best_rule_by_conf for a max-n rule: then k / n are the
 * best found at that confidence).
 */
export type RuleAtConf = {
  k: number; n: number; conf: number; event_recall: number | null; median_latency: number | null; per_hour: number | null
  false_alarms: number; alerts: number; caught: number; alert_precision: number | null; false_alert_s: number
}
export type RuleResponse = { k: number | null; n: number; own_conf: number; max_n: number; by_conf: RuleAtConf[]
  /** Most caught with at most 5% / 10% of the alerts false, any confidence (backend: best_under_share). */
  at_share?: Record<"5" | "10", RuleAtConf | null>; error?: string
  /** ``?split=1``: each folder of the test set, read at the settings above. */
  parts?: Record<string, Pick<RuleResponse, "by_conf" | "at_share">> }

/** The best-rule alert metrics a picked rule replaces. */
const BEST_ALERT_KEYS = new Set(["silent_recall", "silent_latency", "catch_1fah", "catch_fa5", "catch_fa10", "best_catch"])
export const RULE_KEYS = new Set(["rule_recall", "rule_latency", "rule_per_hour", "rule_false_alarms", "rule_precision"])
/** The picked rule (or best k of n under a max-n) at the confidence catching the most with at most 5% / 10% of its alerts false: the confidence slider doesn't move these. */
export const RULE_SHARE_KEYS = new Set(["rule_fa5", "rule_fa10"])
/** The picked rule at its own best silent confidence: the confidence slider doesn't move these. */
export const RULE_SILENT_KEYS = new Set(["rule_silent_recall", "rule_silent_latency"])
/** The best rule under a chosen false-alarm rate (any k of n, any confidence): the confidence slider doesn't move these. */
export const FAH_KEYS = new Set(["fah_recall", "fah_latency", "fah_per_hour", "fah_precision"])
/** Video alert metrics (best rule or a picked one): matched in time, so the match IoU never moves them. */
export const ALERT_KEYS = new Set([...VIDEO_METRICS.filter((d) => d.group === "Alerts").map((d) => d.key), ...RULE_KEYS, ...RULE_SILENT_KEYS, ...RULE_SHARE_KEYS, ...FAH_KEYS])

/** "3/5" → that rule; "≤8", "<=8", "?/8" or "k/8" → the best k of n with n ≤ 8. */
export function parseKofN(raw: string): KofN | null {
  const cap = /^\s*(?:≤|<=|<|[?*k]\s*\/)\s*(\d+)\s*$/i.exec(raw)
  if (cap) {
    const n = Number(cap[1])
    return n >= 1 && n <= 30 ? { k: null, n } : null
  }
  const m = /^\s*(\d+)\s*\/\s*(\d+)\s*$/.exec(raw)
  if (!m) return null
  const k = Number(m[1]), n = Number(m[2])
  return k >= 1 && n >= k && n <= 30 ? { k, n } : null
}

/** A max-n rule's pick at one confidence: "2/5 @0.65". */
const pickedRule = (key: string) => (v: MetricValues) => rule(v[key])

/** Catch with at most 5% / 10% of the alerts false, under a picked rule (``what``) at any confidence. */
function shareDefs(group: string, tag: string, what: string): MetricDef[] {
  return ([5, 10] as const).map((p) => ({
    key: `rule_fa${p}`, label: `Catch @ ≤ ${p}% false alarms (${tag})`, short: `Catch @${p}% FA`, group, better: "high" as const, kind: "pct" as const,
    missing: "none", sub: pickedRule(`rule_fa${p}_at`),
    hint: `Share of incidents caught by ${what} at the confidence (any swept step) whose alerts are at most ${p}% false (alert precision ≥ ${100 - p}%) and that catches the most; the cell shows the rule and confidence. "none" = no setting is that clean`,
  }))
}

/** The picker's defs with the best-rule alert metrics swapped for the picked rule's. */
export function defsAtRule(defs: MetricDef[], r: KofN, conf: number | null): MetricDef[] {
  if (r.k == null) return defsAtMaxN(defs, r.n, conf)
  const at = conf == null ? "at each run's own threshold" : `at the swept step nearest ${conf.toFixed(2)}`
  const group = `Rule ${r.k}/${r.n}`
  const mine: MetricDef[] = [
    { key: "rule_silent_recall", label: `Catch @ 0 false alarms (${r.k}/${r.n})`, short: "Catch @0 FA", group, better: "high", kind: "pct", confKey: "rule_silent_conf", missing: "none silent",
      hint: `Share of incidents the ${r.k}-of-${r.n} rule catches at the confidence (any swept step) where it raises no false alarm and catches the most; the cell shows that confidence. "none silent" = it raises a false alarm at every confidence` },
    { key: "rule_silent_latency", label: `Detect time @ 0 FA (${r.k}/${r.n})`, short: "Detect s @0 FA", group, better: "low", kind: "seconds", confKey: "rule_silent_conf",
      hint: `Median time from an incident starting to its first ${r.k}-of-${r.n} alert, at that silent confidence` },
    { key: "rule_recall", label: `Catch (${r.k}/${r.n})`, short: "Catch", group, better: "high", kind: "pct", confKey: "rule_conf",
      hint: `Share of incidents the ${r.k}-of-${r.n} rule catches, ${at} (confidence steps are 0.05 apart; the cell shows the one used)` },
    { key: "rule_latency", label: `Detect time (${r.k}/${r.n})`, short: "Detect s", group, better: "low", kind: "seconds", confKey: "rule_conf",
      hint: `Median time from an incident starting to its first ${r.k}-of-${r.n} alert, ${at}` },
    { key: "rule_per_hour", label: `False alarms / h (${r.k}/${r.n})`, short: "FA/h", group, better: "low", kind: "count", confKey: "rule_conf",
      hint: `False alarms the ${r.k}-of-${r.n} rule raises per hour of quiet footage, ${at}` },
    { key: "rule_false_alarms", label: `False alarms (${r.k}/${r.n})`, short: "FA", group, better: "low", kind: "count", confKey: "rule_conf",
      hint: `False alarm events the ${r.k}-of-${r.n} rule raises over the whole test set, ${at}` },
    { key: "rule_precision", label: `Alert precision (${r.k}/${r.n})`, short: "Alert P", group, better: "high", kind: "pct", confKey: "rule_conf",
      hint: `Share of the ${r.k}-of-${r.n} rule's alerts that are real incidents, ${at}` },
    ...shareDefs(group, `${r.k}/${r.n}`, `the ${r.k}-of-${r.n} rule`),
  ]
  return [...mine, ...defs.filter((d) => !BEST_ALERT_KEYS.has(d.key))]
}

/**
 * The same under a max-n rule: each cell's best k of n with n ≤ ``maxN``
 * (fewest false alarms, then most caught, then fastest), at the picked
 * confidence or at whichever swept confidence does best. The cell shows the
 * k/n and confidence it found.
 */
function defsAtMaxN(defs: MetricDef[], maxN: number, conf: number | null): MetricDef[] {
  const tag = `≤${maxN}`
  const group = `Best k of n, n ${tag}${conf != null ? ` · @${conf.toFixed(2)}` : ""}`
  const best = `the k-of-n rule (n ≤ ${maxN}) raising the fewest false alarms (none, where any can), then catching the most, then fastest`
  const at = conf == null ? `${best}, at whichever swept confidence does best` : `${best} at the swept step nearest ${conf.toFixed(2)}`
  const sub = pickedRule("rule_at")
  const mine: MetricDef[] = [
    { key: "rule_silent_recall", label: `Catch @ 0 false alarms (n ${tag})`, short: "Catch @0 FA", group, better: "high", kind: "pct", missing: "none silent", sub: pickedRule("rule_silent_at"),
      hint: `Share of incidents caught by the k-of-n rule (n ≤ ${maxN}) and confidence (any swept step) that raise no false alarm and catch the most; the cell shows them. "none silent" = every such rule raises a false alarm at every confidence` },
    { key: "rule_silent_latency", label: `Detect time @ 0 FA (n ${tag})`, short: "Detect s @0 FA", group, better: "low", kind: "seconds", sub: pickedRule("rule_silent_at"),
      hint: `Median time from an incident starting to its first alert, under that silent rule and confidence` },
    { key: "rule_recall", label: `Catch (best k, n ${tag})`, short: "Catch", group, better: "high", kind: "pct", sub,
      hint: `Share of incidents caught by ${at}; the cell shows the rule and confidence used` },
    { key: "rule_latency", label: `Detect time (best k, n ${tag})`, short: "Detect s", group, better: "low", kind: "seconds", sub,
      hint: `Median time from an incident starting to its first alert, under ${at}` },
    { key: "rule_per_hour", label: `False alarms / h (best k, n ${tag})`, short: "FA/h", group, better: "low", kind: "count", sub,
      hint: `False alarms per hour of quiet footage raised by ${at}` },
    { key: "rule_false_alarms", label: `False alarms (best k, n ${tag})`, short: "FA", group, better: "low", kind: "count", sub,
      hint: `False alarm events over the whole test set raised by ${at}` },
    { key: "rule_precision", label: `Alert precision (best k, n ${tag})`, short: "Alert P", group, better: "high", kind: "pct", sub,
      hint: `Share of the alerts raised by ${at} that are real incidents` },
    ...shareDefs(group, `best k of n, n ${tag}`, `the k-of-n rule (n ≤ ${maxN})`),
  ]
  return [...mine, ...defs.filter((d) => !BEST_ALERT_KEYS.has(d.key))]
}

/**
 * A video cell's values under one rule, read at the swept confidence nearest
 * ``conf`` (null = the run's own threshold). ``res`` undefined = no answer for
 * this run (an error is in ``error``). ``whole``: ``res`` is one folder of that
 * answer, so the confidence is chosen on the whole set and read on the folder.
 */
export function atRule(v: MetricValues, res: RuleResponse | undefined, conf: number | null, error?: string, whole?: RuleResponse): MetricValues {
  const out: MetricValues = { ...v }
  const from = whole?.by_conf ?? res?.by_conf ?? []
  const mine = (e: RuleAtConf | undefined) => e && res?.by_conf.find((x) => x.conf === e.conf)
  for (const k of [...RULE_KEYS, ...RULE_SILENT_KEYS, ...RULE_SHARE_KEYS]) out[k] = null
  if (error || !res) { out.rule_error = error ?? "no answer"; return out }
  for (const p of ["5", "10"] as const) {
    const e = res.at_share?.[p]
    out[`rule_fa${p}_at`] = e ?? null
    out[`rule_fa${p}`] = e ? e.event_recall : null
  }
  // Silent: no false alarm, most caught, then fastest, then the lower confidence.
  const silent = mine(from.filter((e) => e.false_alarms === 0).sort((a, b) =>
    (b.caught - a.caught) || ((a.median_latency ?? Infinity) - (b.median_latency ?? Infinity)) || (a.conf - b.conf))[0])
  if (silent) {
    out.rule_silent_conf = silent.conf
    out.rule_silent_at = silent
    out.rule_silent_recall = silent.event_recall
    out.rule_silent_latency = silent.median_latency
  }
  out.rule_max_n = res.k == null ? res.n : null
  if (!res.by_conf.length || !from.length) return out
  let e: RuleAtConf | undefined
  if (res.k == null && conf == null) {
    // Max-n rule, no confidence picked: the best swept step, ranked like each step's own pick.
    out.rule_any = true
    e = [...from].sort((a, b) => (a.false_alarms - b.false_alarms) || (b.caught - a.caught)
      || ((a.median_latency ?? Infinity) - (b.median_latency ?? Infinity)) || (a.conf - b.conf))[0]
  } else {
    const want = conf ?? res.own_conf
    out.rule_want = want
    out.rule_own = conf == null
    e = from.reduce((a, b) => (Math.abs(b.conf - want) < Math.abs(a.conf - want) - 1e-9 ? b : a))
  }
  e = mine(e)
  if (!e) return out
  out.rule_conf = e.conf
  out.rule_at = e
  out.rule_recall = e.event_recall
  out.rule_latency = e.median_latency
  out.rule_per_hour = e.per_hour
  out.rule_false_alarms = e.false_alarms
  out.rule_precision = e.alert_precision
  return out
}

// ── a chosen false-alarm rate (video) ──────────────────────────────────────

/** The best rule under a rate (backend: console/eval_metrics.py best_under_rate). */
export type FaRateBest = RuleAtConf & { k: number; n: number; over: boolean }
export type FaRateResponse = {
  per_hour: number; quiet_hours: number; incidents: number; max_n: number
  /** What was pinned: the picked k/n and confidence; the rest was searched. */
  rule: KofN | null; conf: number | null
  best: FaRateBest | null; error?: string
  /** ``?split=1``: each folder of the test set under that same ``best`` setting. */
  parts?: Record<string, Pick<FaRateResponse, "quiet_hours" | "incidents" | "best">>
}

export function parseFaRate(raw: string): number | null {
  const t = raw.trim().replace(",", ".")
  if (!/^\d*\.?\d+$/.test(t)) return null
  const v = Number(t)
  return Number.isFinite(v) && v >= 0 && v <= 1000 ? v : null
}

export const fmtRate = (v: number) => (Number.isInteger(v) ? String(v) : String(Number(v.toFixed(3))))

/**
 * The picker's defs with the best rule under ``rate`` false alarms an hour
 * first. A picked ``kofn`` / ``conf`` pins that part; the rest is searched.
 */
export function defsAtFaRate(defs: MetricDef[], rate: number, kofn: KofN | null = null, conf: number | null = null): MetricDef[] {
  const r = fmtRate(rate)
  const fas = `${r} false alarm${rate === 1 ? "" : "s"}`
  // A max-n rule only narrows the search (n ≤ its n): k is still searched.
  const cap = kofn?.k == null ? (kofn?.n ?? 20) : null
  const pick = kofn?.k != null ? kofn : null
  const pinned = [kofn && ruleTag(kofn), conf != null && `@${conf.toFixed(2)}`].filter(Boolean).join(" ")
  const group = `≤ ${r} false alarm${rate === 1 ? "" : "s"}/h${pinned ? ` · ${pinned}` : ""}`
  const what = pick && conf != null
    ? `the ${pick.k}-of-${pick.n} rule at the swept step nearest ${conf.toFixed(2)} (both picked: nothing searched; "over" = it raises more than ${fas} per quiet hour)`
    : pick
      ? `the ${pick.k}-of-${pick.n} rule at the confidence (any swept step) that catches the most incidents with at most ${fas} per hour of quiet footage`
      : conf != null
        ? `the k-of-n rule (n ≤ ${cap}) that, at the swept step nearest ${conf.toFixed(2)}, catches the most incidents with at most ${fas} per hour of quiet footage`
        : `the k-of-n rule and confidence (n ≤ ${cap}, any swept step) that catch the most incidents with at most ${fas} per hour of quiet footage`
  const sub = (v: MetricValues) => {
    const s = rule(v.fah_rule)
    return s && (v.fah_rule as { over?: boolean }).over ? `${s} · over` : s
  }
  const mine: MetricDef[] = [
    { key: "fah_recall", label: `Catch @ ≤ ${r} false alarms/h (${pick && conf != null ? pinned : pick ? `${pinned}, best confidence` : conf != null ? `best k of n ${pinned}` : kofn ? `best k of n + confidence, n ≤ ${cap}` : "best k of n + confidence"})`, short: `Catch @${r}/h`, group, better: "high", kind: "pct", missing: "none fits", sub,
      hint: `Share of incidents caught by ${what}; the cell shows that rule and confidence. "none fits" = every setting raises more` },
    { key: "fah_latency", label: `Detect time @ ≤ ${r}/h`, short: "Detect s", group, better: "low", kind: "seconds", missing: "none fits", sub,
      hint: `Median time from an incident starting to its first alert, under ${what}` },
    { key: "fah_per_hour", label: `False alarms / h @ ≤ ${r}/h`, short: "FA/h", group, better: "low", kind: "count", missing: "none fits", sub,
      hint: `The false alarms an hour ${what} actually raises` },
    { key: "fah_precision", label: `Alert precision @ ≤ ${r}/h`, short: "Alert P", group, better: "high", kind: "pct", missing: "none fits", sub,
      hint: `Share of the alerts raised by ${what} that are real incidents` },
  ]
  return [...mine, ...defs.filter((d) => !FAH_KEYS.has(d.key))]
}

/** A video cell's values under the best rule within a false-alarm rate. ``res`` undefined = no answer (see ``error``). */
export function atFaRate(v: MetricValues, res: FaRateResponse | undefined, error?: string): MetricValues {
  const out: MetricValues = { ...v }
  for (const k of FAH_KEYS) out[k] = null
  out.fah_rule = out.fah_pin_rule = out.fah_pin_conf = null
  if (error || !res) { out.fah_error = error ?? "no answer"; return out }
  out.fah_quiet_hours = res.quiet_hours
  out.fah_pin_rule = res.rule
  out.fah_pin_conf = res.conf
  const b = res.best
  if (!b) { out.fah_none = true; return out }
  out.fah_rule = b
  out.fah_recall = b.event_recall
  out.fah_latency = b.median_latency
  out.fah_per_hour = b.per_hour
  out.fah_precision = b.alert_precision
  return out
}
