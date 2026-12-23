import { Fragment, useEffect, useMemo, useState } from "react"
import { isPending, isUnscored, scoreVideoEval, videoMetricsQuery } from "@/lib/videoMetrics"
import { useQueries, useQueryClient } from "@tanstack/react-query"
import { Button } from "@/components/ui/button"
import { api } from "@/lib/api"
import { Link, useNavigate } from "react-router"
import { routes } from "@/lib/nav"
import type { EvalCell, GpuPoolJob, GpuSlot, SummaryView, VideoCell, VlmCell } from "@/lib/types"
import { ALERT_KEYS, AT_CONF_KEYS, DATASET_METRICS, RULE_KEYS, RULE_SILENT_KEYS, VIDEO_METRICS, VLM_METRICS, atConfidence, atRule, defsAtConfidence, defsAtRule, fmtConf, parseKofN, ruleQuery, ruleTag, FAH_KEYS, atFaRate, defsAtFaRate, parseFaRate, fmtRate, type FaRateResponse, type KofN, type RuleResponse, fmtMetric, goodness, groups, metricValue, type MetricDef, type MetricValues } from "./evalMetrics"
import { ago, duration } from "@/lib/format"
import { cn } from "@/lib/utils"
import { StatusBadge } from "@/components/StatusBadge"
import { ScrollFade } from "@/components/data/ScrollFade"
import { soft } from "@/components/data/CellView"
import { useHover } from "./Hover"
import { seq, seqInk, statusFill } from "./scales"
import { CutImagesList } from "./CutImages"
import { ArrowDownWideNarrow, ArrowUpRight, ChevronDown, Images } from "lucide-react"
import { Checkbox } from "@/components/ui/checkbox"
import { Popover, PopoverAnchor, PopoverContent } from "@/components/ui/popover"

/** An eval list's per-dataset stale check: which datasets are checked, and the toggle. */
export type StaleRows = { all: boolean; datasets: string[]; toggle: (dataset: string) => void }

export function BespokeView({ view, area, resourceKey, picked, stale }: { view: SummaryView; area: string; resourceKey: string; picked: string | null; stale?: StaleRows }) {
  switch (view.type) {
    case "eval_matrix": return <EvalMatrix cells={view.cells} parts={view.parts} area={area} resourceKey={resourceKey} picked={picked} limit={picked ? undefined : MATRIX_ROWS}
      rowAction={stale && !stale.all ? (d) => <RowButton on={stale.datasets.includes(d)} onClick={() => stale.toggle(d)}
        title={stale.datasets.includes(d) ? `Stop checking ${d} for stale labels` : `Check whether ${d}'s labels or images changed after its evals ran. Reads the dataset from the data machine.`}>
        {stale.datasets.includes(d) ? "checking" : "check stale"}</RowButton> : undefined} />
    case "video_matrix": return <VideoMatrix cells={view.cells} parts={view.parts} area={area} resourceKey={resourceKey} picked={picked} />
    case "vlm_matrix": return <VlmMatrix cells={view.cells} parts={view.parts} area={area} resourceKey={resourceKey} picked={picked} />
    case "model_stages": return <ModelStages lanes={view.lanes} area={area} resourceKey={resourceKey} />
    case "run_timeline": return <RunTimeline runs={view.runs} area={area} resourceKey={resourceKey} picked={picked} />
    case "dataset_sizes": return <DatasetSizes datasets={view.datasets} area={area} resourceKey={resourceKey} picked={picked} />
    case "gpu_pool": return <GpuPool view={view} area={area} resourceKey={resourceKey} />
  }
}

function Frame({ title, note, children, legend }: { title: string; note?: React.ReactNode; legend?: React.ReactNode; children: React.ReactNode }) {
  return (
    <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-4 pb-3 pt-3">
      <figcaption className="mb-2.5 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <span className="label text-[13.5px] font-bold uppercase tracking-[0.05em]">{title}</span>
        {note && <span className="text-[12px] text-muted-foreground">{note}</span>}
        {legend && <span className="ml-auto flex flex-wrap items-center gap-3 text-[11.5px] text-muted-foreground">{legend}</span>}
      </figcaption>
      {children}
    </figure>
  )
}

/** Rows a list-page matrix shows before "Show all"; a status pick shows every row, so no match hides. */
const MATRIX_ROWS = 12

/** Folds a long list to its first rows, and back. */
function FoldButton({ open, onToggle, more, less, className }: { open: boolean; onToggle: () => void; more: string; less: string; className?: string }) {
  return (
    <button type="button" onClick={onToggle} aria-expanded={open}
      className={cn("mt-2 inline-flex items-center gap-1 rounded-sm text-[12.5px] text-graphite-200 underline underline-offset-4 hover:text-foreground focus-visible:outline-2 focus-visible:outline-fluoro", className)}>
      {open ? less : more}
      <ChevronDown aria-hidden className={cn("size-3.5 transition-transform", open && "rotate-180")} />
    </button>
  )
}

/**
 * Models × datasets, each cell the latest eval of that pair, filled by the
 * picked metric (mAP50 by default). The answer to "how does each model do on
 * each test set" in one look.
 */
export function EvalMatrix({ cells, parts, area, resourceKey, picked, metric = "map50", limit, title = "Models × test sets", corner, rowAction }: {
  cells: EvalCell[]; area: string; resourceKey: string;
  /** Merged dataset → the datasets it was merged from; those row names drill down. */
  parts?: Record<string, string[]>
  picked?: string | null; metric?: string
  /** Extra control at the start of the legend (e.g. a time-range picker). */
  corner?: React.ReactNode
  /** Show only the first N test sets (best first) until expanded. */
  limit?: number
  title?: string
  rowAction?: (row: string) => React.ReactNode
}) {
  const mcells = useMemo(() => cells.map((c) => ({ ...c, values: c as unknown as MetricValues })), [cells])
  return (
    <MetricMatrix cells={mcells} defs={DATASET_METRICS} area={area} resourceKey={resourceKey} picked={picked}
      metric={metric} limit={limit} title={title} corner={corner} rowAction={rowAction} storageKey="matrix.metric.dataset" what="datasets" parts={parts}
      splitUrl={(pk) => `/api/dataset-evals/${encodeURIComponent(String(pk))}/parts`}
      slices={DATASET_SLICES}
      sliceUrl={(pk, dim, part) => `/api/dataset-evals/${encodeURIComponent(String(pk))}/buckets?dim=${encodeURIComponent(dim)}${part ? `&part=${encodeURIComponent(part)}` : ""}`}
      iouUrl={(pk, iou) => `/api/dataset-evals/${encodeURIComponent(String(pk))}/at-iou?iou=${iou}`}
      showImages sweepable />
  )
}

/** The video matrix's loaded test sets, kept for the browser tab. */
const LOADED_KEY = "matrix.video.loaded"

/** A small control at the start of a matrix row. */
function RowButton({ on, onClick, title, disabled, children }: { on?: boolean; onClick: () => void; title: string; disabled?: boolean; children: React.ReactNode }) {
  return (
    <button onClick={onClick} title={title} disabled={disabled} aria-pressed={on}
      className={cn("mr-1.5 inline-flex h-5 items-center rounded-[3px] border px-1.5 align-middle text-[10.5px] focus-visible:outline-2 focus-visible:outline-fluoro disabled:opacity-50",
        on ? "border-fluoro text-fluoro" : "border-graphite-700 text-muted-foreground hover:border-graphite-500 hover:text-foreground")}>
      {children}
    </button>
  )
}

/** Per tracked object with no rule picked: each cell's best k of n, every n the search tried (video_analytics.SEARCH_MAX_N). */
const ANY_TRACKED_RULE: KofN = { k: null, n: 20 }

/** Models × video test sets: the latest video eval of each pair, its metrics fetched per cell. A test set's name opens its folders. */
function VideoMatrix({ cells, parts, area, resourceKey, picked }: { cells: VideoCell[]; parts?: Record<string, string[]>; area: string; resourceKey: string; picked: string | null }) {
  // Stored scores only: a run never scored stays empty until "Score" is
  // pressed, since scoring pulls all its prediction files off the data machine.
  // Nothing is read until a test set's row is loaded (kept for the tab).
  const [loaded, setLoaded] = useState<Set<string>>(() => new Set(JSON.parse(sessionStorage.getItem(LOADED_KEY) ?? "[]") as string[]))
  const load = (sets: string[]) => setLoaded((prev) => {
    const next = new Set([...prev, ...sets])
    sessionStorage.setItem(LOADED_KEY, JSON.stringify([...next]))
    return next
  })
  const results = useQueries({
    queries: cells.map((c) => ({ ...videoMetricsQuery<MetricValues>(c.pk, { score: false }), enabled: c.has_results && loaded.has(c.dataset) })),
  })
  const client = useQueryClient()
  const [asking, setAsking] = useState<string | null>(null)
  const waiting = (i: number) => cells[i].has_results && loaded.has(cells[i].dataset) && (results[i].isLoading || isPending(results[i].data))
  const unscored = cells.filter((c, i) => c.has_results && isUnscored(results[i].data))
  const unloadedSets = [...new Set(cells.filter((c) => c.has_results && !loaded.has(c.dataset)).map((c) => c.dataset))]
  const mcells = cells.map((c, i) => ({
    ...c,
    values: !c.has_results ? {}
      : !loaded.has(c.dataset) ? ({ unloaded: true } as unknown as MetricValues)
      : isUnscored(results[i].data) ? ({ unscored: true } as unknown as MetricValues)
      : waiting(i) ? undefined : (results[i].data as MetricValues | undefined),
    error: results[i].error ? (results[i].error as Error).message : undefined,
  }))
  const score = async (key: string, pks: (string | number)[]) => {
    setAsking(key)
    try {
      await Promise.all(pks.map((pk) => scoreVideoEval(pk)))
      await client.invalidateQueries({ queryKey: ["video-eval-metrics"] })
    } finally {
      setAsking(null)
    }
  }
  const rowAction = (d: string) => {
    if (!cells.some((c) => c.dataset === d && c.has_results)) return null
    if (!loaded.has(d)) {
      return <RowButton onClick={() => load([d])} title={`Read ${d}'s stored scores from the data machine`}>load</RowButton>
    }
    const missing = unscored.filter((c) => c.dataset === d).map((c) => c.pk)
    return missing.length
      ? <RowButton onClick={() => score(d, missing)} disabled={asking !== null}
          title={`Score ${missing.length} run${missing.length > 1 ? "s" : ""} on ${d}. Each reads all its prediction files from the data machine, a few minutes per run, one at a time.`}>
          {asking === d ? "queuing…" : `score ${missing.length}`}</RowButton>
      : null
  }
  const pending = cells.filter((_c, i) => waiting(i)).length
  const backfilling = results.filter((r) => (r.data as { alert_by_conf_pending?: boolean } | undefined)?.alert_by_conf_pending).length
  return (
    <MetricMatrix cells={mcells} defs={VIDEO_METRICS} area={area} resourceKey={resourceKey} picked={picked} limit={picked ? undefined : MATRIX_ROWS}
      metric="silent_recall" title="Models × video test sets" storageKey="matrix.metric.video" what="test sets"
      rowHead="test set ↓ · model →"
      parts={parts} foldered
      splitUrl={(pk) => `/api/video-evals/${encodeURIComponent(String(pk))}/parts`}
      slices={VIDEO_SLICES}
      sliceUrl={(pk, dim) => `/api/video-evals/${encodeURIComponent(String(pk))}/buckets?dim=${encodeURIComponent(dim)}`}
      iouUrl={(pk, iou) => `/api/video-evals/${encodeURIComponent(String(pk))}/at-iou?iou=${iou}`}
      // Video slices are scored at the run's own IoU only.
      iouSkipsSlices sweepable
      iouHint="Re-score every cell's frame metrics (mAP, P/R/F1) with boxes matched at another IoU. Alerts are matched in time, not by box overlap, so they don't move. The metrics worker scores each run once per IoU"
      ruleUrl={(pk, r, tracks) => `/api/video-evals/${encodeURIComponent(String(pk))}/at-rule?${ruleQuery(r)}${tracks ? "&count=tracks" : ""}`}
      faRateUrl={(pk, rate, r, conf, tracks) => `/api/video-evals/${encodeURIComponent(String(pk))}/at-fa-rate?per_hour=${rate}${r ? `&${ruleQuery(r)}` : ""}${conf != null ? `&conf=${conf}` : ""}${tracks ? "&count=tracks" : ""}`}
      trackable rowAction={rowAction}
      corner={<>
        {unloadedSets.length > 0 && (
          <Button size="sm" variant="outline" className="h-7" onClick={() => load(unloadedSets)}
            title="Read every test set's stored scores from the data machine">
            Load all <span className="num">{unloadedSets.length}</span>
          </Button>
        )}
        {unscored.length > 0 && (
          <Button size="sm" variant="outline" className="h-7" disabled={asking !== null} onClick={() => score("*", unscored.map((c) => c.pk))}
            title="Have the metrics worker score these runs. Each one reads all its prediction files from the data machine, a few minutes per run, one run at a time.">
            {asking === "*" ? "Queuing…" : <>Score <span className="num">{unscored.length}</span> unscored</>}
          </Button>
        )}
      </>}
      extraNote={<>{unloadedSets.length ? <> · <span className="num">{unloadedSets.length}</span> test sets not loaded</> : null}{unscored.length ? <> · <span className="num">{unscored.length}</span> not scored</> : null}{pending ? <> · scoring <span className="num">{pending}</span>…</>
        : backfilling ? <> · per-confidence alerts for <span className="num">{backfilling}</span> runs…</> : null}</>} />
  )
}

/** VLM models × datasets: the latest graded dataset run of each pair, one column per model and mode. */
function VlmMatrix({ cells, parts, area, resourceKey, picked }: { cells: VlmCell[]; parts?: Record<string, string[]>; area: string; resourceKey: string; picked: string | null }) {
  return (
    <MetricMatrix cells={cells} defs={VLM_METRICS} area={area} resourceKey={resourceKey} picked={picked} limit={picked ? undefined : MATRIX_ROWS}
      metric="map" title="VLM models × datasets" storageKey="matrix.metric.vlm" what="datasets"
      rowHead="dataset ↓ · model →" parts={parts}
      splitUrl={(pk) => `/api/vlm-dataset-runs/${encodeURIComponent(String(pk))}/parts`} />
  )
}

/**
 * What a video eval is sliced on (``console.eval_metrics.VIDEO_SLICE_DIMS``),
 * scored by the metrics worker beside its whole-set metrics: frame metrics per
 * bucket, and alerts per bucket of incidents (box size, boxes on screen) or of
 * clips (resolution).
 */
const VIDEO_SLICES: SliceDef[] = [
  { key: "box_size", label: "Box size" },
  { key: "image_res", label: "Frame resolution" },
  { key: "crowding", label: "Boxes per frame" },
]

/** Fixed-bucket slices the backend can re-score a dataset eval on (``console.eval_metrics.SLICE_DIMS``). */
const DATASET_SLICES: SliceDef[] = [
  { key: "box_size", label: "Box size" },
  { key: "image_res", label: "Image resolution" },
  { key: "crowding", label: "Boxes per image" },
  { key: "brightness", label: "Brightness" },
  { key: "colour_mode", label: "Colour mode" },
]

type SliceDef = { key: string; label: string }
type SliceResponse = {
  dim: string; label: string; unit: string; scope: "box" | "frame"; note?: string; error?: string
  buckets: { key: string; label: string; metrics: MetricValues & { empty?: boolean; boxes?: number } }[]
}

type MatrixCell = {
  model: string; dataset: string; pk: string | number; status: string | null; runs: number
  /** Where a click goes, when not the row's detail page. */
  to?: string
  /** undefined = still loading. */
  values: MetricValues | undefined
  error?: string
  /** Scored from this merged dataset's eval, on this part's images only. */
  split?: string
  /** That part is a Videos-tab folder of the test set's clips. */
  folder?: boolean
  /** Re-scored on one bucket only: what it is, for the tooltip. */
  slice?: { label: string; bucket: string; unit: string; scope: string; note?: string }
}

function storedString(key: string): string | null {
  try { return localStorage.getItem(key) } catch { return null }
}
function storeString(key: string, v: string | null) {
  try { if (v == null) localStorage.removeItem(key); else localStorage.setItem(key, v) } catch { /* storage blocked */ }
}

/** One cell's values on the picked bucket of a slice response. */
function sliceCell(c: MatrixCell, q: { isLoading: boolean; error: unknown; data?: SliceResponse }, bucket: string | undefined): MatrixCell {
  // A video eval's slices come from the metrics worker: still scoring = still loading.
  if (q.isLoading || isPending(q.data)) return { ...c, values: undefined }
  if (q.error || q.data?.error || !q.data) return { ...c, values: {}, error: q.data?.error ?? (q.error as Error | null)?.message ?? "could not slice" }
  const b = q.data.buckets.find((x) => x.key === bucket)
  return {
    ...c, values: b?.metrics ?? {},
    slice: { label: q.data.label, bucket: b?.label ?? "?", unit: q.data.unit, scope: q.data.scope, note: q.data.note },
  }
}

function readStored(key: string, fallback: string, defs: MetricDef[]) {
  try {
    const v = localStorage.getItem(key)
    if (v && defs.some((d) => d.key === v)) return v
  } catch { /* storage blocked */ }
  return fallback
}

function MetricMatrix({ cells: rawCells, defs: baseDefs, area, resourceKey, picked, metric, limit, title, corner, storageKey, what, rowHead = "test set ↓ · model →", extraNote, parts, splitUrl, slices, sliceUrl, showImages, sweepable, iouUrl, iouSkipsSlices, iouHint, ruleUrl, faRateUrl, trackable, foldered, rowAction }: {
  cells: MatrixCell[]; defs: MetricDef[]; area: string; resourceKey: string; picked?: string | null
  metric: string; limit?: number; title: string; corner?: React.ReactNode; storageKey: string; what: string
  rowHead?: string; extraNote?: React.ReactNode; parts?: Record<string, string[]>
  /** Where one eval's per-part split lives; with it, a merged dataset's parts are scored from its evals. */
  splitUrl?: (pk: string | number) => string
  /** Bucketed slices (box size, resolution…) every cell can be re-scored on, and where one eval's buckets live. */
  slices?: SliceDef[]
  sliceUrl?: (pk: string | number, dim: string, part?: string) => string
  /** A cell click opens a menu: its eval page, or its images in the current cut, by source dataset. */
  showImages?: boolean
  /** Cells carry a confidence ``sweep``: offer the slider that reads P/R/F1/FP of every cell at one confidence. */
  sweepable?: boolean
  /** One eval's whole test set re-scored at another match IoU; with it, the IoU slider. */
  iouUrl?: (pk: string | number, iou: number) => string
  /** The slices can't be scored at another IoU: hide the IoU control while one is picked. */
  iouSkipsSlices?: boolean
  /** The IoU button's tooltip, when the default (dataset) one is wrong. */
  iouHint?: string
  /** One video eval's alerts under a chosen k-of-n rule; with it, the rule picker. */
  ruleUrl?: (pk: string | number, rule: KofN, tracks: boolean) => string
  /** The best k of n + confidence of one video eval under a false-alarm rate (a picked rule / confidence pins that part); with it, the rate box. */
  faRateUrl?: (pk: string | number, perHour: number, rule: KofN | null, conf: number | null, tracks: boolean) => string
  /** Alerts can be counted per tracked object (DeepStream runs): with it, the per frame / per tracked object toggle. */
  trackable?: boolean
  /** The parts are the folders a video test set's clips are in, not merged datasets: scored by the metrics worker, whole set only (no slices), alerts read at the whole set's rule. */
  foldered?: boolean
  /** A control at the start of each row (a test set's own Load / Score / Check stale button). */
  rowAction?: (row: string) => React.ReactNode
}) {
  const hover = useHover()
  const [menu, setMenu] = useState<{ key: string; images: boolean } | null>(null)
  const navigate = useNavigate()
  // One match IoU for the whole table (null = the eval's own, 0.5). The slider
  // moves a draft; the table re-scores once it settles.
  const [iouRaw, setIouRaw] = useState<number | null>(() => {
    const raw = storedString(`${storageKey}.iou`)
    const v = Number(raw)
    return raw != null && Number.isFinite(v) ? v : null
  })
  const iou = iouUrl ? iouRaw : null
  const [iouDraft, setIouDraft] = useState<number | null>(iou)
  useEffect(() => {
    if (iouDraft === iou) return
    const t = setTimeout(() => { setIouRaw(iouDraft); storeString(`${storageKey}.iou`, iouDraft == null ? null : String(iouDraft)) }, 350)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [iouDraft])
  const withIou = (url: string) => (iouOn == null ? url : `${url}${url.includes("?") ? "&" : "?"}iou=${iouOn}`)
  // One confidence for the whole table (null = each cell at its own best-F1 / operating point).
  const [confRaw, setConfRaw] = useState<number | null>(() => {
    const v = Number(storedString(`${storageKey}.conf`))
    return storedString(`${storageKey}.conf`) != null && Number.isFinite(v) ? v : null
  })
  const conf = sweepable ? confRaw : null
  const setConf = (v: number | null) => { setConfRaw(v); storeString(`${storageKey}.conf`, v == null ? null : String(v)) }
  // One k-of-n rule for the whole table (null = each cell's best rule). The
  // text box is a draft; the table re-reads once it parses and settles.
  const [ruleRaw, setRuleRaw] = useState<KofN | null>(() => parseKofN(storedString(`${storageKey}.rule`) ?? ""))
  const [ruleText, setRuleText] = useState<string | null>(() => (ruleRaw ? ruleTag(ruleRaw) : null))
  useEffect(() => {
    const parsed = ruleText == null ? null : parseKofN(ruleText)
    if (ruleText != null && !parsed) return
    if (parsed?.k === ruleRaw?.k && parsed?.n === ruleRaw?.n) return
    const t = setTimeout(() => { setRuleRaw(parsed); storeString(`${storageKey}.rule`, parsed ? ruleTag(parsed) : null) }, 350)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ruleText])
  // Count k of n per frame (default) or per tracked object. Per object, every
  // alert metric is read from the run's tracked grid: with no rule picked,
  // under each cell's best k of n (any n searched).
  const [countRaw, setCountRaw] = useState<string | null>(() => storedString(`${storageKey}.count`))
  const perTrack = !!trackable && !!ruleUrl && countRaw === "tracks"
  const setPerTrack = (v: boolean) => { setCountRaw(v ? "tracks" : null); storeString(`${storageKey}.count`, v ? "tracks" : null) }
  const kofn = ruleUrl ? (ruleRaw ?? (perTrack ? ANY_TRACKED_RULE : null)) : null
  // A false-alarm budget for the whole table (null = off): each cell shows the
  // k of n and confidence catching the most within it. Draft text like the rule.
  const [faRaw, setFaRaw] = useState<number | null>(() => parseFaRate(storedString(`${storageKey}.farate`) ?? ""))
  const [faText, setFaText] = useState<string | null>(() => (faRaw != null ? fmtRate(faRaw) : null))
  useEffect(() => {
    const parsed = faText == null ? null : parseFaRate(faText)
    if (faText != null && parsed == null) return
    if (parsed === faRaw) return
    const t = setTimeout(() => { setFaRaw(parsed); storeString(`${storageKey}.farate`, parsed == null ? null : String(parsed)) }, 350)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [faText])
  const faRate = faRateUrl ? faRaw : null
  const defs = useMemo(() => {
    let d = conf == null ? baseDefs : defsAtConfidence(baseDefs, conf)
    if (kofn) d = defsAtRule(d, kofn, conf)
    if (faRate != null) d = defsAtFaRate(d, faRate, ruleUrl ? ruleRaw : null, conf)
    if (iou == null) return d
    const at = `IoU ${iou.toFixed(2)}`
    return d.map((x) => x.key === "map50" ? { ...x, label: `mAP@${iou.toFixed(2)}`, short: `mAP@${iou.toFixed(2)}`, hint: `Mean average precision with a box counted as found at ${at}` }
      : x.key === "map50_95" ? { ...x, hint: `${x.hint} (does not depend on the IoU slider)` } : x)
  }, [baseDefs, conf, iou, kofn?.k, kofn?.n, faRate])
  const atConf = (c: MatrixCell): MatrixCell => (conf == null || !c.values ? c : { ...c, values: atConfidence(c.values, conf) })
  const [m, setMRaw] = useState<string>(() => readStored(storageKey, metric, faRateUrl ? defsAtFaRate(baseDefs, 1) : baseDefs))
  const setM = (k: string) => { setMRaw(k); try { localStorage.setItem(storageKey, k) } catch { /* ignore */ } }
  // A best-rule alert metric isn't offered under a picked rule: show the rule's catch instead (and go back after).
  const ruleTwin = m === "silent_recall" ? "rule_silent_recall" : m === "silent_latency" ? "rule_silent_latency"
    : m === "catch_fa5" ? "rule_fa5" : m === "catch_fa10" ? "rule_fa10" : "rule_recall"
  const def = defs.find((d) => d.key === m) ?? (kofn && defs.find((d) => d.key === ruleTwin))
    ?? (FAH_KEYS.has(m) ? defs.find((d) => d.key === "catch_1fah") : undefined) ?? defs[0]
  // Alerts are matched in time, not by box overlap: the IoU only applies to
  // frame metrics. Kept (and stored) while an alert metric is picked.
  const iouApplies = !ALERT_KEYS.has(def.key)
  const iouOn = iouApplies ? iou : null
  const [expanded, setExpanded] = useState(false)
  const [pick, setPickRaw] = useState<ModelPick>(() => {
    try {
      const v = JSON.parse(storedString(`${storageKey}.models`) ?? "null")
      if (v && (v.mode === "all" || v.mode === "pick") && Array.isArray(v.models)) return v
      if (v && v.mode === "top" && typeof v.row === "string") return v
    } catch { /* not stored */ }
    return { mode: "all", models: [] }
  })
  const setPick = (p: ModelPick) => { setPickRaw(p); storeString(`${storageKey}.models`, JSON.stringify(p)) }
  // Drill-down path through merged datasets: [] = every dataset, else the last
  // one is shown above the datasets it was merged from.
  const [trail, setTrailRaw] = useState<string[]>([])
  // A path the data no longer backs (another time range, another folder) shows everything.
  const focus = trail.length && parts?.[trail[trail.length - 1]] ? trail[trail.length - 1] : null
  // Slice → bucket: every cell shows its eval re-scored on that bucket only.
  const [dimRaw, setDimRaw] = useState<string | null>(() => storedString(`${storageKey}.slice`))
  const canSlice = !!slices && !!sliceUrl && !(foldered && focus)
  const dim = canSlice && dimRaw && slices!.some((s) => s.key === dimRaw) ? dimRaw : null
  const [bucketRaw, setBucketRaw] = useState<string | null>(() => storedString(`${storageKey}.bucket`))
  const setDim = (k: string | null) => { setDimRaw(k); storeString(`${storageKey}.slice`, k); setBucketRaw(null); storeString(`${storageKey}.bucket`, null) }
  const setBucket = (k: string) => { setBucketRaw(k); storeString(`${storageKey}.bucket`, k) }
  const sliceQs = useQueries({
    queries: (dim ? rawCells : []).map((c) => ({
      queryKey: ["eval-slice", withIou(sliceUrl!(c.pk, dim!))],
      queryFn: () => api.get<SliceResponse>(withIou(sliceUrl!(c.pk, dim!))),
      staleTime: 10 * 60_000,
      refetchInterval: (q: { state: { data?: unknown } }) => (isPending(q.state.data) ? 15_000 : false),
    })),
  })
  const bucketOpts = sliceQs.find((q) => q.data?.buckets?.length)?.data?.buckets ?? []
  const bucket = bucketOpts.find((b) => b.key === bucketRaw)?.key ?? bucketOpts[0]?.key
  // Whole test set at another IoU: each cell re-scored from its match table.
  const iouQs = useQueries({
    queries: (iouOn != null && !dim ? rawCells : []).map((c) => ({
      queryKey: ["eval-iou", iouUrl!(c.pk, iouOn!)],
      queryFn: () => api.get<{ metrics?: MetricValues; error?: string }>(iouUrl!(c.pk, iouOn!)),
      staleTime: 10 * 60_000,
      // A video eval is re-scored at a new IoU by the metrics worker.
      refetchInterval: (q: { state: { data?: unknown } }) => (isPending(q.state.data) ? 10_000 : false),
    })),
  })
  // Under a picked rule: each run's alerts at that rule, at every swept confidence.
  const ruleQs = useQueries({
    queries: (kofn && !dim ? rawCells : []).map((c) => ({
      queryKey: ["eval-rule", ruleUrl!(c.pk, kofn!, perTrack)],
      queryFn: () => api.get<RuleResponse>(ruleUrl!(c.pk, kofn!, perTrack)),
      staleTime: 10 * 60_000,
      enabled: (c as { has_results?: boolean }).has_results !== false,
      // A run scored before the rule grid was kept is searched again by the
      // metrics worker, at the front of its queue and in a second or two.
      refetchInterval: (q: { state: { data?: unknown } }) => (isPending(q.state.data) ? 3_000 : false),
    })),
  })
  const ruling = ruleQs.filter((q) => q.isLoading || isPending(q.data)).length
  const withRule = (c: MatrixCell, i: number): MatrixCell => {
    if (!kofn || dim || !c.values || !("incidents" in c.values)) return c
    const q = ruleQs[i]
    if (!q || q.isLoading || isPending(q.data)) return { ...c, values: undefined }
    const err = q.data?.error ?? (q.error as Error | null)?.message
    return { ...c, values: { ...atRule(c.values, err ? undefined : q.data, conf, err), untracked: !!(q.data as { untracked?: boolean } | undefined)?.untracked } }
  }
  // Under a false-alarm budget: each run's best k of n + confidence within it, from its stored grid.
  const faQs = useQueries({
    queries: (faRate != null && !dim ? rawCells : []).map((c) => ({
      queryKey: ["eval-farate", faRateUrl!(c.pk, faRate!, ruleRaw, conf, perTrack)],
      queryFn: () => api.get<FaRateResponse>(faRateUrl!(c.pk, faRate!, ruleRaw, conf, perTrack)),
      staleTime: 10 * 60_000,
      enabled: (c as { has_results?: boolean }).has_results !== false,
      refetchInterval: (q: { state: { data?: unknown } }) => (isPending(q.state.data) ? 3_000 : false),
    })),
  })
  const faReading = faQs.filter((q) => q.isLoading || isPending(q.data)).length
  const withFaRate = (c: MatrixCell, i: number): MatrixCell => {
    if (faRate == null || dim || !c.values || !("incidents" in c.values)) return c
    const q = faQs[i]
    if (!q || q.isLoading || isPending(q.data)) return { ...c, values: undefined }
    const err = q.data?.error ?? (q.error as Error | null)?.message
    return { ...c, values: { ...atFaRate(c.values, err ? undefined : q.data, err), untracked: !!(q.data as { untracked?: boolean } | undefined)?.untracked } }
  }
  const slicing = sliceQs.filter((q) => q.isLoading || isPending(q.data)).length + iouQs.filter((q) => q.isLoading || isPending(q.data)).length
  const cells = useMemo(
    () => (dim ? rawCells.map((c, i) => sliceCell(c, sliceQs[i] ?? { isLoading: true, error: null }, bucket))
      : iouOn != null ? rawCells.map((c, i): MatrixCell => {
          const q = iouQs[i]
          if (!q || q.isLoading || isPending(q.data)) return { ...c, values: undefined }
          if (q.data?.error?.includes("no match table")) return { ...c, values: { no_table: true } }
          if (q.error || q.data?.error || !q.data?.metrics) return { ...c, values: {}, error: q.data?.error ?? (q.error as Error | null)?.message ?? "could not re-score" }
          return { ...c, values: q.data.metrics }
        })
      : rawCells).map(atConf).map(withRule).map((c, i) => withFaRate(c, i)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [rawCells, dim, bucket, conf, iouOn, kofn?.k, kofn?.n, perTrack, sliceQs.map((q) => q.dataUpdatedAt + ":" + q.status).join(), iouQs.map((q) => q.dataUpdatedAt + ":" + q.status).join(), ruleQs.map((q) => q.dataUpdatedAt + ":" + q.status).join(), faRate, faQs.map((q) => q.dataUpdatedAt + ":" + q.status).join()],
  )
  // Merged parts unfolded in place under the focused dataset (a nested merge
  // collapses down into the same table instead of opening a new one).
  const [unfolded, setUnfolded] = useState<Set<string>>(() => new Set())
  const setTrail = (t: string[]) => { setTrailRaw(t); setUnfolded(new Set()) }
  const toggleUnfold = (d: string) => setUnfolded((cur) => { const n = new Set(cur); if (n.has(d)) n.delete(d); else n.add(d); return n })
  const focusParts = focus ? parts![focus] : null
  // The focused dataset's parts plus every unfolded part's own parts, any depth.
  const shownParts: string[] = []
  if (focus) {
    const seen = new Set([focus])
    const walk = (names: string[]) => names.forEach((p) => {
      if (seen.has(p)) return
      seen.add(p); shownParts.push(p)
      if (unfolded.has(p) && parts?.[p]) walk(parts[p])
    })
    walk(focusParts!)
  }
  // Every part's row is scored from the evals of the merged dataset at the top
  // of the path: the same run, on that part's images (nothing is re-run).
  const root = focus ? trail[0] : null
  const rootCells = root && splitUrl ? rawCells.filter((c) => c.dataset === root) : []
  const splits = useQueries({
    queries: (dim ? [] : rootCells).map((c) => ({
      queryKey: ["eval-split", withIou(splitUrl!(c.pk))],
      queryFn: () => api.get<{ parts: Record<string, MetricValues>; frame_pending?: boolean; error?: string }>(withIou(splitUrl!(c.pk))),
      staleTime: 10 * 60_000,
      enabled: (c as { has_results?: boolean }).has_results !== false,
      // A video eval's folders come from the metrics worker: alerts in seconds, frame metrics after.
      refetchInterval: (q: { state: { data?: unknown } }) => (isPending(q.state.data) ? 3_000
        : (q.state.data as { frame_pending?: boolean } | undefined)?.frame_pending ? 10_000 : false),
    })),
  })
  // The picked rule / false-alarm budget on each folder: the setting is chosen
  // on the whole set, the folders are read at it.
  const folderCells = foldered ? rootCells.filter((c) => (c as { has_results?: boolean }).has_results !== false) : []
  const folderQuery = <T extends { parts?: Record<string, unknown> }>(url: string) => ({
    queryKey: ["eval-folders", url],
    queryFn: () => api.get<T>(url),
    staleTime: 10 * 60_000,
    refetchInterval: (q: { state: { data?: unknown } }) => (isPending(q.state.data) ? 3_000 : false as const),
  })
  const folderRuleQs = useQueries({
    queries: (kofn ? folderCells : []).map((c) => folderQuery<RuleResponse>(`${ruleUrl!(c.pk, kofn!, perTrack)}&split=1`)),
  })
  const folderFaQs = useQueries({
    queries: (faRate != null ? folderCells : []).map((c) => folderQuery<FaRateResponse>(`${faRateUrl!(c.pk, faRate!, ruleRaw, conf, perTrack)}&split=1`)),
  })
  /** One folder's values under the picked rule / budget; undefined while they are read. */
  const folderValues = (c: MatrixCell, p: string, v: MetricValues): MetricValues | undefined => {
    let out: MetricValues | undefined = v
    if (!("incidents" in v)) return out
    const i = folderCells.findIndex((x) => x.pk === c.pk)
    if (kofn) {
      const q = folderRuleQs[i]
      if (!q || q.isLoading || isPending(q.data)) return undefined
      const err = q.data?.error ?? (q.error as Error | null)?.message
      const mine = q.data?.parts?.[p]
      out = { ...atRule(out, mine && q.data ? { ...q.data, ...mine } : undefined, conf, err, q.data),
        untracked: !!(q.data as { untracked?: boolean } | undefined)?.untracked }
    }
    if (faRate != null) {
      const q = folderFaQs[i]
      if (!q || q.isLoading || isPending(q.data)) return undefined
      const err = q.data?.error ?? (q.error as Error | null)?.message
      const mine = q.data?.parts?.[p]
      out = { ...atFaRate(out, mine && q.data ? { ...q.data, ...mine } : undefined, err),
        untracked: !!(q.data as { untracked?: boolean } | undefined)?.untracked }
    }
    return out
  }
  // Sliced, each part is its own request: that part's images, then the bucket.
  const partNames = focus ? [focus, ...shownParts].filter((p) => p !== root) : []
  const partReqs = dim ? rootCells.flatMap((c) => partNames.map((p) => ({ c, p, url: withIou(sliceUrl!(c.pk, dim, p)) }))) : []
  const partQs = useQueries({
    queries: partReqs.map((r) => ({
      queryKey: ["eval-slice", r.url],
      queryFn: () => api.get<SliceResponse>(r.url),
      staleTime: 10 * 60_000,
    })),
  })
  const splitAt = new Map<string, MatrixCell>()
  partReqs.forEach((r, i) => {
    const q = partQs[i]
    if (q.data?.error && !q.isLoading) return
    splitAt.set(`${r.c.model}\u0000${r.p}`, atConf({ ...sliceCell(r.c, q, bucket), dataset: r.p, split: root!, runs: 1 }))
  })
  rootCells.forEach((c, i) => {
    if (dim) return
    const q = splits[i]
    if (q.isError || q.data?.error) return
    for (const p of [focus!, ...shownParts]) {
      if (p === root) continue
      // Frame metrics follow a folder's alerts: still scoring while one is picked.
      if (q.isLoading || isPending(q.data) || (q.data?.frame_pending && !ALERT_KEYS.has(def.key))) {
        splitAt.set(`${c.model}\u0000${p}`, { ...c, dataset: p, values: undefined, split: root! }); continue
      }
      const v = q.data?.parts?.[p]
      if (!v) continue
      const cell = atConf({ ...c, dataset: p, values: v, split: root!, folder: foldered, runs: 1 })
      splitAt.set(`${c.model}\u0000${p}`, foldered ? { ...cell, values: folderValues(c, p, cell.values!) } : cell)
    }
  })
  const splitStamp = [...splits, ...folderRuleQs, ...folderFaQs].map((q) => q.dataUpdatedAt).join()
  const scoring = splits.filter((q) => q.isLoading || isPending(q.data) || q.data?.frame_pending).length + partQs.filter((q) => q.isLoading).length + slicing
  const dimDef = dim ? slices!.find((s) => s.key === dim) : null
  const bucketLabel = bucketOpts.find((b) => b.key === bucket)?.label
  const iouNote = iouOn != null ? <> · matched at IoU <span className="num text-fluoro">{iouOn.toFixed(2)}</span></> : null
  // mAP and the curve points are the whole curve: no single confidence to read them at.
  const confApplies = AT_CONF_KEYS.has(def.key) || RULE_KEYS.has(def.key) || FAH_KEYS.has(def.key)
  const confNote = conf != null && confApplies
    ? <> · read at confidence <span className="num text-fluoro">{conf.toFixed(2)}</span></>
    : null
  const ruleReading = ruling ? <> · reading <span className="num">{ruling}</span>…</> : null
  const ruleNote = !kofn || dim ? null : kofn.k == null
    ? <> · alerts under each cell's best k of n with <span className="num text-fluoro">n ≤ {kofn.n}</span>{conf == null ? " at its best confidence" : ""}{ruleReading}</>
    : <> · alerts under <span className="num text-fluoro">{kofn.k}/{kofn.n}</span>{conf == null ? " at each run's own threshold" : ""}{ruleReading}</>
  const untrackedN = !perTrack || dim ? 0
    : rawCells.filter((_c, i) => (faRate != null ? faQs[i] : ruleQs[i])?.data && ((faRate != null ? faQs[i] : ruleQs[i])!.data as { untracked?: boolean }).untracked).length
  const trackNote = perTrack && !dim
    ? <> · k of n counted <span className="text-fluoro">per tracked object</span>{untrackedN ? <> · <span className="num">{untrackedN}</span> {untrackedN === 1 ? "run has" : "runs have"} no tracker ids (trainer)</> : null}</>
    : null
  const pickedRule = kofn?.k != null
  const faNote = faRate != null && !dim ? <> · {pickedRule && conf != null ? "picked rule and confidence" : pickedRule ? "best confidence for the picked rule" : conf != null ? "best rule at the picked confidence" : "best rule and confidence"}{kofn?.k == null && ruleRaw ? <> (n ≤ {kofn!.n})</> : null} within <span className="num text-fluoro">{fmtRate(faRate)}</span> false alarms/h{faReading ? <> · reading <span className="num">{faReading}</span>…</> : null}</> : null
  const sliceNote = dimDef ? <> · only <span className="text-fluoro">{dimDef.label.toLowerCase()} {bucketLabel ?? "…"}</span></> : null
  const shownKey = shownParts.join("\u0000")
  const { models: allModels, datasets, at, depth } = useMemo(() => {
    const at = new Map(cells.map((c) => [`${c.model}\u0000${c.dataset}`, c]))
    const score = (c: MatrixCell) => { const v = metricValue(c.values, def.key); return v == null ? null : goodness(def, v) }
    const mean = (vals: (number | null)[]) => {
      const v = vals.filter((x): x is number => x != null)
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : -1
    }
    const models = [...new Set(cells.map((c) => c.model))].sort((a, b) => mean(cells.filter((c) => c.model === b).map(score)) - mean(cells.filter((c) => c.model === a).map(score)))
    const byScore = (a: string, b: string) => mean(cells.filter((c) => c.dataset === b).map(score)) - mean(cells.filter((c) => c.dataset === a).map(score))
    if (focus && focusParts) {
      // The merged dataset, then its parts; only models evaluated on one of them.
      // Each unfolded part's own parts sit right under it, one level deeper.
      // A part is scored on the split cells, so rank with those when present.
      const rowScore = (d: string) => mean(models.map((mo) => {
        const c = splitAt.get(`${mo}\u0000${d}`) ?? (foldered ? undefined : at.get(`${mo}\u0000${d}`))
        return c ? score(c) : null
      }))
      const rows: string[] = [focus]
      const depth = new Map<string, number>([[focus, 0]])
      const seen = new Set([focus])
      const walk = (names: string[], level: number) => {
        for (const p of [...names].sort((a, b) => rowScore(b) - rowScore(a))) {
          if (seen.has(p)) continue
          seen.add(p); rows.push(p); depth.set(p, level)
          if (unfolded.has(p) && parts?.[p]) walk(parts[p], level + 1)
        }
      }
      walk(focusParts, 1)
      const shown = new Set(rows)
      const inView = cells.filter((c) => shown.has(c.dataset))
      return { models: models.filter((mo) => inView.some((c) => c.model === mo)), datasets: rows, at, depth }
    }
    const datasets = [...new Set(cells.map((c) => c.dataset))].sort(byScore)
    return { models, datasets, at, depth: new Map<string, number>() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cells, def, focus, focusParts, shownKey, unfolded, scoring, splitStamp, conf])
  // Which models are columns: every one, the best TOP_N on what's on screen
  // (metric, slice, confidence, drill-down), or a hand-picked set.
  // (A folder may share a test set's name: it is never read from that set's own eval.)
  const cellAt = (mo: string, d: string) => (focus && d !== root && splitAt.get(`${mo}\u0000${d}`)) || (foldered && focus && d !== root ? undefined : at.get(`${mo}\u0000${d}`))
  const scoreAt = (mo: string, d: string) => {
    const c = cellAt(mo, d)
    const v = c ? metricValue(c.values, def.key) : null
    return v == null ? null : goodness(def, v)
  }
  const avg = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null)
  const modelStats = new Map(allModels.map((mo) => {
    const xs = datasets.map((d) => scoreAt(mo, d)).filter((x): x is number => x != null)
    const raw = datasets.map((d) => { const c = cellAt(mo, d); return c ? metricValue(c.values, def.key) : null }).filter((x): x is number => x != null)
    return [mo, { mean: avg(xs), raw: avg(raw), n: xs.length }] as const
  }))
  // "Best TOP_N on a test set": that row's best models, best first.
  const topRow = pick.mode === "top" && pick.row && datasets.includes(pick.row) ? pick.row : null
  const rowScored = topRow
    ? allModels.map((mo) => [mo, scoreAt(mo, topRow)] as const).filter((x): x is readonly [string, number] => x[1] != null).sort((a, b) => b[1] - a[1])
    : []
  const topModels = rowScored.slice(0, TOP_N).map(([mo]) => mo)
  const handPicked = pick.mode === "pick" ? allModels.filter((mo) => pick.models.includes(mo)) : []
  const models = topRow ? topModels
    : pick.mode === "pick" && handPicked.length ? handPicked
    : allModels
  // A row's sort button orders the columns by that row, best first; models
  // not scored on it keep their usual order at the end.
  const [sortRowRaw, setSortRowRaw] = useState<string | null>(() => storedString(`${storageKey}.sortrow`))
  const setSortRow = (d: string | null) => { setSortRowRaw(d); storeString(`${storageKey}.sortrow`, d) }
  const sortRow = sortRowRaw && datasets.includes(sortRowRaw) ? sortRowRaw : null
  const columns = sortRow
    ? [...models].sort((a, b) => (scoreAt(b, sortRow) ?? -1) - (scoreAt(a, sortRow) ?? -1))
    : models
  const rowValue = (mo: string) => { const c = topRow ? cellAt(mo, topRow) : null; return c ? metricValue(c.values, def.key) : null }
  const rowCount = (d: string) => allModels.filter((mo) => scoreAt(mo, d) != null).length
  // Each row's best TOP_N among the shown models (ties share a rank).
  const rankAt = new Map<string, number>()
  for (const d of datasets) {
    const scored = models.map((mo) => [mo, scoreAt(mo, d)] as const).filter((x): x is readonly [string, number] => x[1] != null)
    scored.forEach(([mo, sc]) => {
      const rank = 1 + scored.filter(([, o]) => o > sc + 1e-12).length
      if (rank <= TOP_N) rankAt.set(`${mo}\u0000${d}`, rank)
    })
  }
  if (!rawCells.length) return null

  return (
    <Frame
      title={title}
      note={focus
        ? <>latest eval per pair · <span className="num">{models.length}</span>{models.length !== allModels.length && <> of <span className="num">{allModels.length}</span></>} models · <span className="text-graphite-200">{focus}</span> and {foldered
          ? <>the <span className="num">{focusParts!.length}</span> folders its clips are in · each scored from the same eval on its own clips, at the rule and confidence the whole set uses</>
          : <>the <span className="num">{focusParts!.length}</span> datasets it was merged from · parts scored from <span className="text-graphite-200">{root}</span>’s evals on their own images</>}{sliceNote}{scoring ? <> · splitting <span className="num">{scoring}</span>…</> : null}{iouNote}{confNote}{ruleNote}{trackNote}{faNote}{extraNote}</>
        : <>latest eval per pair · <span className="num">{models.length}</span>{models.length !== allModels.length && <> of <span className="num">{allModels.length}</span></>} models · <span className="num">{datasets.length}</span> {what}{sliceNote}{slicing ? <> · slicing <span className="num">{slicing}</span>…</> : null}{iouNote}{confNote}{ruleNote}{trackNote}{faNote}{extraNote}{parts && Object.keys(parts).length > 0 && foldered
            ? <> · click a <span className="text-graphite-200">test set ▸</span> name to see its folders</>
            : <> · click a <span className="text-graphite-200">merged ▸</span> name to see its parts</>}</>}
      legend={
        <>
          {corner}
          <ModelFilter all={allModels} shown={models} pick={pick} setPick={setPick}
            onReset={() => { setPick({ mode: "all", models: [] }); setTrail([]) }}
            resettable={pick.mode !== "all" || !!pick.back || trail.length > 0} stats={modelStats} top={topModels} topRow={topRow}
            rowList={datasets.map((d) => ({ name: d, n: rowCount(d) }))} rowValue={rowValue}
            metric={def.short ?? def.label} rows={datasets.length} fmt={(x) => fmtMetric(def, x)} />
          {canSlice && (
            <>
              <label className="flex items-center gap-1.5">
                <span className="sr-only">Slice</span>
                <select value={dim ?? ""} onChange={(e) => setDim(e.target.value || null)}
                  title="Re-score every cell on one bucket of its boxes or images (nothing is re-run)"
                  className={cn("h-7 max-w-48 rounded-[3px] border bg-graphite-850 px-2 text-[12px] text-foreground", dim ? "border-fluoro" : "border-graphite-700")}>
                  <option value="">Whole test set</option>
                  {slices!.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
                </select>
              </label>
              {dim && (
                <label className="flex items-center gap-1.5">
                  <span className="sr-only">Bucket</span>
                  <select value={bucket ?? ""} onChange={(e) => setBucket(e.target.value)} disabled={!bucketOpts.length}
                    className="h-7 max-w-48 rounded-[3px] border border-fluoro bg-graphite-850 px-2 text-[12px] text-foreground disabled:opacity-50">
                    {!bucketOpts.length && <option value="">{slicing ? "loading…" : "no buckets"}</option>}
                    {bucketOpts.map((b) => <option key={b.key} value={b.key}>{b.label}</option>)}
                  </select>
                </label>
              )}
            </>
          )}
          {iouUrl && iouApplies && !(iouSkipsSlices && dim) && (
            <span className="flex items-center gap-1.5">
              <button
                onClick={() => setIouDraft(iouDraft != null ? null : 0.5)}
                aria-pressed={iouDraft != null}
                title={iouDraft != null ? "Back to each eval's own match IoU (0.5)" : (iouHint ?? "Re-score every cell with boxes matched at another IoU (from each eval's match table; nothing is re-run)")}
                className={cn("h-7 rounded-[3px] border bg-graphite-850 px-2 text-[12px]", iouDraft != null ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                {iouDraft != null ? "IoU" : "IoU 0.50 · change"}
              </button>
              {iouDraft != null && (
                <>
                  <input type="range" min={0.05} max={0.95} step={0.05} value={iouDraft} onChange={(e) => setIouDraft(Number(e.target.value))}
                    aria-label="Match IoU every cell is scored at"
                    className="h-1.5 w-28 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" />
                  <span className="num w-9 text-right text-[13px] text-foreground">{iouDraft.toFixed(2)}</span>
                </>
              )}
            </span>
          )}
          {faRateUrl && !dim && (
            <span className="flex items-center gap-1.5">
              <button
                onClick={() => {
                  if (faText != null) {
                    setFaText(null)
                    if (FAH_KEYS.has(def.key)) setM("catch_1fah")
                    return
                  }
                  setFaText(faRaw != null ? fmtRate(faRaw) : "1")
                  setM("fah_recall")
                }}
                aria-pressed={faText != null}
                title={faText != null ? "Turn off the false-alarm budget" : "Type how many false alarms an hour you can live with: each cell shows the k-of-n rule and confidence that catch the most incidents within it"}
                className={cn("h-7 rounded-[3px] border bg-graphite-850 px-2 text-[12px]", faText != null ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                {faText != null ? "False alarms/h ≤" : "Set false alarms/h"}
              </button>
              {faText != null && (
                <input value={faText} onChange={(e) => setFaText(e.target.value)} inputMode="decimal" spellCheck={false}
                  aria-label="False alarms per hour every cell's best rule must stay within" aria-invalid={parseFaRate(faText) == null}
                  title="False alarms per hour of quiet footage (0 = none; decimals allowed, e.g. 0.5)"
                  onFocus={() => { if (!FAH_KEYS.has(def.key)) setM("fah_recall") }}
                  className={cn("num h-7 w-14 rounded-[3px] border bg-graphite-850 px-1.5 text-center text-[13px] text-foreground", parseFaRate(faText) != null ? "border-graphite-700" : "border-state-err")} />
              )}
            </span>
          )}
          {trackable && ruleUrl && !dim && (
            <span className="flex items-center" role="group" aria-label="Count k of n">
              <button type="button" onClick={() => setPerTrack(false)} aria-pressed={!perTrack}
                title="Alert when k of the last n scored frames have a detection of any object"
                className={cn("h-7 rounded-l-[3px] border bg-graphite-850 px-2 text-[12px]", !perTrack ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                per frame
              </button>
              <button type="button" onClick={() => { setPerTrack(true); if (!ALERT_KEYS.has(def.key)) setM("silent_recall") }} aria-pressed={perTrack}
                title="Alert when one tracked object (NvSORT id) is detected in k of the last n frames. DeepStream runs only: trainer runs show 'untracked'"
                className={cn("-ml-px h-7 rounded-r-[3px] border bg-graphite-850 px-2 text-[12px]", perTrack ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                per tracked object
              </button>
            </span>
          )}
          {ruleUrl && !dim && (
            <span className="flex items-center gap-1.5">
              <button
                onClick={() => setRuleText(ruleText != null ? null : (ruleRaw ? ruleTag(ruleRaw) : "3/5"))}
                aria-pressed={ruleText != null}
                title={ruleText != null ? "Back to each cell's best k-of-n rule" : "Read every cell's alerts under one k-of-n rule you choose (or only cap n and let each cell find its best k), instead of the best one found for each"}
                className={cn("h-7 rounded-[3px] border bg-graphite-850 px-2 text-[12px]", ruleText != null ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                {ruleText != null ? (parseKofN(ruleText)?.k === null ? "Rule n" : "Rule k/n") : "Best k/n · set rule"}
              </button>
              {ruleText != null && (() => {
                const parsed = parseKofN(ruleText)
                const capped = parsed?.k === null
                const n = parsed?.n ?? Number(/(\d+)\s*$/.exec(ruleText)?.[1] ?? 5)
                return (
                  <>
                    <input value={ruleText} onChange={(e) => setRuleText(e.target.value)} spellCheck={false}
                      aria-label="k-of-n alert rule every cell is read under" aria-invalid={!parsed}
                      title="k/n: alert when at least k of the last n scored frames have a detection (1 ≤ k ≤ n ≤ 20). ≤n: each cell's best k of n with n up to that"
                      className={cn("num h-7 w-14 rounded-[3px] border bg-graphite-850 px-1.5 text-center text-[13px] text-foreground", parsed ? "border-graphite-700" : "border-state-err")} />
                    <button
                      onClick={() => setRuleText(capped ? `${Math.max(1, Math.ceil(n / 2))}/${n}` : `≤${n}`)}
                      aria-pressed={capped}
                      title={capped
                        ? "Back to one exact k/n for every cell"
                        : "Only cap the window at n: each cell finds the best k of n with n up to that (fewest false alarms, then most caught), at the picked confidence or at its best one"}
                      className={cn("h-7 rounded-[3px] border bg-graphite-850 px-2 text-[12px]", capped ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                      best k
                    </button>
                  </>
                )
              })()}
            </span>
          )}
          {sweepable && confApplies && (
            <span className="flex items-center gap-1.5">
              <button
                onClick={() => {
                  if (conf != null) { setConf(null); return }
                  setConf(0.5)
                }}
                aria-pressed={conf != null}
                title={FAH_KEYS.has(def.key)
                  ? (conf != null ? "Back to finding the best confidence within the false-alarm budget" : "Fix the confidence instead of finding the best one within the false-alarm budget")
                  : conf != null ? "Back to each cell at its own best-F1 confidence" : "Read precision, recall, F1 and false positives of every cell at one confidence"}
                className={cn("h-7 rounded-[3px] border bg-graphite-850 px-2 text-[12px]", conf != null ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                {conf != null ? "At confidence" : FAH_KEYS.has(def.key) ? "Best confidence · set" : "Best F1 · set confidence"}
              </button>
              {conf != null && (
                <>
                  <input type="range" min={0} max={1} step={0.01} value={conf} onChange={(e) => setConf(Number(e.target.value))}
                    aria-label="Confidence every cell is read at"
                    className="h-1.5 w-36 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" />
                  <span className="num w-9 text-right text-[13px] text-foreground">{conf.toFixed(2)}</span>
                </>
              )}
            </span>
          )}
          <label className="flex items-center gap-1.5">
            <span className="sr-only">Metric</span>
            <select value={def.key} onChange={(e) => setM(e.target.value)} title={def.hint}
              className="h-7 max-w-64 rounded-[3px] border border-graphite-700 bg-graphite-850 px-2 text-[12px] text-foreground">
              {groups(defs).map(([g, ds]) => (
                <optgroup key={g} label={g}>
                  {ds.map((d) => <option key={d.key} value={d.key}>{d.label}</option>)}
                </optgroup>
              ))}
            </select>
          </label>
          <span className="flex items-center gap-1.5">
            <span className="num">{def.better === "low" ? "worse" : "0"}</span>
            <span aria-hidden className="h-2 w-24 rounded-full" style={{ background: `linear-gradient(90deg, ${seq(0)}, ${seq(0.5)}, ${seq(1)})` }} />
            <span className="num">{def.better === "low" ? "better" : "1"}</span>
          </span>
          <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-[2px] border border-state-warn" /> stale</span>
          <span className="flex items-center gap-1.5"><span className="text-state-err">error</span> no metrics</span>
        </>
      }
    >
      <p className="-mt-1 mb-2 text-[12px] text-muted-foreground">{def.hint}{def.confKey ? " · @ = confidence it needs" : ""}{showImages ? " · click a cell for its eval or its images" : ""} · small number = rank in the row (top {TOP_N} of the shown models)</p>
      {focus && (
        <nav aria-label={foldered ? "Test set path" : "Merged dataset path"} className="mb-2 flex flex-wrap items-center gap-1 text-[12.5px]">
          <button onClick={() => setTrail([])} className="text-graphite-200 underline underline-offset-4 hover:text-foreground">All {what}</button>
          {trail.map((t, i) => (
            <Fragment key={t}>
              <span aria-hidden className="text-muted-foreground">›</span>
              {i === trail.length - 1
                ? <span className="font-medium text-foreground">{t}</span>
                : <button onClick={() => setTrail(trail.slice(0, i + 1))} className="text-graphite-200 underline underline-offset-4 hover:text-foreground">{t}</button>}
            </Fragment>
          ))}
        </nav>
      )}
      <ScrollFade>
        <table className="w-full border-separate border-spacing-[2px] text-[12px]" onMouseLeave={hover.hide}>
          <thead>
            <tr>
              <th className="sticky left-0 z-10 bg-graphite-900 pb-1 pr-3 text-right align-bottom text-[11px] font-normal text-muted-foreground">{rowHead}</th>
              {columns.map((mo) => (
                <th key={mo} scope="col" className="min-w-24 max-w-44 px-1 pb-1.5 align-bottom text-left text-[11.5px] font-normal leading-tight text-graphite-200" title={mo}>
                  <span className="line-clamp-3 break-words">{soft(mo)}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(limit && !expanded && !focus ? datasets.slice(0, limit) : datasets).map((d, ri) => (
              <tr key={d} className={cn(focus && ri === 0 && "[&>td]:pb-1.5")}>
                <th scope="row" className={cn("sticky left-0 z-10 max-w-72 truncate bg-graphite-900 pr-3 text-right font-normal text-graphite-200", focus && ri === 0 && "pb-1.5 font-semibold text-foreground", (depth.get(d) ?? 0) > 1 && "text-[11.5px] text-muted-foreground", d === topRow && "text-fluoro")} title={d === topRow ? `${d}: showing its best ${TOP_N} models` : d}>
                  <button onClick={() => setSortRow(sortRow === d ? null : d)} aria-pressed={sortRow === d}
                    title={sortRow === d ? "Back to the usual model order" : `Sort the models by ${def.short ?? def.label} on ${d}, best first`}
                    className={cn("mr-1.5 inline-flex size-5 items-center justify-center rounded-[3px] border align-middle focus-visible:outline-2 focus-visible:outline-fluoro",
                      sortRow === d ? "border-fluoro text-fluoro" : "border-graphite-700 text-muted-foreground hover:border-graphite-500 hover:text-foreground")}>
                    <ArrowDownWideNarrow className="size-3" aria-hidden />
                    <span className="sr-only">Sort models by this row</span>
                  </button>
                  {rowAction?.(d)}
                  {d === topRow && <span aria-hidden className="mr-1">★</span>}
                  {(depth.get(d) ?? 0) > 1 && <span aria-hidden className="mr-1 text-graphite-600">{"·".repeat(depth.get(d)! - 1)} ↳</span>}
                  {parts?.[d] && !(focus && (ri === 0 || foldered))
                    ? focus
                      ? <button onClick={() => toggleUnfold(d)} aria-expanded={unfolded.has(d)} title={`${d}: merged from ${parts[d].length} datasets. ${unfolded.has(d) ? "Fold them away." : "Unfold them here."}`}
                          className="max-w-full truncate underline decoration-graphite-600 underline-offset-4 hover:text-foreground hover:decoration-current focus-visible:outline-2 focus-visible:outline-fluoro">
                          {d} <span aria-hidden className="text-muted-foreground">{unfolded.has(d) ? "▾" : "▸"}</span>
                        </button>
                      : <button onClick={() => setTrail([d])} title={foldered ? `${d}: clips from ${parts[d].length} folders. Show each folder.` : `${d}: merged from ${parts[d].length} datasets. Show them.`}
                          className="max-w-full truncate underline decoration-graphite-600 underline-offset-4 hover:text-foreground hover:decoration-current focus-visible:outline-2 focus-visible:outline-fluoro">
                          {d} <span aria-hidden className="text-muted-foreground">▸</span>
                        </button>
                    : d}
                </th>
                {columns.map((mo) => {
                  const key = `${mo}\u0000${d}`
                  const c = cellAt(mo, d)
                  if (!c) return <td key={mo} className="h-8 rounded-[3px] bg-graphite-850/50" aria-label="not evaluated" />
                  if (c.values === undefined && !c.error) {
                    return <td key={mo} className="h-8 animate-pulse rounded-[3px] bg-graphite-850" aria-label="scoring" />
                  }
                  const v = metricValue(c.values, def.key)
                  const conf = def.confKey ? metricValue(c.values, def.confKey) : null
                  const sub = v != null ? def.sub?.(c.values ?? {}) : null
                  const g = v == null ? null : goodness(def, v)
                  const faded = picked && c.status !== picked
                  const broken = c.error || c.status === "error"
                  // A negatives-only part has no boxes to find: only the false-alarm
                  // metrics exist there, every other one is "no GT".
                  const noGt = v == null && !!(c.values as { negative?: boolean } | undefined)?.negative
                  const none = v == null && !!(c.values as { empty?: boolean } | undefined)?.empty
                  const untracked = v == null && ALERT_KEYS.has(def.key) && !!(c.values as { untracked?: boolean } | undefined)?.untracked
                  const unscored = v == null && !!(c.values as { unscored?: boolean } | undefined)?.unscored
                  const unloaded = v == null && !!(c.values as { unloaded?: boolean } | undefined)?.unloaded
                  // A folder with no incidents has nothing to catch: show what it costs instead.
                  const quiet = v == null && c.folder && ALERT_KEYS.has(def.key) ? folderAlarms(c.values, def.key) : null
                  const to = c.to ?? routes.detail(area, resourceKey, c.pk)
                  const rank = rankAt.get(key)
                  const cellButton = (
                      <button
                        onClick={() => { if (showImages) { hover.hide(); setMenu({ key, images: false }) } else navigate(to) }}
                        onMouseMove={(e) => { if (!menu) hover.show(e, <CellTip c={c} mo={mo} d={d} defs={defs} current={def.key} />) }}
                        aria-label={`${mo} on ${d}: ${v == null ? quiet ?? c.status : fmtMetric(def, v)}${rank ? `, #${rank} in this row` : ""}`}
                        className={cn(
                          "num relative flex h-8 w-full min-w-24 items-center justify-center gap-1 rounded-[3px] text-[11.5px] transition-opacity focus-visible:outline-2 focus-visible:outline-fluoro",
                          c.status === "stale" && "outline-2 -outline-offset-2 outline-state-warn",
                          faded && "opacity-15",
                        )}
                        style={{ background: g == null ? "var(--graphite-850)" : seq(g), color: g == null ? (broken ? "var(--state-err)" : "var(--muted-foreground)") : seqInk(g) }}
                      >
                        {v == null ? (broken ? "error" : unloaded ? "·" : unscored ? "not scored" : untracked ? "untracked" : quiet ?? (none ? "none" : noGt || (c.folder && ALERT_KEYS.has(def.key) && metricValue(c.values, "incidents") === 0) ? "no GT" : fmtMetric(def, null))) : fmtMetric(def, v)}
                        {(sub || conf != null) && <span className="text-[10px] opacity-75">{sub ?? `@${fmtConf(conf!)}`}</span>}
                        {rank && (
                          <span aria-hidden title={`#${rank} in this row`}
                            className={cn("absolute left-1 top-0.5 text-[9.5px] leading-none", rank === 1 ? "font-bold opacity-100" : "opacity-70")}>
                            {rank}
                          </span>
                        )}
                      </button>
                  )
                  if (!showImages) return <td key={mo} className="p-0">{cellButton}</td>
                  const isOpen = menu?.key === key
                  return (
                    <td key={mo} className="p-0">
                      <Popover open={isOpen} onOpenChange={(o) => { if (!o) setMenu(null) }}>
                        <PopoverAnchor asChild>{cellButton}</PopoverAnchor>
                        {isOpen && (
                          <PopoverContent align="start" className="w-80 border-graphite-700 bg-graphite-900 p-2">
                            <div className="mb-2 px-1">
                              <div className="truncate text-[12.5px] font-medium" title={mo}>{mo}</div>
                              <div className="truncate text-[11.5px] text-muted-foreground">on {d}{dimDef ? <> · <span className="text-fluoro">{dimDef.label.toLowerCase()} {bucketLabel ?? "…"}</span></> : null}</div>
                            </div>
                            <div className="flex flex-col gap-1">
                              <button onClick={() => { setMenu(null); navigate(to) }}
                                className="flex items-center gap-2 rounded-[3px] border border-graphite-700 bg-graphite-850 px-2 py-1.5 text-left text-[12.5px] hover:border-graphite-500">
                                <ArrowUpRight className="size-3.5" /> Open the eval
                              </button>
                              <button onClick={() => setMenu({ key, images: !menu!.images })} aria-expanded={menu!.images}
                                className={cn("flex items-center gap-2 rounded-[3px] border px-2 py-1.5 text-left text-[12.5px]",
                                  menu!.images ? "border-fluoro bg-graphite-800" : "border-graphite-700 bg-graphite-850 hover:border-graphite-500")}>
                                <Images className="size-3.5" /> Images &amp; labels {dimDef ? "in this cut" : "of this test set"}
                              </button>
                            </div>
                            {menu!.images && (
                              <div className="mt-2 max-h-80 overflow-y-auto border-t border-graphite-800 pt-2">
                                <CutImagesList evalPk={c.pk} dim={dim} bucket={bucket} part={c.split ? d : undefined} onOpen={() => setMenu(null)} />
                              </div>
                            )}
                          </PopoverContent>
                        )}
                      </Popover>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollFade>
      {limit && !focus && datasets.length > limit && (
        <FoldButton open={expanded} onToggle={() => setExpanded((e) => !e)} more={`Show all ${datasets.length} ${what}`} less={`Show the top ${limit}`} />
      )}
    </Frame>
  )
}

const TOP_N = 5

/** ``back``: the best-TOP_N or hand-picked set "select all" replaced, so unticking it again restores that set. */
type ModelPick = { mode: "all" | "top" | "pick"; models: string[]; row?: string; back?: ModelPick }

/** The matrix's column filter: every model, the best TOP_N on one test set (a row), or a hand-picked set. */
function ModelFilter({ all, shown, pick, setPick, onReset, resettable, stats, top, topRow, rowList, rowValue, metric, rows, fmt }: {
  all: string[]; shown: string[]; pick: ModelPick; setPick: (p: ModelPick) => void
  /** Back to the default view: every model, every test set (no merged-dataset drill-down). */
  onReset: () => void; resettable: boolean
  stats: Map<string, { mean: number | null; raw: number | null; n: number }>; top: string[]
  /** The row the best TOP_N are taken from, when that mode is on and the row is in view. */
  topRow: string | null
  rowList: { name: string; n: number }[]
  rowValue: (mo: string) => number | null
  metric: string; rows: number
  fmt: (x: number | null) => string
}) {
  const [open, setOpen] = useState(false)
  const label = topRow ? `Best ${TOP_N} on ${topRow}` : shown.length === all.length ? `All ${all.length} models` : `${shown.length} of ${all.length} models`
  const shownSet = new Set(shown)
  const toggle = (mo: string) => {
    const next = shownSet.has(mo) ? shown.filter((x) => x !== mo) : [...shown, mo]
    setPick(next.length === all.length || !next.length ? { mode: "all", models: [] } : { mode: "pick", models: next })
  }
  const allShown = shown.length === all.length
  // The set "select all" would go back to: the one it replaced, else the current best TOP_N / pick.
  const back = pick.mode === "all" ? pick.back : { mode: pick.mode, models: pick.models, row: pick.row }
  const backLabel = back?.mode === "top" ? `best ${TOP_N} on ${back.row}` : back ? `the ${back.models.length} picked` : null
  const toggleAll = () => {
    if (!allShown) setPick({ mode: "all", models: [], back })
    else if (pick.mode === "all" && pick.back) setPick(pick.back)
  }
  const item = (active: boolean) => cn("flex w-full items-center gap-2 rounded-[3px] px-2 py-1 text-left text-[12.5px]", active ? "bg-graphite-800 text-foreground" : "text-graphite-200 hover:bg-graphite-850")
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverAnchor asChild>
        <button onClick={() => setOpen((o) => !o)} aria-expanded={open} aria-haspopup="dialog" title={label}
          className={cn("flex h-7 max-w-72 items-center gap-1 rounded-[3px] border bg-graphite-850 px-2 text-[12px] text-foreground", pick.mode === "all" ? "border-graphite-700 hover:border-graphite-500" : "border-fluoro")}>
          <span className="truncate">{label}</span> <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" />
        </button>
      </PopoverAnchor>
      <PopoverContent align="start" className="w-[min(34rem,calc(100vw-2rem))] border-graphite-700 bg-graphite-900 p-1.5">
        <button onClick={() => { setPick({ mode: "all", models: [] }); setOpen(false) }} className={cn(item(pick.mode === "all"), "py-1.5")}>All models</button>
        <div className="mx-1 my-1.5 border-t border-graphite-800" />
        <div className="flex items-baseline justify-between px-2 pb-1 text-[11px] text-muted-foreground">
          <span>Best {TOP_N} on a test set, by {metric}</span><span>models scored</span>
        </div>
        <div className="max-h-56 overflow-y-auto">
          {rowList.map((r) => (
            <button key={r.name} disabled={!r.n} onClick={() => { setPick({ mode: "top", models: [], row: r.name }); setOpen(false) }}
              className={cn(item(r.name === topRow), "disabled:cursor-default disabled:opacity-40 disabled:hover:bg-transparent")}>
              <span className="min-w-0 flex-1 truncate" title={r.name}>{r.name === topRow && "★ "}{r.name}</span>
              <span className="num shrink-0 text-[11px] text-muted-foreground">{r.n}</span>
            </button>
          ))}
        </div>
        <div className="mx-1 my-1.5 border-t border-graphite-800" />
        <div className="flex items-baseline justify-between px-2 pb-1 text-[11px] text-muted-foreground">
          <span>Pick models</span><span>{topRow ? `${metric} on ${topRow}` : `mean ${metric} · rows`}</span>
        </div>
        <div className="flex items-center gap-2 px-2 pb-1">
          <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2 rounded-[3px] py-1 text-[12.5px] text-graphite-200 hover:text-foreground"
            title={allShown && pick.mode === "all" && pick.back ? `Untick to go back to ${backLabel}` : allShown ? "Every model is shown" : "Show every model"}>
            <Checkbox checked={allShown ? true : shown.length ? "indeterminate" : false} onCheckedChange={toggleAll}
              disabled={allShown && !(pick.mode === "all" && pick.back)} aria-label="Select all models" />
            <span className="truncate">
              {allShown ? `All ${all.length} selected` : `Select all ${all.length}`}
              {allShown && pick.mode === "all" && pick.back && <span className="text-muted-foreground"> · untick for {backLabel}</span>}
            </span>
          </label>
          <button onClick={() => { onReset(); setOpen(false) }} disabled={!resettable}
            title="Back to the default: all models, all test sets"
            className="shrink-0 rounded-[3px] border border-graphite-700 px-2 py-0.5 text-[11.5px] text-graphite-200 hover:border-graphite-500 hover:text-foreground disabled:cursor-default disabled:opacity-40 disabled:hover:border-graphite-700">
            Clear
          </button>
        </div>
        <div className="max-h-72 overflow-y-auto">
          {all.map((mo) => {
            const st = stats.get(mo)
            return (
              <label key={mo} className="flex cursor-pointer items-center gap-2 rounded-[3px] px-2 py-1 text-[12.5px] hover:bg-graphite-850">
                <Checkbox checked={shownSet.has(mo)} onCheckedChange={() => toggle(mo)} />
                <span className="min-w-0 flex-1 truncate" title={mo}>{mo}</span>
                {top.includes(mo) && <span className="num text-[10.5px] text-fluoro">#{top.indexOf(mo) + 1}</span>}
                <span className="num shrink-0 whitespace-nowrap text-right text-[11px] text-muted-foreground">
                  {topRow ? fmt(rowValue(mo)) : <>{st?.raw != null ? fmt(st.raw) : "—"} · {st?.n ?? 0}/{rows}</>}
                </span>
              </label>
            )
          })}
        </div>
      </PopoverContent>
    </Popover>
  )
}

type NegPoint = { conf: number; fppi: number; fa_images: number }

/** A negatives-only part's false alarms at the confidence ``def`` is read at on the merged dataset. */
function negPoint(values: MetricValues | undefined, def: MetricDef): NegPoint | null {
  const v = values as { negative?: boolean; neg?: Record<string, NegPoint> } | undefined
  if (!v?.negative || !v.neg) return null
  return v.neg[def.confKey ? def.confKey.replace(/_conf$/, "") : "op"] ?? null
}

/** Alert metrics re-read at a confidence from ``alert_by_conf``, not from the frame sweep. */
const ALERT_TIP_KEYS = new Set(["silent_recall", "silent_latency", "catch_1fah"])

/** What a cell read under a picked k-of-n rule is: the rule, the confidence used, the counts behind it. */
function RuleTip({ v, silent }: { v: MetricValues; silent?: boolean }) {
  if (typeof v.rule_error === "string") return <div className="mt-0.5 text-state-warn">{v.rule_error}</div>
  type At = { k: number; n: number; conf: number; caught: number; false_alarms: number; alerts: number; false_alert_s: number }
  const e = (silent ? v.rule_silent_at : v.rule_at) as At | undefined
  const want = metricValue(v, "rule_want")
  const maxN = metricValue(v, "rule_max_n")
  if (!e) return <div className="mt-0.5 text-state-warn">{silent ? (maxN != null ? `Every rule with n ≤ ${maxN} raises a false alarm at every swept confidence.` : "This rule raises a false alarm at every swept confidence.") : "No swept confidence to read this rule at."}</div>
  const incidents = metricValue(v, "incidents")
  return (
    <div className="mt-0.5 text-muted-foreground">
      {maxN != null && <>Rule <span className="num text-foreground">{e.k}/{e.n}</span> (best with n ≤ <span className="num">{maxN}</span>) at </>}
      {maxN != null ? "confidence" : "At confidence"} <span className="num text-foreground">{fmtConf(e.conf)}</span>, {silent
        ? <>the swept step where {maxN != null ? "a rule" : "this rule"} raises no false alarm and catches the most</>
        : v.rule_any ? <>the swept step where it raises the fewest false alarms, then catches the most</>
        : <>the swept step nearest {v.rule_own ? "the run's own threshold " : ""}<span className="num text-foreground">{want != null ? fmtConf(want) : "?"}</span></>}:{" "}
      {incidents != null && <><span className="num text-foreground">{e.caught}</span> of <span className="num text-foreground">{incidents}</span> incidents caught · </>}
      <span className="num text-foreground">{e.alerts}</span> alerts, <span className="num text-foreground">{e.false_alarms}</span> false ({e.false_alert_s.toFixed(1)} s alerting on nothing).
    </div>
  )
}

/** What a cell read under a false-alarm budget is: the rule and confidence found, the counts behind it. */
function FaRateTip({ v }: { v: MetricValues }) {
  if (typeof v.fah_error === "string") return <div className="mt-0.5 text-state-warn">{v.fah_error}</div>
  if (v.fah_none) return <div className="mt-0.5 text-state-warn">{v.fah_pin_rule || v.fah_pin_conf != null ? "Nothing left to choose with the picked rule / confidence stays within that rate." : "Every k of n at every confidence raises more false alarms than that."}</div>
  const b = v.fah_rule as { k: number; n: number; conf: number; caught: number; false_alarms: number; alerts: number; per_hour: number; median_latency: number | null; over?: boolean } | null
  if (!b) return null
  const incidents = metricValue(v, "incidents")
  const pin = v.fah_pin_rule as KofN | null
  const pinRule = pin?.k != null, pinConf = v.fah_pin_conf != null
  return (
    <div className="mt-0.5 text-muted-foreground">
      {b.over && <div className="text-state-warn">Over the budget: the picked rule at the picked confidence raises more false alarms than that.</div>}
      Rule <span className="num text-foreground">{b.k}/{b.n}</span> ({pinRule ? "picked" : pin ? `best with n ≤ ${pin.n}` : "best"}) at confidence <span className="num text-foreground">{fmtConf(b.conf)}</span> ({pinConf ? `picked ${fmtConf(v.fah_pin_conf as number)}, nearest step` : "best"}):{" "}
      {incidents != null && <><span className="num text-foreground">{b.caught}</span> of <span className="num text-foreground">{incidents}</span> incidents caught · </>}
      <span className="num text-foreground">{b.false_alarms}</span> false alarms (<span className="num text-foreground">{b.per_hour}</span>/h) of <span className="num text-foreground">{b.alerts}</span> alerts
      {b.median_latency != null && <> · detects in <span className="num text-foreground">{b.median_latency}</span> s (median)</>}.
    </div>
  )
}

type AlertCounts = { k: number; n: number; conf: number; caught?: number; alerts?: number; false_alarms?: number; per_hour?: number | null }

/** The rule an alert metric is read under, with what it did on this cell's clips. */
function alertCounts(v: MetricValues | undefined, key: string): AlertCounts | null {
  const field = FAH_KEYS.has(key) ? "fah_rule" : RULE_SILENT_KEYS.has(key) ? "rule_silent_at" : RULE_KEYS.has(key) ? "rule_at"
    : key === "rule_fa5" || key === "rule_fa10" ? `${key}_at` : key === "silent_latency" || key === "silent_recall" ? "silent_rule" : `${key}_rule`
  return (v?.[field] as AlertCounts | null | undefined) ?? null
}

/** "12 FA" for a folder with no incidents: the false alarms it raises under the picked metric's rule. */
function folderAlarms(v: MetricValues | undefined, key: string): string | null {
  if (metricValue(v, "incidents") !== 0) return null
  const r = alertCounts(v, key)
  return r?.false_alarms != null ? `${r.false_alarms} FA` : null
}

/** What one folder of a video test set is, and what the whole set's rule did on its clips. */
function FolderTip({ c, current }: { c: MatrixCell; current: string }) {
  const r = ALERT_KEYS.has(current) ? alertCounts(c.values, current) : null
  const incidents = metricValue(c.values, "incidents")
  const errors = (c.values as { errors?: string[] } | undefined)?.errors ?? []
  return (
    <div className="mt-0.5 text-muted-foreground">
      The <span className="num text-foreground">{metricValue(c.values, "clips") ?? "?"}</span> clips of <span className="text-foreground">{c.split}</span> in this folder, from the same eval. Nothing re-run.
      {r?.false_alarms != null && (
        <> At the whole set’s <span className="num text-foreground">{r.k}/{r.n} @{fmtConf(r.conf)}</span>:{" "}
          {incidents ? <><span className="num text-foreground">{r.caught}</span> of <span className="num text-foreground">{incidents}</span> incidents caught, </> : <>no incidents to catch, </>}
          <span className="num text-foreground">{r.false_alarms}</span> false alarms{r.per_hour != null && <> (<span className="num text-foreground">{r.per_hour}</span>/h)</>}.</>
      )}
      {errors.map((e) => <div key={e} className="text-state-warn">{e}</div>)}
    </div>
  )
}

function CellTip({ c, mo, d, defs, current }: { c: MatrixCell; mo: string; d: string; defs: MetricDef[]; current: string }) {
  return (
    <div className="flex max-w-80 flex-col gap-0.5">
      <div className="font-medium">{mo}</div>
      <div className="text-muted-foreground">on {d}</div>
      {c.slice && (
        <div className="mt-0.5 text-muted-foreground">
          Only <span className="text-foreground">{c.slice.label.toLowerCase()} {c.slice.bucket}</span> ({c.slice.unit})
          {c.slice.scope === "box"
            ? <>: <span className="num">{metricValue(c.values, "boxes") ?? 0}</span> boxes, and the predictions on them or of that size (COCO-style area range).</>
            : <>: <span className="num">{metricValue(c.values, "images") ?? 0}</span> images.</>}
          {c.slice.note && <> {c.slice.note}.</>}
        </div>
      )}
      {c.folder ? <FolderTip c={c} current={current} /> : c.split && <div className="mt-0.5 text-muted-foreground">Scored from its <span className="text-foreground">{c.split}</span> eval, on this part’s <span className="num">{metricValue(c.values, "images") ?? "?"}</span> images. Nothing re-run.</div>}
      {(c.values as { no_table?: boolean } | undefined)?.no_table && (
        <div className="mt-0.5 text-state-warn">This eval kept no match table, so it can’t be re-scored at another IoU.</div>
      )}
      {FAH_KEYS.has(current) ? <FaRateTip v={c.values ?? {}} /> : RULE_KEYS.has(current) || RULE_SILENT_KEYS.has(current) ? <RuleTip v={c.values ?? {}} silent={RULE_SILENT_KEYS.has(current)} /> : metricValue(c.values, "at_conf") != null && ALERT_TIP_KEYS.has(current) ? (
        (c.values as { alert_conf_missing?: boolean }).alert_conf_missing
          ? <div className="mt-0.5 text-state-warn">The best rule at each confidence is still being worked out for this run (metrics worker); it fills in by itself.</div>
          : <div className="mt-0.5 text-muted-foreground">
              Best rule with its confidence fixed at <span className="num text-foreground">{fmtConf(metricValue(c.values, "alert_conf")!)}</span>, the swept step nearest <span className="num text-foreground">{fmtConf(metricValue(c.values, "at_conf")!)}</span>.
            </div>
      ) : metricValue(c.values, "at_conf") != null && (
        (c.values as { no_sweep?: boolean }).no_sweep
          ? <div className="mt-0.5 text-state-warn">This eval stored no confidence histogram, so it can’t be read at another confidence.</div>
          : metricValue(c.values, "below_floor") != null
          ? <div className="mt-0.5 text-state-warn">This eval stored no predictions below <span className="num">{fmtConf(metricValue(c.values, "below_floor")!)}</span>, so nothing to read at <span className="num">{fmtConf(metricValue(c.values, "at_conf")!)}</span>.</div>
          : <div className="mt-0.5 text-muted-foreground">
              At <span className="num text-foreground">{fmtConf(metricValue(c.values, "at_conf")!)}</span>:{" "}
              {!(c.values as { negative?: boolean }).negative && <><span className="num text-foreground">{metricValue(c.values, "tp_count")}</span> found · <span className="num text-foreground">{metricValue(c.values, "fn_count")}</span> missed · </>}
              <span className="num text-foreground">{metricValue(c.values, "fp_count")}</span> false positives
            </div>
      )}
      {(c.values as { negative?: boolean } | undefined)?.negative && !(c.folder && ALERT_KEYS.has(current)) && (() => {
        const def = defs.find((x) => x.key === current)
        const n = def && metricValue(c.values, "at_conf") == null ? negPoint(c.values, def) : null
        return (
          <div className="text-muted-foreground">
            Negatives only (no boxes to find), so {def?.short ?? def?.label ?? "this metric"} doesn’t apply. Pick “False positives / image” or “Images with a false alarm” to compare these rows.
            {n && <> At the confidence it uses on {c.split ?? "the merged set"} (<span className="num text-foreground">{fmtConf(n.conf)}</span>): <span className="num text-foreground">{n.fppi.toFixed(2)}</span> false positives per image, <span className="num text-foreground">{(n.fa_images * 100).toFixed(1)}%</span> of images with a false alarm.</>}
          </div>
        )
      })()}
      {c.error && <div className="text-state-err">{c.error}</div>}
      <div className="mt-1 grid grid-cols-[auto_auto] gap-x-3">
        {defs.map((def) => {
          const v = metricValue(c.values, def.key)
          if (v == null && !def.missing) return null
          const conf = def.confKey ? metricValue(c.values, def.confKey) : null
          const sub = v != null ? def.sub?.(c.values ?? {}) : null
          return (
            <Fragment key={def.key}>
              <span className={cn("text-muted-foreground", def.key === current && "text-foreground")}>{def.short ?? def.label}</span>
              <span className={cn("num", def.key === current && "font-semibold")}>
                {fmtMetric(def, v)}
                {sub ? <span className="text-muted-foreground"> · {sub}</span> : conf != null && v != null ? <span className="text-muted-foreground"> @{fmtConf(conf)}</span> : null}
              </span>
            </Fragment>
          )
        })}
      </div>
      <div className="mt-1 flex items-center gap-2"><StatusBadge status={c.status} />{c.runs > 1 && <span className="text-muted-foreground">{c.runs} evals, showing latest</span>}</div>
    </div>
  )
}

const STAGE_LABEL: Record<string, string> = { dev: "Dev", staging: "Staging", production: "Production", archived: "Archived" }

type StageLane = Extract<SummaryView, { type: "model_stages" }>["lanes"][number]

/** Models a stage shows before it is opened. */
const LANE_ROWS = 4

/** The registry as a promotion line: dev → staging → production, archived aside. */
function ModelStages({ lanes, area, resourceKey }: { lanes: StageLane[]; area: string; resourceKey: string }) {
  return (
    <Frame title="Promotion line" note="where each model sits in the registry">
      <div className="grid grid-cols-1 items-start gap-2 md:grid-cols-4">
        {lanes.map((l) => <Lane key={l.stage} lane={l} area={area} resourceKey={resourceKey} />)}
      </div>
    </Frame>
  )
}

/** One stage. A long one shows its first few models; its header or footer opens the rest. */
function Lane({ lane: l, area, resourceKey }: { lane: StageLane; area: string; resourceKey: string }) {
  const [open, setOpen] = useState(false)
  const folds = l.models.length > LANE_ROWS
  const label = STAGE_LABEL[l.stage] ?? l.stage
  const toggle = () => setOpen((o) => !o)
  const head = (
    <>
      <span className="flex items-center gap-1.5 label text-[12.5px] font-bold uppercase tracking-[0.05em]">
        <span className="size-2 rounded-full" style={{ background: statusFill(l.stage) }} />
        {label}
      </span>
      <span className="num ml-auto text-[11.5px] text-muted-foreground">{l.models.length}</span>
    </>
  )
  return (
    <div className={cn("flex min-h-28 min-w-0 flex-col gap-1.5 rounded-md p-2", l.stage === "production" ? "bg-graphite-800" : "bg-graphite-850/60")}>
      {folds ? (
        <button type="button" onClick={toggle} aria-expanded={open} title={open ? `Fold ${label}` : `Show all ${l.models.length} models in ${label}`}
          className="flex w-full items-center gap-1.5 rounded-[4px] px-1 py-0.5 text-left hover:bg-graphite-950/40 focus-visible:outline-2 focus-visible:outline-fluoro">
          {head}
          <ChevronDown aria-hidden className={cn("size-3.5 text-muted-foreground transition-transform", open && "rotate-180")} />
        </button>
      ) : <div className="flex items-center gap-1.5 px-1 py-0.5">{head}</div>}
      {l.models.length === 0 && <p className="px-1 text-[12px] text-muted-foreground">No models here.</p>}
      {(open ? l.models : l.models.slice(0, LANE_ROWS)).map((mo) => (
        <Link key={mo.pk} to={routes.detail(area, resourceKey, mo.pk)}
          className="flex flex-col gap-1 rounded-[4px] bg-graphite-900 px-2.5 py-2 hover:bg-graphite-950 focus-visible:outline-2 focus-visible:outline-fluoro">
          <span className="truncate text-[13px] font-medium" title={mo.label}>{mo.label}</span>
          <span className="flex items-center gap-2 text-[11.5px] text-muted-foreground">
            <span>{mo.arch}</span>
            <span className="ml-auto num text-graphite-200">{mo.map50 != null ? mo.map50.toFixed(3) : "—"}</span>
          </span>
          <span aria-hidden className="h-1 rounded-full bg-graphite-800">
            <span className="block h-full rounded-full bg-fluoro" style={{ width: `${(mo.map50 ?? 0) * 100}%` }} />
          </span>
        </Link>
      ))}
      {folds && <FoldButton open={open} onToggle={toggle} more={`Show all ${l.models.length}`} less="Show fewer" className="mt-0.5 self-start px-1" />}
    </div>
  )
}

/** Runs the timeline shows before it is opened. */
const TIMELINE_ROWS = 8

/** Recent runs on one time axis: waiting (created→started) thin, training (started→finished) thick. */
function RunTimeline({ runs: allRuns, area, resourceKey, picked }: { runs: Extract<SummaryView, { type: "run_timeline" }>["runs"]; area: string; resourceKey: string; picked: string | null }) {
  const hover = useHover()
  const [all, setAll] = useState(false)
  if (!allRuns.length) return null
  // A status pick shows every run, so none of its matches stay folded away.
  const folds = allRuns.length > TIMELINE_ROWS && !picked
  const runs = folds && !all ? allRuns.slice(0, TIMELINE_ROWS) : allRuns
  const now = Date.now()
  const t = (s: string | null) => (s ? new Date(s).getTime() : null)
  const start = Math.min(...runs.map((r) => t(r.created_at)!))
  const end = Math.max(now, ...runs.map((r) => t(r.finished_at) ?? now))
  const span = Math.max(1, end - start)
  const x = (v: number) => ((v - start) / span) * 100
  const ticks = 5
  return (
    <Frame title="Run timeline" note={<>last <span className="num">{runs.length}</span> runs · thin = waiting, thick = training</>}>
      <div className="grid grid-cols-[minmax(0,14rem)_minmax(0,1fr)] gap-x-3" onMouseLeave={hover.hide}>
        {runs.map((r) => {
          const c = t(r.created_at)!, s = t(r.started_at), f = t(r.finished_at) ?? (["running", "cropping", "awaiting_review", "paused", "queued"].includes(r.status) ? now : s)
          const dim = picked && r.status !== picked
          return (
            <div key={r.pk} className={cn("contents", dim && "[&>*]:opacity-25")}>
              <Link to={routes.detail(area, resourceKey, r.pk)} className="truncate py-1 text-right text-[12.5px] text-graphite-200 hover:text-foreground" title={r.label}>{r.label}</Link>
              <div
                className="relative h-7"
                onMouseMove={(e) => hover.show(e, (
                  <div>
                    <div className="font-medium">{r.label}</div>
                    <div className="mt-1"><StatusBadge status={r.status} /></div>
                    <div className="num mt-1 text-muted-foreground">queued {ago(r.created_at)} · trained {duration(r.started_at, r.finished_at)}</div>
                  </div>
                ))}
              >
                <div className="absolute inset-x-0 top-1/2 h-px bg-graphite-850" />
                {s && <div className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-graphite-600" style={{ left: `${x(c)}%`, width: `${Math.max(0.3, x(s) - x(c))}%` }} />}
                {s && f && (
                  <div className={cn("absolute top-1/2 h-3.5 -translate-y-1/2 rounded-[3px]", r.status === "running" && "pulse-run")}
                    style={{ left: `${x(s)}%`, width: `${Math.max(0.6, x(f) - x(s))}%`, background: statusFill(r.status) }} />
                )}
                {!s && <div className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-graphite-900" style={{ left: `${x(c)}%`, background: statusFill(r.status) }} />}
              </div>
            </div>
          )
        })}
        <div />
        <div className="num relative mt-1 h-4 text-[10.5px] text-muted-foreground">
          {Array.from({ length: ticks }).map((_, i) => {
            const v = start + (span * i) / (ticks - 1)
            return (
              <span key={i} className={cn("absolute", i === 0 ? "left-0" : i === ticks - 1 ? "right-0" : "-translate-x-1/2")} style={i > 0 && i < ticks - 1 ? { left: `${(i / (ticks - 1)) * 100}%` } : undefined}>
                {i === ticks - 1 ? "now" : new Date(v).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}
              </span>
            )
          })}
        </div>
      </div>
      {folds && <FoldButton open={all} onToggle={() => setAll((a) => !a)} more={`Show all ${allRuns.length} runs`} less={`Show the last ${TIMELINE_ROWS}`} />}
    </Frame>
  )
}

/** Datasets as bars of image count; labelled ones in the vest colour. */
function DatasetSizes({ datasets, area, resourceKey, picked }: { datasets: Extract<SummaryView, { type: "dataset_sizes" }>["datasets"]; area: string; resourceKey: string; picked: string | null }) {
  const hover = useHover()
  const [all, setAll] = useState(false)
  if (!datasets.length) return null
  const max = Math.max(1, ...datasets.map((d) => d.images ?? 0))
  const shown = all ? datasets : datasets.slice(0, 14)
  const totalImages = datasets.reduce((a, d) => a + (d.images ?? 0), 0)
  return (
    <Frame
      title="Datasets by size"
      note={<><span className="num">{totalImages.toLocaleString()}</span> images across <span className="num">{datasets.length}</span> datasets</>}
      legend={<><span className="flex items-center gap-1.5"><span className="h-2 w-3 rounded-[2px] bg-chart-1" /> labelled</span><span className="flex items-center gap-1.5"><span className="h-2 w-3 rounded-[2px] bg-graphite-600" /> no labels</span></>}
    >
      <ul className="flex flex-col gap-1" onMouseLeave={hover.hide}>
        {shown.map((d) => {
          const dim = picked && d.dup_status !== picked
          return (
            <li key={d.pk} className={cn(dim && "opacity-25")}>
              <Link to={routes.detail(area, resourceKey, d.pk)}
                onMouseMove={(e) => hover.show(e, (
                  <div>
                    <div className="font-medium">{d.label}</div>
                    <div className="num mt-0.5">{d.images?.toLocaleString() ?? "—"} images</div>
                    <div className="mt-1 flex items-center gap-2"><StatusBadge status={d.dup_status} /> {d.has_labels ? "labelled" : "no labels"}</div>
                  </div>
                ))}
                className="grid grid-cols-[minmax(0,15rem)_minmax(0,1fr)_4.5rem] items-center gap-3 rounded-sm px-1 py-0.5 hover:bg-graphite-850">
                <span className="truncate text-right text-[12.5px] text-graphite-200" title={d.label}>{d.label}</span>
                <span aria-hidden className="h-3.5">
                  <span className="block h-full max-w-full rounded-r-[4px]" style={{ width: `${((d.images ?? 0) / max) * 100}%`, background: d.has_labels ? "var(--chart-1)" : "var(--graphite-600)" }} />
                </span>
                <span className="num text-right text-[12px]">{d.images != null ? d.images.toLocaleString() : "—"}</span>
              </Link>
            </li>
          )
        })}
      </ul>
      {datasets.length > 14 && (
        <FoldButton open={all} onToggle={() => setAll((a) => !a)} more={`Show all ${datasets.length}`} less="Show the 14 largest" />
      )}
    </Frame>
  )
}

const KIND_LABEL: Record<string, string> = { train: "training", eval: "eval", pipeline_eval: "pipeline eval" }

function gb(mb: number | null) {
  return mb ? `${Math.round(mb / 1024)} GB` : null
}

/** Waiting jobs the pool shows before "Show next". */
const QUEUE_ROWS = 5

/**
 * The GPU pool: every GPU Chackalica can train on (this box and the build
 * nodes), what each is running now, and what waits for the next free one.
 */
function GpuPool({ view, area, resourceKey }: { view: Extract<SummaryView, { type: "gpu_pool" }>; area: string; resourceKey: string }) {
  const [allQueue, setAllQueue] = useState(false)
  const queue = allQueue ? view.queue : view.queue.slice(0, QUEUE_ROWS)
  const free = view.slots.filter((s) => s.usable && !s.external_busy && !s.job).length
  return (
    <Frame
      title="GPU pool"
      note={<>
        <span className="num">{free}</span> of <span className="num">{view.slots.length}</span> GPUs free
        {" · "}<span className="num">{view.waiting}</span> waiting
        {view.paused && <span className="ml-2 font-semibold text-state-warn">dispatching paused</span>}
      </>}
    >
      <ul className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
        {view.slots.map((slot) => <GpuSlotCard key={slot.key} slot={slot} area={area} resourceKey={resourceKey} />)}
      </ul>
      {view.queue.length > 0 && (
        <div className="mt-3">
          <div className="label mb-1 text-[12px] font-bold uppercase tracking-[0.05em] text-muted-foreground">Next up</div>
          <ol className="flex flex-col gap-0.5">
            {queue.map((job) => (
              <li key={job.id}>
                <Link to={routes.detail(area, resourceKey, job.id)}
                  className="grid grid-cols-[2rem_minmax(0,1fr)_auto] items-baseline gap-3 rounded-sm px-1 py-0.5 hover:bg-graphite-850">
                  <span className="num text-right text-[12px] text-muted-foreground">{job.position}</span>
                  <span className="truncate text-[12.5px] text-graphite-200" title={job.label}>
                    {job.label}
                    <span className="ml-2 text-muted-foreground">{KIND_LABEL[job.kind] ?? job.kind}{job.resets ? ` · resuming (${job.resets}×)` : ""}</span>
                  </span>
                  <span className="text-[12px] text-muted-foreground">
                    {job.pin ? `waits for ${job.pin}` : job.min_vram_gb ? `≥${job.min_vram_gb} GB` : "any GPU"}
                    {job.priority ? <span className="num ml-2">p{job.priority}</span> : null}
                  </span>
                </Link>
              </li>
            ))}
          </ol>
          {view.queue.length > QUEUE_ROWS && (
            <FoldButton open={allQueue} onToggle={() => setAllQueue((a) => !a)} more={`Show the next ${view.queue.length}`} less={`Show the next ${QUEUE_ROWS}`} />
          )}
          {allQueue && view.waiting > view.queue.length && (
            <div className="mt-1 text-[12px] text-muted-foreground">and {view.waiting - view.queue.length} more</div>
          )}
        </div>
      )}
    </Frame>
  )
}

function GpuSlotCard({ slot, area, resourceKey }: { slot: GpuSlot; area: string; resourceKey: string }) {
  const job: GpuPoolJob | null = slot.job
  const state = job ? "running" : !slot.usable ? "offline" : slot.external_busy ? "busy" : "free"
  return (
    <li className={cn("rounded-md border border-graphite-800 bg-graphite-950/40 px-3 py-2", !slot.usable && "opacity-70")}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="truncate text-[13.5px] font-semibold" title={slot.name}>{slot.name}</span>
        <StatusBadge status={state} />
      </div>
      <div className="mt-0.5 text-[12px] text-muted-foreground">
        {[slot.gpu_name, gb(slot.vram_mb)].filter(Boolean).join(" · ") || "GPU unknown"}
      </div>
      <div className="mt-1.5 min-h-[1.25rem] text-[12.5px]">
        {job ? (
          <Link to={routes.detail(area, resourceKey, job.id)} className="block truncate text-graphite-200 hover:text-foreground" title={job.label}>
            {job.label}
            <span className="ml-2 text-muted-foreground">
              {KIND_LABEL[job.kind] ?? job.kind} · {duration(job.started_at)}{job.resets ? ` · resumed ${job.resets}×` : ""}
            </span>
          </Link>
        ) : !slot.usable ? (
          <span className="block truncate text-muted-foreground" title={slot.reason}>{slot.reason}</span>
        ) : (
          <span className="text-muted-foreground">{slot.external_busy ? "running something started by hand" : "idle"}</span>
        )}
      </div>
    </li>
  )
}
