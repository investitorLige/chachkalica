import { useEffect, useMemo, useRef, useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { ArrowUpRight, Play } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { consoleRouteForClassic, useNav } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { HoverLayer, useHover } from "@/components/visual/Hover"
import { niceMax, Plot } from "./Plot"
import { SectionBar } from "./SectionBar"
import {
  clock, hours, pctf, rate, resolveColor, ruleQuery, secs, seriesColor, veaGet, withSection, type ClipTimeline,
  type BestHit, type BestRules, type Clip, type Compare, type FrameBoxes, type Report, type Rule, type Track, type VeaContext,
} from "./veaApi"

/** 1st, 2nd, 3rd, 4th … 11th, 12th, 13th, 21st. */
function ordinal(n: number) {
  const t = n % 100
  return t >= 11 && t <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th"
}

const PANEL = "rounded-md border border-graphite-800 bg-graphite-900"

/**
 * Alerts & false alarms for one video eval, drawn natively. The page is a
 * shell over the classic admin's JSON endpoints: every number is
 * videos.services.video_analytics, re-asked as the rule changes. The rule
 * lives in the query string, so a view of the page is a link.
 */
export function VideoEvalAnalytics() {
  const { pk = "" } = useParams()
  const ctx = useQuery({
    queryKey: ["vea-context", pk],
    queryFn: () => api.get<VeaContext>(`/api/videos/evals/${pk}/analytics`),
    staleTime: 60_000,
  })
  if (ctx.error) return <ErrorPanel message={(ctx.error as Error).message} />
  if (!ctx.data) return <TableSkeleton />
  return (
    <HoverLayer>
      <Page ctx={ctx.data} />
    </HoverLayer>
  )
}

function ruleFromParams(p: URLSearchParams, ctx: VeaContext): Rule {
  const f = (k: string, d: number) => { const v = parseFloat(p.get(k) ?? ""); return Number.isFinite(v) ? v : d }
  const gt = p.has("gt") ? p.get("gt")! : (ctx.gt_choices[0]?.value ?? "")
  return {
    conf: f("conf", ctx.score_threshold),
    k: ctx.single_frame ? 1 : Math.max(1, Math.round(f("k", 1))),
    n: ctx.single_frame ? 1 : Math.max(1, Math.round(f("n", 1))),
    gap: f("gap", 0),
    min_area: f("min_area", 0),
    classes: p.has("classes") ? p.get("classes")!.split(",").filter(Boolean) : null,
    per_track: ctx.backend === "deepstream" && !ctx.single_frame && p.get("count") === "tracks",
    // A name no longer offered falls back to none.
    gt: ctx.gt_choices.some((c) => c.value === gt) ? gt : "",
  }
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value)
  useEffect(() => { const h = setTimeout(() => setV(value), ms); return () => clearTimeout(h) }, [value, ms])
  return v
}

function Page({ ctx }: { ctx: VeaContext }) {
  const { data: areas } = useNav()
  const [params, setParams] = useSearchParams()
  const [draft, setDraft] = useState<Rule>(() => ruleFromParams(params, ctx))
  const rule = useDebounced(draft, 180)
  const clip = params.get("clip") ? Number(params.get("clip")) : null
  const variants = params.get("cmp") ?? ctx.default_variants
  const cmpMetric = (params.get("cmpm") ?? "per_hour") as CmpMetric
  const seekRef = useRef<number | null>(null)

  // The committed rule, clip and comparison settings live in the URL.
  const patch = (fn: (p: URLSearchParams) => void) => setParams((cur) => { const n = new URLSearchParams(cur); fn(n); return n }, { replace: true })
  useEffect(() => {
    patch((p) => {
      const q = ruleQuery(rule)
      for (const k of ["conf", "k", "n", "gap", "min_area", "classes", "gt", "count"]) p.delete(k)
      q.forEach((v, k) => p.set(k, v))
      if (!rule.gt) p.set("gt", "")
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rule])

  const query = withSection(ruleQuery(rule), params)
  const report = useQuery({
    queryKey: ["vea-data", ctx.pk, query.toString()],
    // Without per-clip timelines: on a big set they are most of the response;
    // ClipDetail asks for the open clip's own.
    queryFn: () => veaGet<Report>(ctx.urls.data, new URLSearchParams([...query, ["timeline", "0"]])),
    placeholderData: keepPreviousData,
    enabled: ctx.has_results,
  })
  const r = report.data

  const selectClip = (id: number | null, seek?: number) => {
    seekRef.current = seek ?? null
    patch((p) => { if (id === null) p.delete("clip"); else p.set("clip", String(id)) })
    requestAnimationFrame(() => document.getElementById("clip-detail")?.scrollIntoView({ behavior: "smooth", block: "start" }))
  }

  const links = ctx.scoring_links.map((l) => ({ ...l, to: consoleRouteForClassic(l.url, areas) }))

  return (
    <>
      <PageHeader
        title="Alerts & false alarms"
        crumbs={[{ label: "Video", to: "/video" }, { label: "Video evals", to: "/video/videos.videoevalrun" }, { label: ctx.title, to: `/video/videos.videoevalrun/${ctx.pk}` }]}
        meta={
          <>
            <span><span className="text-graphite-200">{ctx.model_label}</span> <span className="num">[{ctx.pipeline}]</span></span>
            <span>on <span className="text-graphite-200">{ctx.test_set}</span></span>
            <span>every <span className="num text-graphite-200">{ctx.frame_stride}</span>{ordinal(ctx.frame_stride)} frame</span>
            {ctx.frame_stride !== ctx.standard_stride && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="cursor-help text-state-warn">not the standard rate</span>
                </TooltipTrigger>
                <TooltipContent className="max-w-xs">
                  The standard is every {ctx.standard_stride}{ordinal(ctx.standard_stride)} frame — {ctx.standard_dets_per_second} detections
                  a second on a 30 fps clip, the rate production runs at. This run used another stride and is
                  kept as it ran; to compare it with standard runs, set both to a common stride in the stride picker.
                </TooltipContent>
              </Tooltip>
            )}
            <span>stored down to confidence <span className="num text-graphite-200">{ctx.prediction_floor}</span></span>
            <span>scored on <span className="text-graphite-200">{ctx.backend === "deepstream" ? "DeepStream + NvSORT" : "the trainer"}</span></span>
            <StatusBadge status={ctx.status} detail={ctx.status_display} />
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={classicUrl(ctx.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button size="sm" variant="outline" asChild><Link to={`/video-evals/${ctx.pk}/watch`}><Play className="size-3.5" />Watch boxes</Link></Button>
            {links.map((l) => (
              <Button key={l.url} size="sm" variant="outline" asChild>
                {l.to ? <Link to={l.to}>Tag analytics · {l.label.replace(/^tag analytics — /, "")}</Link> : <a href={classicUrl(l.url)}>{l.label}</a>}
              </Button>
            ))}
          </>
        }
      />

      {!ctx.has_results ? (
        <div role="status" className="rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3 text-[13.5px] text-graphite-200">
          This run has not scored any clips yet. The page fills in as clips finish.
        </div>
      ) : (
        <div className="flex flex-col gap-6">
          <SectionBar clips={ctx.clips ?? []} strides={[ctx.frame_stride]} />
          <RulePanel ctx={ctx} draft={draft} setDraft={setDraft} report={r} error={report.error as Error | null} />
          {!r ? <Skeleton className="h-24" /> : (
            <div className={cn("flex flex-col gap-6 transition-opacity", report.isFetching && "opacity-70")}>
              <Footage r={r} />
              <Tiles r={r} />
              <div className="grid grid-cols-1 gap-3 xl:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
                <Sweep r={r} onConf={(c) => setDraft((d) => ({ ...d, conf: c }))} />
                <ByClass r={r} />
              </div>
              <BestRulesPanel
                ctx={ctx} rule={rule}
                onPick={(h) => setDraft((d) => ({ ...d, k: h.k, n: h.n, conf: h.conf }))}
              />
              <CompareRules
                ctx={ctx} rule={rule} r={r} variants={variants} metric={cmpMetric}
                setVariants={(v) => patch((p) => { if (v === ctx.default_variants) p.delete("cmp"); else p.set("cmp", v) })}
                setMetric={(m) => patch((p) => { if (m === "per_hour") p.delete("cmpm"); else p.set("cmpm", m) })}
                onPick={(k, n, gap, conf) => setDraft((d) => ({ ...d, k, n, gap, conf }))}
              />
              {r.labelled && (
                <div className={cn("grid grid-cols-1 gap-3", r.labelled.kind !== "segments" && "xl:grid-cols-2")}>
                  <CatchRate r={r} onConf={(c) => setDraft((d) => ({ ...d, conf: c }))} />
                  {r.labelled.kind !== "segments" && <Tracks tracks={r.labelled.tracks} onPick={(t) => selectClip(t.video_id, t.first_seen)} />}
                </div>
              )}
              <Clips r={r} selected={clip} onPick={(id) => selectClip(id)} />
              {clip !== null && (() => {
                const c = r.clips.find((x) => x.video_id === clip)
                return c ? <ClipDetail key={c.video_id} ctx={ctx} clip={c} r={r} rule={rule} query={query} seekRef={seekRef} onClose={() => selectClip(null)} /> : null
              })()}
            </div>
          )}
        </div>
      )}
    </>
  )
}

function Section({ title, note, aside, children, id }: { title: string; note?: React.ReactNode; aside?: React.ReactNode; children: React.ReactNode; id?: string }) {
  return (
    <section aria-label={title} id={id} className="scroll-mt-28">
      <div className="mb-2.5 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="label text-[17px] font-bold uppercase tracking-[0.03em]">{title}</h2>
        {note && <span className="text-[12.5px] text-muted-foreground">{note}</span>}
        {aside && <span className="ml-auto">{aside}</span>}
      </div>
      {children}
    </section>
  )
}

// ── the rule ────────────────────────────────────────────────────────────────

function RulePanel({ ctx, draft, setDraft, report, error }: { ctx: VeaContext; draft: Rule; setDraft: React.Dispatch<React.SetStateAction<Rule>>; report?: Report; error: Error | null }) {
  const set = (patch: Partial<Rule>) => setDraft((d) => ({ ...d, ...patch }))
  const classes = report?.classes ?? []
  const w = report?.rule.window_s
  const slider = "h-1.5 w-full cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]"
  const field = "label mb-1.5 flex items-baseline justify-between gap-2 text-[12px] font-bold uppercase tracking-[0.05em] text-muted-foreground"
  const numIn = "num h-7 w-14 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[13px]"
  return (
    <Section title="Alert rule" note="everything below is recomputed from the stored predictions; the model is not run again">
      <div className={cn(PANEL, "px-4 py-3.5")}>
        <p className="mb-3.5 max-w-[80ch] text-[12.5px] leading-relaxed text-graphite-200">
          {draft.per_track
            ? <>A <em>hit</em> is a box of a chosen class at the confidence, covering at least the minimum area, that the NvSORT tracker followed as an object.
              An alert <em>fires</em> while one tracked object has at least k hits in the last n scored frames, so scattered boxes in different places do not add up; firing frames make one event, and events closer than the gap merge into one.</>
            : <>A frame is <em>positive</em> when it holds a box of a chosen class at the confidence, covering at least the minimum area.{" "}
              {ctx.single_frame
                ? <>An alert <em>fires</em> on every positive frame: a VLM answers about once a second, so there is no k of n to wait on. Firing frames in a row make one event, and events closer than the gap merge into one.</>
                : <>An alert <em>fires</em> while at least k of the last n scored frames are positive; firing frames make one event, and events closer than the gap merge into one.</>}</>}
        </p>
        <div className="grid grid-cols-1 gap-x-8 gap-y-4 sm:grid-cols-2 xl:grid-cols-4">
          <label className="block">
            <span className={field}>Confidence ≥ <span className="num text-[14px] normal-case tracking-normal text-foreground">{draft.conf.toFixed(2)}</span></span>
            <input type="range" min={ctx.prediction_floor} max={0.99} step={0.01} value={draft.conf} className={slider}
              onChange={(e) => set({ conf: Number(e.target.value) })} aria-label="Confidence threshold" />
          </label>
          {ctx.single_frame ? (
            <div>
              <span className={field}>k of n frames</span>
              <span className="text-[13px] text-graphite-200">1 of 1 <span className="text-muted-foreground">· VLM, one answer per frame</span></span>
            </div>
          ) : <div>
            <span className={field}>k of n {draft.per_track ? "per tracked object" : "frames"} {w != null && <span className="num normal-case tracking-normal text-graphite-200">{w.toFixed(2)} s window</span>}</span>
            <span className="flex items-center gap-2 text-[13px] text-muted-foreground">
              <input type="number" min={1} value={draft.k} className={numIn} aria-label="k" onChange={(e) => set({ k: Math.max(1, Number(e.target.value) || 1) })} />
              of
              <input type="number" min={1} value={draft.n} className={numIn} aria-label="n" onChange={(e) => set({ n: Math.max(1, Number(e.target.value) || 1) })} />
              {draft.k > draft.n && <span className="text-[12px] text-state-warn">k is above n</span>}
            </span>
          </div>}
          <label className="block">
            <span className={field}>Merge events closer than <span className="num text-[14px] normal-case tracking-normal text-foreground">{draft.gap ? `${draft.gap} s` : "off"}</span></span>
            <input type="range" min={0} max={30} step={0.5} value={draft.gap} className={slider} onChange={(e) => set({ gap: Number(e.target.value) })} aria-label="Merge gap in seconds" />
          </label>
          <label className="block">
            <span className={field}>Minimum box area <span className="num text-[14px] normal-case tracking-normal text-foreground">{draft.min_area ? `${(100 * draft.min_area).toFixed(2)}%` : "any"}</span></span>
            <input type="range" min={0} max={0.1} step={0.0005} value={draft.min_area} className={slider} onChange={(e) => set({ min_area: Number(e.target.value) })} aria-label="Minimum box area, share of the frame" />
          </label>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-graphite-800 pt-3 text-[12.5px]">
          {!ctx.single_frame && <CountMode ctx={ctx} perTrack={draft.per_track} onChange={(v) => set({ per_track: v })} report={report} />}
          {classes.length > 0 && (
            <fieldset className="flex flex-wrap items-center gap-1.5">
              <legend className="sr-only">Classes</legend>
              <span className="mr-1 text-muted-foreground">Classes</span>
              {classes.map((cls, slot) => {
                const on = draft.classes === null || draft.classes.includes(cls)
                return (
                  <button key={cls} type="button" aria-pressed={on}
                    onClick={() => {
                      const cur = draft.classes ?? classes
                      const next = on ? cur.filter((c) => c !== cls) : [...cur, cls]
                      set({ classes: next.length === classes.length ? null : next })
                    }}
                    className={cn("flex items-center gap-1.5 rounded-[3px] px-2 py-1", on ? "bg-graphite-800 text-foreground" : "text-muted-foreground line-through decoration-graphite-600 hover:bg-graphite-850")}>
                    <span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: seriesColor(slot), opacity: on ? 1 : 0.35 }} />{cls}
                  </button>
                )
              })}
            </fieldset>
          )}
          <label className="flex items-center gap-2">
            <span className="text-muted-foreground">Ground truth</span>
            <select value={draft.gt} onChange={(e) => set({ gt: e.target.value })}
              className="h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]">
              <option value="">none: alerts and negative clips only</option>
              {ctx.gt_choices.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </select>
          </label>
          {!ctx.gt_choices.length && (
            <span className="text-[12px] text-muted-foreground">Mark incidents on the clips, or label the test set in Label Studio and sync it, to score alerts against what really happened.</span>
          )}
        </div>
        {error && <p role="alert" className="mt-2 text-[12.5px] text-state-err">{error.message}</p>}
      </div>
    </Section>
  )
}

/** Count k of n per frame, or per object NvSORT tracked (DeepStream runs only). */
function CountMode({ ctx, perTrack, onChange, report }: { ctx: VeaContext; perTrack: boolean; onChange: (v: boolean) => void; report?: Report }) {
  const tracked = ctx.backend === "deepstream"
  const btn = (on: boolean) => cn("rounded-[3px] px-2 py-1", on ? "bg-graphite-800 text-foreground" : "text-muted-foreground hover:bg-graphite-850")
  const t = report?.tracking
  return (
    <span className="flex flex-wrap items-center gap-1.5">
      <span className="mr-1 text-muted-foreground">Count k of n</span>
      <span role="group" aria-label="Count k of n" className="flex gap-0.5">
        <button type="button" aria-pressed={!perTrack} className={btn(!perTrack)} onClick={() => onChange(false)}>per frame</button>
        <Tooltip>
          <TooltipTrigger asChild>
            <button type="button" aria-pressed={perTrack} disabled={!tracked} className={cn(btn(perTrack), !tracked && "cursor-not-allowed opacity-50")} onClick={() => tracked && onChange(true)}>per tracked object</button>
          </TooltipTrigger>
          {!tracked && <TooltipContent className="max-w-xs">This run has no tracker ids: it ran on the trainer. Evals run on DeepStream store each box's NvSORT track, which this needs.</TooltipContent>}
        </Tooltip>
      </span>
      {perTrack && t && (
        <span className="num ml-2 text-[12px] text-muted-foreground">
          {t.targets.toLocaleString()} tracked objects · {t.alerting.toLocaleString()} reach k of n alone
        </span>
      )}
      {tracked && <a className="ml-2 text-[12px] text-muted-foreground underline decoration-graphite-600 hover:text-foreground" href={classicUrl(ctx.urls.tracker)} download>NvSORT config</a>}
    </span>
  )
}

// ── footage ─────────────────────────────────────────────────────────────────

/** How long the test set is, split into footage with a labelled object on
 *  screen (positive) and footage where any alert is wrong (negative). */
function Footage({ r }: { r: Report }) {
  const f = r.footage
  if (!f || !f.total_hours) return null
  const judged = f.positive_hours != null
  const negTotal = f.negative_hours + (f.labelled_quiet_hours ?? 0)
  const parts: { h: number; label: string; color: string; info: string }[] = [
    { h: f.positive_hours ?? 0, label: "positive · object on screen", color: "bg-chart-1", info: "Time inside labelled incidents: something of the rule's classes is on screen." },
    { h: f.negative_hours, label: "negative clips", color: "bg-graphite-400", info: "Clips marked negative, whole length." },
    { h: f.labelled_quiet_hours ?? 0, label: "quiet parts of labelled clips", color: "bg-graphite-600", info: "Stretches of labelled clips with nothing on screen. They count as negative footage." },
    { h: f.unjudged_hours, label: judged ? "no ground truth" : "not judged · pick a ground truth", color: "bg-graphite-800", info: "Clips neither marked negative nor labelled: alerts on them can't be called right or wrong." },
  ].filter((p) => p.h > 1e-6)
  const pct = (h: number) => `${((h / f.total_hours) * 100).toFixed(0)}%`
  return (
    <div className="rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3">
      <div className="flex flex-wrap items-baseline gap-x-8 gap-y-2">
        <div>
          <div className="num text-[22px] font-medium leading-none text-foreground">{hours(f.total_hours)}</div>
          <div className="mt-1.5 text-[12px] text-muted-foreground">total footage</div>
        </div>
        <div>
          <div className="num text-[22px] font-medium leading-none text-foreground">{judged ? hours(f.positive_hours) : "—"}</div>
          <div className="mt-1.5 text-[12px] text-muted-foreground">positive{judged ? ` · ${pct(f.positive_hours ?? 0)}` : " · pick a ground truth"}</div>
        </div>
        <div>
          <div className="num text-[22px] font-medium leading-none text-foreground">{hours(negTotal)}</div>
          <div className="mt-1.5 text-[12px] text-muted-foreground">negative · {pct(negTotal)}{judged ? ` · ${hours(f.negative_hours)} negative clips + ${hours(f.labelled_quiet_hours)} quiet in labelled` : " · negative clips only"}</div>
        </div>
      </div>
      <div className="mt-3 flex h-2.5 overflow-hidden rounded-sm bg-graphite-850" role="img"
        aria-label={parts.map((p) => `${p.label} ${hours(p.h)}`).join(", ")}>
        {parts.map((p) => (
          <Tooltip key={p.label}>
            <TooltipTrigger asChild>
              <div className={cn("h-full border-r border-graphite-900 last:border-r-0", p.color)} style={{ width: `${(p.h / f.total_hours) * 100}%` }} />
            </TooltipTrigger>
            <TooltipContent className="max-w-64">{p.label}: {hours(p.h)} ({pct(p.h)}). {p.info}</TooltipContent>
          </Tooltip>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-muted-foreground">
        {parts.map((p) => (
          <span key={p.label} className="inline-flex items-center gap-1.5">
            <i className={cn("inline-block size-2 rounded-[2px]", p.color)} />{p.label} <span className="num text-graphite-200">{hours(p.h)}</span>
          </span>
        ))}
      </div>
    </div>
  )
}

// ── headline numbers ────────────────────────────────────────────────────────

function Tiles({ r }: { r: Report }) {
  const neg = r.negative
  const others = r.clips.filter((c) => !c.negative)
  const otherAlerts = others.reduce((s, c) => s + c.alerts, 0)
  const tiles: { v: string; l: string; info: string; key?: boolean }[] = [
    { v: hours(neg.hours), l: `negative footage · ${neg.clips} clip${neg.clips === 1 ? "" : "s"}`, info: "Clips marked as containing none of the target objects. Every alert on them is a false alarm." },
    { v: neg.hours ? String(neg.false_alarms) : "—", l: "false alarms", info: "Alert events on negative clips under the current rule." },
    { v: rate(neg.per_hour), l: neg.hours ? `per hour at ${r.rule.conf.toFixed(2)}` : "per hour · mark clips negative", info: "False alarm events per hour of negative footage.", key: true },
    { v: pctf(neg.alert_share), l: "time alerting on negatives", info: "Share of negative footage spent under an alert." },
    { v: others.length ? String(otherAlerts) : "—", l: `alerts on ${others.length} other clip${others.length === 1 ? "" : "s"}`, info: "Alerts on clips not marked negative. Without ground truth they may be real detections, so they are only counted." },
  ]
  const lab = r.labelled
  if (lab) {
    tiles.push(
      { v: lab.incidents ? `${lab.caught} / ${lab.incidents}` : "—", l: lab.incidents ? `incidents caught · ${pctf(lab.event_recall)}` : "no labelled incidents", info: "Labelled incidents an alert overlapped.", key: true },
      { v: secs(lab.latency.median), l: lab.latency.max == null ? "median to detect" : `median to detect · slowest ${secs(lab.latency.max)}`, info: "Time from an incident starting to the first alert on it." },
      { v: rate(lab.all_per_hour), l: `false alarms / h, all quiet · ${lab.all_false_alarms} over ${hours(lab.all_quiet_hours)}`, info: "Negative clips plus the stretches of labelled clips with nothing on screen: every second where an alert would be wrong." },
    )
    if (lab.kind !== "segments") {
      const ts = lab.track_summary
      tiles.push({ v: ts.tracks ? `${ts.found} / ${ts.tracks}` : "—", l: ts.tracks ? `tracks found · mean ${pctf(ts.mean_recall)} · ${ts.dropouts} dropout${ts.dropouts === 1 ? "" : "s"}` : "no labelled tracks", info: "A labelled object is found when a box of its class at the confidence overlaps it at IoU ≥ 0.5 on any frame." })
    }
  }
  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-3 xl:grid-cols-5">
      {tiles.map((t) => (
        <Tooltip key={t.l}>
          <TooltipTrigger asChild>
            <div tabIndex={0} className={cn("cursor-help bg-graphite-900 px-3.5 py-3 outline-none hover:bg-graphite-850 focus-visible:bg-graphite-850", t.key && "band-v pl-4")}>
              <dd className="num text-[22px] font-medium leading-none text-foreground">{t.v}</dd>
              <dt className="mt-1.5 text-[12px] leading-snug text-muted-foreground">{t.l}</dt>
            </div>
          </TooltipTrigger>
          <TooltipContent className="max-w-64">{t.info}</TooltipContent>
        </Tooltip>
      ))}
    </dl>
  )
}

function Figure({ title, note, aside, children, className }: { title: string; note?: React.ReactNode; aside?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <figure className={cn(PANEL, "px-3.5 pb-3 pt-3", className)}>
      <figcaption className="mb-2 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <span className="label text-[13px] font-bold uppercase tracking-[0.05em]">{title}</span>
        {note && <span className="text-[12px] text-muted-foreground">{note}</span>}
        {aside && <span className="ml-auto">{aside}</span>}
      </figcaption>
      {children}
    </figure>
  )
}

const Empty = ({ children }: { children: React.ReactNode }) => <p className="py-10 text-center text-[12.5px] text-muted-foreground">{children}</p>

function Sweep({ r, onConf }: { r: Report; onConf: (c: number) => void }) {
  const neg = r.negative
  const cur = neg.sweep.find((p) => Math.abs(p.conf - r.rule.conf) < 1e-6)
  return (
    <Figure title="False alarms per hour against confidence" note="negative clips, under the current k-of-n, gap, size and classes; click to move the threshold">
      {!neg.hours ? (
        <Empty>No negative clips in this run. Mark clips with none of the target objects as negative (Videos → Mark as negative) and re-run.</Empty>
      ) : (
        <Plot
          ariaLabel="False alarms per hour against confidence threshold"
          series={[{ key: "fa", label: "false alarms / hour", color: "var(--chart-1)", points: neg.sweep.map((p) => ({ x: p.conf, y: p.per_hour })) }]}
          x={[r.floor, 1]} xLabel="confidence threshold" yLabel="false alarms per hour"
          marks={cur && cur.per_hour != null ? [{ x: cur.conf, y: cur.per_hour, color: "var(--tape)" }] : []}
          tip={(_s, i) => { const p = neg.sweep[i]; return <><div className="num">confidence ≥ {p.conf.toFixed(2)}</div><div className="num">{rate(p.per_hour)} / hour <span className="text-muted-foreground">({p.false_alarms} events)</span></div></> }}
          onPick={(_s, i) => onConf(neg.sweep[i].conf)}
        />
      )}
    </Figure>
  )
}

function ByClass({ r }: { r: Report }) {
  const entries = Object.entries(r.negative.by_class)
  const max = Math.max(1, ...entries.map(([, v]) => v))
  return (
    <Figure title="False alarms by class" note="one event can count for several classes">
      {!r.negative.hours ? <Empty>No negative clips.</Empty> : !entries.length ? <Empty>No false alarms under this rule.</Empty> : (
        <ul className="flex flex-col gap-1.5 pt-1">
          {entries.map(([cls, count]) => (
            <li key={cls} className="grid grid-cols-[minmax(0,7.5rem)_minmax(0,1fr)_auto] items-center gap-3 text-[12.5px]">
              <span className="flex items-center gap-1.5 truncate"><span aria-hidden className="size-2.5 shrink-0 rounded-[2px]" style={{ background: seriesColor(r.classes.indexOf(cls)) }} />{cls}</span>
              <span className="h-3 overflow-hidden rounded-[2px] bg-graphite-850"><span className="block h-full rounded-r-[2px]" style={{ width: `${(count / max) * 100}%`, minWidth: 2, background: seriesColor(r.classes.indexOf(cls)) }} /></span>
              <span className="num whitespace-nowrap text-right"><span className="text-foreground">{count}</span> <span className="text-muted-foreground">· {rate(count / r.negative.hours)} / h</span></span>
            </li>
          ))}
        </ul>
      )}
    </Figure>
  )
}

// ── best k of n per confidence ──────────────────────────────────────────────

/**
 * One row per confidence: the best k of n at that confidence (no false alarms
 * on the negative clips; if none is silent, the fewest). Searched on the
 * server with the page's gap, class and size filters (``analytics/best/``).
 */
function BestRulesPanel({ ctx, rule, onPick }: { ctx: VeaContext; rule: Rule; onPick: (h: BestHit) => void }) {
  const [params] = useSearchParams()
  const q = withSection(ruleQuery({ ...rule, k: 1, n: 1, conf: ctx.score_threshold }), params)
  const res = useQuery({ queryKey: ["vea-best", ctx.pk, q.toString()], queryFn: () => veaGet<BestRules>(ctx.urls.best, q), placeholderData: keepPreviousData, staleTime: 5 * 60_000 })
  const d = res.data
  const rows = d?.by_conf ?? []
  const truth = !!d && d.has_truth && d.incidents > 0
  const isCurrent = (h: BestHit) => h.k === rule.k && h.n === rule.n && Math.abs(h.conf - rule.conf) < 1e-6
  const TH = "px-2 py-1 text-left font-medium text-muted-foreground"
  const TD = "num px-2 py-1"

  return (
    <Section title="Best k of n at each confidence" note="no false alarms on the negative clips, with the gap, classes and box size above; click a rule to use it">
      <div className={cn(PANEL, "px-3.5 pb-3 pt-3")}>
        {res.error && <p role="alert" className="mb-2 text-[12.5px] text-state-err">{(res.error as Error).message}</p>}
        {!d ? <Skeleton className="h-40" /> : !d.clips || !rows.length ? <Empty>Nothing to score: mark clips negative, or pick a ground truth above.</Empty> : (
          <div className={cn("overflow-x-auto transition-opacity", res.isFetching && "opacity-60")}>
            <table className="w-full border-collapse text-[12.5px]">
              <thead>
                <tr className="border-b border-graphite-800">
                  <th className={TH}>Confidence ≥</th>
                  <th className={TH}>Best k of n</th>
                  <th className={TH}>False alarms</th>
                  {truth && <><th className={TH}>Caught</th><th className={TH}>Detect</th></>}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => {
                  const h = r.silent ?? r.fewest
                  return (
                    <tr key={r.conf} className={cn("border-b border-graphite-900", h && isCurrent(h) && "bg-graphite-800/60")}>
                      <td className={cn(TD, "text-foreground")}>{r.conf.toFixed(2)}</td>
                      <td className={TD}>
                        {!h ? "—" : isCurrent(h)
                          ? <span className="text-fluoro" title="current rule">{h.k} of {h.n}</span>
                          : <button type="button" onClick={() => onPick(h)} className="text-graphite-100 underline decoration-graphite-600 underline-offset-2 hover:text-foreground" title="Use this rule">{h.k} of {h.n}</button>}
                        {h?.window_s != null && <span className="ml-1 text-muted-foreground">{h.window_s.toFixed(2)} s</span>}
                      </td>
                      <td className={TD}>{!h ? "—" : h.false_alarms === 0
                        ? <span className="text-state-ok">0</span>
                        : <span className="text-state-warn">{h.false_alarms} <span className="text-muted-foreground">({rate(h.per_hour)} / h)</span></span>}</td>
                      {truth && <>
                        <td className={TD}>{h ? <>{pctf(h.event_recall)} <span className="text-muted-foreground">({h.caught})</span></> : "—"}</td>
                        <td className={TD}>{h?.median_latency != null ? secs(h.median_latency) : "—"}</td>
                      </>}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
        {d && d.clips > 0 && (
          <p className="mt-2 text-[11.5px] text-muted-foreground">
            {ctx.single_frame ? "1 of 1 only (a VLM alerts on single frames)." : `Searched k ≤ n ≤ ${d.max_n}.`} Amber: nothing at that confidence is silent, so the fewest false alarms is shown. {hours(d.quiet_hours)} of quiet footage{truth ? `, ${d.incidents} incidents` : ", no labelled incidents"}.
          </p>
        )}
      </div>
    </Section>
  )
}

// ── rule comparison ─────────────────────────────────────────────────────────

type CmpMetric = "per_hour" | "alert_share" | "recall" | "roc"
const CMP: Record<CmpMetric, { label: string; y: string; share?: boolean; truth?: boolean }> = {
  per_hour: { label: "false alarm events / hour", y: "false alarm events per hour" },
  alert_share: { label: "false alerting time", y: "% of quiet footage spent alerting" },
  recall: { label: "incidents caught", y: "incidents caught", share: true, truth: true },
  roc: { label: "caught vs false alarms", y: "incidents caught", share: true, truth: true },
}

const variantLabel = (v: Compare["variants"][number]) =>
  `${v.k} of ${v.n}${v.window_s != null ? ` (${v.window_s.toFixed(2)} s)` : ""}${v.gap ? `, gap ${v.gap} s` : ""}`

function CompareRules({ ctx, rule, r, variants, metric, setVariants, setMetric, onPick }: {
  ctx: VeaContext; rule: Rule; r: Report; variants: string; metric: CmpMetric
  setVariants: (v: string) => void; setMetric: (m: CmpMetric) => void; onPick: (k: number, n: number, gap: number, conf: number) => void
}) {
  const [text, setText] = useState(variants)
  const committed = useDebounced(text, 500)
  useEffect(() => { if (committed !== variants) setVariants(committed) }, [committed]) // eslint-disable-line react-hooks/exhaustive-deps
  const [params] = useSearchParams()
  const q = withSection(ruleQuery(rule), params)
  q.set("variants", variants)
  // Its own endpoint: a sweep per variant costs several times the main report.
  const cmp = useQuery({ queryKey: ["vea-rules", ctx.pk, q.toString()], queryFn: () => veaGet<Compare>(ctx.urls.rules, q), placeholderData: keepPreviousData, staleTime: 60_000 })
  const d = cmp.data
  const m = CMP[metric]
  let problem: string | null = null
  if (d) {
    if (!d.clips) problem = "Nothing to score: mark clips negative, or pick a ground truth above."
    else if (m.truth && !d.has_truth) problem = "Pick a ground truth above to see incidents caught."
    else if (m.truth && !d.variants[0]?.incidents) problem = "No labelled incidents under these classes."
  }
  const yOf = (p: Compare["variants"][number]["points"][number]) =>
    metric === "per_hour" ? p.per_hour : metric === "alert_share" ? (p.alert_share == null ? null : 100 * p.alert_share) : p.event_recall
  const series = (d?.variants ?? []).map((v, i) => ({
    key: `${v.k}/${v.n}@${v.gap}`, label: variantLabel(v), color: seriesColor(i), width: v.current ? 3.5 : 1.5, dots: metric === "roc",
    points: v.points
      .map((p) => ({ x: metric === "roc" ? p.per_hour ?? NaN : p.conf, y: yOf(p) }))
      .filter((p) => Number.isFinite(p.x)),
  }))
  const xMax = metric === "roc" ? niceMax(Math.max(1, ...series.flatMap((s) => s.points.map((p) => p.x)))) : 1
  const curV = d?.variants[0]
  const curP = curV?.points.find((p) => Math.abs(p.conf - r.rule.conf) < 1e-6)
  const curY = curP ? yOf(curP) : null

  return (
    <Section title="Compare k-of-n rules" note="the confidence sweep once per rule, with the class and size filters above; click a point to use that rule">
      <div className={cn(PANEL, "px-3.5 pb-3 pt-3")}>
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-[12.5px]">
          <label className="flex items-center gap-2">
            <span className="text-muted-foreground">Rules</span>
            <input value={text} onChange={(e) => setText(e.target.value)} spellCheck={false}
              className="num h-8 w-64 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]" aria-describedby="cmp-help" />
          </label>
          <div role="radiogroup" aria-label="Show" className="flex flex-wrap gap-1">
            {(Object.keys(CMP) as CmpMetric[]).map((k) => {
              const disabled = !!CMP[k].truth && !!d && !d.has_truth
              return (
                <button key={k} role="radio" aria-checked={metric === k} disabled={disabled} onClick={() => setMetric(k)}
                  className={cn("rounded-[3px] px-2.5 py-1", metric === k ? "band-v bg-graphite-800 pl-3 text-foreground" : "text-graphite-200 hover:bg-graphite-850", disabled && "cursor-not-allowed opacity-40 hover:bg-transparent")}>
                  {CMP[k].label}
                </button>
              )
            })}
          </div>
          <span className="num ml-auto text-[12px] text-muted-foreground">
            {cmp.isFetching ? "computing…" : d && !problem && curV ? `${d.clips} clip${d.clips === 1 ? "" : "s"} · ${hours(curV.quiet_hours)} quiet${d.has_truth ? ` · ${curV.incidents} incidents` : ""}` : ""}
          </span>
        </div>
        <p id="cmp-help" className="mb-3 max-w-[90ch] text-[12px] leading-relaxed text-muted-foreground">
          Write rules as <code className="num text-graphite-200">k/n</code>, or <code className="num text-graphite-200">k/n@gap</code> for a merge gap in seconds; the rule on screen is always drawn, thicker.
          False alarm <em>events</em> can fall as the window grows, because a longer window merges nearby alerts and stretches some into a real incident; false alerting <em>time</em> shows how noisy a rule really is.
        </p>
        {cmp.error && <p role="alert" className="mb-2 text-[12.5px] text-state-err">{(cmp.error as Error).message}</p>}
        {!d ? <Skeleton className="h-72" /> : problem ? <Empty>{problem}</Empty> : (
          <div className={cn("transition-opacity", cmp.isFetching && "opacity-60")}>
            <ul className="mb-2 flex flex-wrap gap-x-4 gap-y-1">
              {series.map((s, i) => (
                <li key={s.key} className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
                  <span aria-hidden className="w-4 rounded-full" style={{ background: s.color, height: s.width }} />
                  <span className={d.variants[i].current ? "text-foreground" : undefined}>{s.label}{d.variants[i].current && " · current"}</span>
                </li>
              ))}
            </ul>
            <Plot
              ariaLabel={`${m.y} for each k-of-n rule`}
              height={320}
              series={series}
              x={metric === "roc" ? [0, xMax] : [r.floor, 1]}
              yMax={m.share ? 1 : undefined}
              yFmt={m.share ? (v) => `${Math.round(v * 100)}%` : metric === "alert_share" ? (v) => `${+v.toFixed(1)}%` : undefined}
              xFmt={metric === "roc" ? (v) => String(+v.toFixed(1)) : undefined}
              xLabel={metric === "roc" ? "false alarm events per hour" : "confidence threshold"}
              yLabel={m.y}
              marks={curP && curY != null ? [{ x: metric === "roc" ? curP.per_hour ?? 0 : curP.conf, y: curY, color: "var(--tape)" }] : []}
              tip={(si, pi) => {
                const v = d.variants[si]
                const p = v.points.filter((pt) => metric !== "roc" || pt.per_hour != null)[pi]
                return (
                  <>
                    <div className="font-medium">{variantLabel(v)}</div>
                    <div className="num">confidence ≥ {p.conf.toFixed(2)}</div>
                    <div className="num">{rate(p.per_hour)} false alarms / h <span className="text-muted-foreground">({p.false_alarms})</span></div>
                    <div className="num">{pctf(p.alert_share)} of quiet time alerting</div>
                    {d.has_truth && p.event_recall != null && <div className="num">{pctf(p.event_recall)} caught</div>}
                    <div className="mt-1 text-fluoro">click to use this rule</div>
                  </>
                )
              }}
              onPick={(si, pi) => {
                const v = d.variants[si]
                const p = v.points.filter((pt) => metric !== "roc" || pt.per_hour != null)[pi]
                onPick(v.k, v.n, v.gap, p.conf)
              }}
            />
          </div>
        )}
      </div>
    </Section>
  )
}

// ── against ground truth ────────────────────────────────────────────────────

function CatchRate({ r, onConf }: { r: Report; onConf: (c: number) => void }) {
  const lab = r.labelled!
  const pts = lab.operating.filter((p) => p.per_hour != null)
  const cur = pts.find((p) => Math.abs(p.conf - r.rule.conf) < 1e-6)
  return (
    <Figure title="Catch rate against false alarms" note="one point per confidence, over all quiet footage; up and to the left is better">
      {!lab.incidents || lab.all_quiet_hours <= 0 ? <Empty>Needs at least one labelled incident and some quiet footage to draw.</Empty> : (
        <Plot
          ariaLabel="Share of incidents caught against false alarms per hour"
          series={[{ key: "roc", label: "catch rate", color: "var(--chart-1)", dots: true, points: pts.map((p) => ({ x: p.per_hour!, y: p.event_recall })) }]}
          x={[0, niceMax(Math.max(1, ...pts.map((p) => p.per_hour!)))]} yMax={1}
          xFmt={(v) => String(+v.toFixed(1))} yFmt={(v) => `${Math.round(v * 100)}%`}
          xLabel="false alarms per hour" yLabel="incidents caught"
          marks={cur && cur.event_recall != null ? [{ x: cur.per_hour!, y: cur.event_recall, color: "var(--tape)" }] : []}
          tip={(_s, i) => { const p = pts[i]; return <><div className="num">confidence ≥ {p.conf.toFixed(2)}</div><div className="num">{pctf(p.event_recall)} caught · {rate(p.per_hour)} false alarms / h</div><div className="num text-muted-foreground">median {secs(p.median_latency)} to detect</div></> }}
          onPick={(_s, i) => onConf(pts[i].conf)}
        />
      )}
    </Figure>
  )
}

type Col<T> = { label: string; sort?: (r: T) => number | string | null; cell: (r: T) => React.ReactNode; num?: boolean }

/** Click a header: text ascending / numbers descending first, then flipped, then back to the server's order. */
function SortTable<T>({ cols, rows, rowKey, onRow, selected, empty, label }: { cols: Col<T>[]; rows: T[]; rowKey: (r: T) => string | number; onRow: (r: T) => void; selected?: string | number | null; empty: string; label: string }) {
  const [sort, setSort] = useState<{ i: number; dir: number } | null>(null)
  const sorted = useMemo(() => {
    if (!sort || !cols[sort.i]?.sort) return rows
    const get = cols[sort.i].sort!
    return rows.map((r, i) => [r, i] as const).sort((a, b) => {
      const x = get(a[0]), y = get(b[0])
      if (x == null || y == null) return x == null && y == null ? a[1] - b[1] : x == null ? 1 : -1
      const c = typeof x === "string" ? x.localeCompare(String(y), undefined, { numeric: true }) : x - (y as number)
      return c * sort.dir || a[1] - b[1]
    }).map((p) => p[0])
  }, [rows, sort, cols])
  return (
    <table className="w-full border-collapse text-[12.5px]" aria-label={label}>
      <thead className="sticky top-0 z-10 bg-graphite-900">
        <tr className="text-left text-[11.5px] text-muted-foreground">
          {cols.map((c, i) => {
            const on = sort?.i === i
            return (
              <th key={c.label} scope="col" aria-sort={on ? (sort!.dir > 0 ? "ascending" : "descending") : undefined}
                className={cn("whitespace-nowrap border-b border-graphite-800 px-2 py-1.5 font-medium", c.num && "text-right")}>
                {c.sort ? (
                  <button className={cn("hover:text-foreground", on && "text-foreground")} onClick={() => {
                    const first = c.num ? -1 : 1
                    setSort(!on ? { i, dir: first } : sort!.dir === first ? { i, dir: -first } : null)
                  }}>{c.label}{on && (sort!.dir > 0 ? " ▲" : " ▼")}</button>
                ) : c.label}
              </th>
            )
          })}
        </tr>
      </thead>
      <tbody>
        {sorted.length === 0 ? (
          <tr><td colSpan={cols.length} className="px-2 py-6 text-center text-muted-foreground">{empty}</td></tr>
        ) : sorted.map((r) => {
          const k = rowKey(r)
          return (
            <tr key={k} tabIndex={0} onClick={() => onRow(r)} onKeyDown={(e) => { if (e.key === "Enter") onRow(r) }}
              className={cn("cursor-pointer border-b border-graphite-850 outline-none last:border-0 hover:bg-graphite-850 focus-visible:bg-graphite-850", selected === k && "band-v bg-graphite-800")}>
              {cols.map((c) => <td key={c.label} className={cn("px-2 py-1.5", c.num && "num text-right")}>{c.cell(r)}</td>)}
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

const TRACK_COLS: Col<Track>[] = [
  { label: "track", sort: (t) => `${t.clip} #${String(t.number).padStart(6, "0")}`, cell: (t) => <span>{t.clip} <span className="num text-muted-foreground">#{t.number}</span></span> },
  { label: "class", sort: (t) => t.label, cell: (t) => t.label },
  { label: "on screen", sort: (t) => t.visible_s, cell: (t) => secs(t.visible_s), num: true },
  { label: "frames found", sort: (t) => t.recall, cell: (t) => <span className={t.recall === 0 ? "text-state-err" : undefined}>{pctf(t.recall)}</span>, num: true },
  { label: "first found after", sort: (t) => t.time_to_detect ?? Infinity, cell: (t) => t.time_to_detect == null ? <span className="text-state-err">never</span> : secs(t.time_to_detect), num: true },
  { label: "dropouts", sort: (t) => t.dropouts, cell: (t) => t.dropouts, num: true },
  { label: "longest miss", sort: (t) => t.longest_miss_s, cell: (t) => secs(t.longest_miss_s), num: true },
]

function Tracks({ tracks, onPick }: { tracks: Track[]; onPick: (t: Track) => void }) {
  return (
    <Figure title="Tracks" note="each labelled object on the frames it is visible in; worst first, click to play from where it appears">
      <div className="max-h-[330px] overflow-auto">
        <SortTable label="Labelled tracks" cols={TRACK_COLS} rows={tracks} rowKey={(t) => `${t.video_id}:${t.number}`} onRow={onPick} empty="No labelled tracks of these classes." />
      </div>
    </Figure>
  )
}

// ── clips ───────────────────────────────────────────────────────────────────

function kindOf(c: Clip) {
  return c.negative ? "negative" : c.incidents ? "labelled" : "unlabelled"
}

function Clips({ r, selected, onPick }: { r: Report; selected: number | null; onPick: (id: number) => void }) {
  const cols: Col<Clip>[] = [
    { label: "clip", sort: (c) => c.name, cell: (c) => <span className="font-medium text-foreground">{c.name}</span> },
    { label: "ground truth", sort: kindOf, cell: (c) => <span className={cn("rounded-[3px] px-1.5 py-0.5 text-[11.5px]", c.negative ? "bg-graphite-800 text-tape" : c.incidents ? "bg-graphite-800 text-state-ok" : "text-muted-foreground")}>{kindOf(c)}</span> },
    { label: "duration", sort: (c) => c.duration_s, cell: (c) => clock(c.duration_s), num: true },
    { label: "frames scored", sort: (c) => c.frames_scored, cell: (c) => <>{c.frames_scored}{c.errors > 0 && <span className="text-state-err"> ({c.errors} failed)</span>}</>, num: true },
    { label: "alerts", sort: (c) => c.alerts, cell: (c) => c.alerts, num: true },
    { label: "alerts / h", sort: (c) => c.alerts_per_hour, cell: (c) => rate(c.alerts_per_hour), num: true },
    { label: "false alarms / h", sort: (c) => c.false_alarms_per_hour, cell: (c) => c.false_alarms_per_hour == null ? "—" : <>{rate(c.false_alarms_per_hour)} <span className="text-muted-foreground">({c.false_alarms})</span></>, num: true },
    { label: "time alerting", sort: (c) => c.alert_share, cell: (c) => <ShareBar v={c.alert_share} />, num: true },
  ]
  if (r.labelled) {
    cols.push({
      label: "incidents caught",
      sort: (c) => (c.incidents?.length ? c.incidents.filter((i) => i.caught).length / c.incidents.length : null),
      cell: (c) => (c.incidents ? `${c.incidents.filter((i) => i.caught).length} / ${c.incidents.length}` : "—"),
      num: true,
    })
  }
  return (
    <Section title="Clips" aside={<span className="num text-[12px] text-muted-foreground">{r.clips.length} clips</span>} note="click a clip for its timeline, the player with the model's boxes, and every alert">
      {/* One scroller for both axes, so the header stays put while a long test set scrolls. */}
      <div className={cn(PANEL, "max-h-[560px] overflow-auto")}>
        <div className="min-w-[860px] px-1.5 pb-1">
          <SortTable label="Clips" cols={cols} rows={r.clips} rowKey={(c) => c.video_id} onRow={(c) => onPick(c.video_id)} selected={selected} empty="No clips scored yet." />
        </div>
      </div>
    </Section>
  )
}

function ShareBar({ v }: { v: number | null }) {
  if (v == null) return <>—</>
  return (
    <span className="inline-flex items-center justify-end gap-2">
      <span aria-hidden className="h-1.5 w-12 overflow-hidden rounded-full bg-graphite-800"><span className="block h-full rounded-full bg-chart-2" style={{ width: `${Math.min(1, v) * 100}%` }} /></span>
      <span className="w-12">{pctf(v)}</span>
    </span>
  )
}

// ── one clip: timeline, player, alerts ──────────────────────────────────────

function ClipDetail({ ctx, clip, r, rule, query, seekRef, onClose }: { ctx: VeaContext; clip: Clip; r: Report; rule: Rule; query: URLSearchParams; seekRef: React.MutableRefObject<number | null>; onClose: () => void }) {
  const player = useRef<HTMLVideoElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [t, setT] = useState(0)
  const frames = useQuery({ queryKey: ["vea-frames", ctx.pk, clip.video_id], queryFn: () => veaGet<FrameBoxes>(ctx.urls.frames, new URLSearchParams({ video: String(clip.video_id) })), staleTime: Infinity })
  // The strip's series depends on the class and size filters and the stride only.
  const tq = new URLSearchParams({ video: String(clip.video_id), conf: "0", min_area: String(rule.min_area) })
  if (rule.per_track) tq.set("count", "tracks")
  for (const k of ["classes", "stride"]) { const v = query.get(k); if (v) tq.set(k, v) }
  const timeline = useQuery({ queryKey: ["vea-timeline", ctx.pk, tq.toString()], queryFn: () => veaGet<ClipTimeline>(ctx.urls.timeline, tq), placeholderData: keepPreviousData, staleTime: 5 * 60_000 })
  const ruleRef = useRef(rule)
  ruleRef.current = rule
  const classesRef = useRef(r.classes)
  classesRef.current = r.classes

  const seek = (s: number, play = false) => {
    const v = player.current
    if (!v) return
    const go = () => { v.currentTime = Math.max(0, s); if (play) v.play().catch(() => {}) }
    // A clip just switched to has no duration yet; some browsers drop an early seek.
    if (v.readyState >= 1) go(); else v.addEventListener("loadedmetadata", go, { once: true })
  }
  useEffect(() => {
    if (seekRef.current != null) { seek(seekRef.current); seekRef.current = null }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  // Draw the stored boxes the rule counts over the player, frame by frame.
  useEffect(() => {
    const v = player.current, c = canvas.current
    if (!v || !c) return
    let handle = 0
    const fb = frames.data
    const colors = classesRef.current.map((_, i) => resolveColor(seriesColor(i)))
    function frameAt(time: number) {
      const fr = fb?.frames
      if (!fr?.length || time < fr[0][0]) return null
      let lo = 0, hi = fr.length - 1
      while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (fr[mid][0] <= time) lo = mid; else hi = mid - 1 }
      return time - fr[lo][0] <= fb!.interval * 1.5 + 0.05 ? fr[lo] : null
    }
    function draw() {
      const dpr = window.devicePixelRatio || 1
      const w = c!.clientWidth, h = c!.clientHeight
      if (c!.width !== Math.round(w * dpr)) c!.width = Math.round(w * dpr)
      if (c!.height !== Math.round(h * dpr)) c!.height = Math.round(h * dpr)
      const g = c!.getContext("2d")!
      g.setTransform(dpr, 0, 0, dpr, 0, 0)
      g.clearRect(0, 0, w, h)
      // The strip's cursor only needs a tenth of a second of precision.
      const now = Math.round(v!.currentTime * 10) / 10
      setT((prev) => (prev === now ? prev : now))
      const f = frameAt(v!.currentTime)
      if (!f || !v!.videoWidth) return
      // The video is letterboxed inside its element when aspect ratios differ.
      const scale = Math.min(w / v!.videoWidth, h / v!.videoHeight)
      const vw = v!.videoWidth * scale, vh = v!.videoHeight * scale
      const ox = (w - vw) / 2, oy = (h - vh) / 2
      const rl = ruleRef.current
      g.font = "12px 'JetBrains Mono', monospace"
      g.lineWidth = 2
      for (const [cls, conf, cx, cy, bw, bh] of f[1]) {
        if (conf < rl.conf || bw * bh < rl.min_area) continue
        if (rl.classes !== null && !rl.classes.includes(cls)) continue
        const color = colors[classesRef.current.indexOf(cls)] ?? "#ccc"
        const x0 = ox + (cx - bw / 2) * vw, y0 = oy + (cy - bh / 2) * vh
        g.strokeStyle = color
        g.strokeRect(x0, y0, bw * vw, bh * vh)
        const label = `${cls} ${conf.toFixed(2)}`
        const tw = g.measureText(label).width + 8
        const ly = y0 > 18 ? y0 - 18 : y0
        g.fillStyle = "rgba(0,0,0,0.72)"
        g.fillRect(x0, ly, tw, 17)
        g.fillStyle = "#fff"
        g.fillText(label, x0 + 4, ly + 13)
      }
    }
    const rvfc = typeof v.requestVideoFrameCallback === "function"
    const tick = () => { draw(); if (rvfc) handle = v.requestVideoFrameCallback(tick) }
    if (rvfc) handle = v.requestVideoFrameCallback(tick)
    else v.addEventListener("timeupdate", draw)
    v.addEventListener("seeked", draw)
    v.addEventListener("loadedmetadata", draw)
    window.addEventListener("resize", draw)
    draw()
    return () => {
      if (rvfc) v.cancelVideoFrameCallback(handle)
      else v.removeEventListener("timeupdate", draw)
      v.removeEventListener("seeked", draw)
      v.removeEventListener("loadedmetadata", draw)
      window.removeEventListener("resize", draw)
    }
  }, [frames.data, rule])

  const thumbQuery = (f: number) => { const q = ruleQuery(rule); q.set("video", String(clip.video_id)); q.set("f", String(f)); return q }

  return (
    <Section id="clip-detail" title={clip.name}
      note={clip.negative ? "negative: every alert is a false alarm" : clip.incidents ? "labelled" : "no ground truth on this clip"}
      aside={
        <span className="flex items-center gap-2">
          <Button variant="ghost" size="sm" asChild><Link to={`/video-segments/${clip.video_id}`}>Mark incidents <ArrowUpRight className="size-3.5" /></Link></Button>
          <Button variant="outline" size="sm" onClick={onClose}>Close</Button>
        </span>
      }>
      <div className={cn(PANEL, "p-3.5")}>
        <Strip clip={{ ...clip, timeline: timeline.data?.timeline ?? clip.timeline ?? [], error_times: timeline.data?.error_times ?? clip.error_times ?? [] }} conf={r.rule.conf} t={t} onSeek={(s) => seek(s)} />
        <div className="mt-3 grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
          <div className="relative overflow-hidden rounded-[4px] bg-black">
            <video ref={player} src={`${classicUrl(ctx.urls.stream)}?video=${clip.video_id}`} controls preload="metadata" playsInline className="block max-h-[62vh] w-full" />
            <canvas ref={canvas} aria-hidden className="pointer-events-none absolute inset-0 size-full" />
          </div>
          <div>
            <h3 className="label mb-2 text-[13px] font-bold uppercase tracking-[0.05em]">
              Alerts <span className="num ml-1 font-normal text-muted-foreground">{clip.events.length}</span>
            </h3>
            {!clip.events.length ? <p className="text-[12.5px] text-muted-foreground">No alerts on this clip under the current rule.</p> : (
              <ul className="grid max-h-[560px] grid-cols-2 gap-2 overflow-y-auto pr-1 sm:grid-cols-3 xl:grid-cols-2">
                {clip.events.map((e, i) => {
                  const truth = clip.incidents?.some((inc) => e.start <= inc.end && e.end >= inc.start)
                  return (
                    <li key={i}>
                      <button onClick={() => { seek(e.start - 1, true); player.current?.scrollIntoView({ behavior: "smooth", block: "center" }) }}
                        className="group block w-full overflow-hidden rounded-[4px] border border-graphite-800 bg-graphite-950 text-left text-[11.5px] hover:border-fluoro focus-visible:border-fluoro focus-visible:outline-none">
                        <span className="relative block">
                          <img loading="lazy" alt={`Alert ${i + 1} at ${clock(e.start)}`} src={`${classicUrl(ctx.urls.thumb)}?${thumbQuery(e.peak_f)}`} className="aspect-video w-full bg-black object-cover" />
                          <Play aria-hidden className="absolute bottom-1.5 right-1.5 size-4 text-white opacity-0 drop-shadow group-hover:opacity-100" />
                        </span>
                        <span className="block px-2 py-1.5 leading-snug">
                          <span className="flex items-baseline justify-between gap-2">
                            <span className="num"><span className="font-medium text-foreground">#{i + 1}</span> {clock(e.start)}–{clock(e.end)}</span>
                            {clip.negative ? <span className="text-state-err">false</span> : truth === true ? <span className="text-state-ok">real</span> : truth === false ? <span className="text-state-err">false</span> : null}
                          </span>
                          <span className="block truncate text-muted-foreground">{e.classes.join(", ") || "—"} · peak <span className="num">{e.peak.toFixed(2)}</span> · <span className="num">{(e.end - e.start).toFixed(1)} s</span></span>
                        </span>
                      </button>
                    </li>
                  )
                })}
              </ul>
            )}
          </div>
        </div>
      </div>
    </Section>
  )
}

/** Peak qualifying confidence along the clip, the threshold, alert events, labelled incidents and failed frames. */
function Strip({ clip, conf, t, onSeek }: { clip: Clip & { timeline: [number, number][]; error_times: number[] }; conf: number; t: number; onSeek: (s: number) => void }) {
  const hover = useHover()
  const span = clip.duration_s || 1
  const W = 1000, H = 100
  const x = (s: number) => (W * s) / span
  const y = (c: number) => H - 4 - (H - 14) * c
  const path = clip.timeline.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join("")
  const at = (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * span
  }
  return (
    <div>
      <div className="mb-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11.5px] text-muted-foreground">
        <span className="flex items-center gap-1.5"><span aria-hidden className="h-0.5 w-3 bg-chart-2" />peak confidence</span>
        <span className="flex items-center gap-1.5"><span aria-hidden className="h-0 w-3 border-t border-dashed border-tape" />threshold</span>
        <span className="flex items-center gap-1.5"><span aria-hidden className="h-2.5 w-3 bg-fluoro/30" />alert</span>
        {clip.incidents && <span className="flex items-center gap-1.5"><span aria-hidden className="h-1.5 w-3 bg-state-ok" />incident caught <span aria-hidden className="ml-1 h-1.5 w-3 bg-state-err" />missed</span>}
        {clip.error_times.length > 0 && <span className="flex items-center gap-1.5"><span aria-hidden className="h-2.5 w-px bg-state-err" />failed frame</span>}
        <span className="ml-auto">click to seek</span>
      </div>
      <div role="slider" tabIndex={0} aria-label="Clip timeline" aria-valuemin={0} aria-valuemax={span} aria-valuenow={t}
        className="relative h-[84px] cursor-pointer rounded-[3px] bg-graphite-950 outline-none focus-visible:ring-2 focus-visible:ring-fluoro"
        onClick={(e) => onSeek(at(e))}
        onKeyDown={(e) => { if (e.key === "ArrowRight") onSeek(Math.min(span, t + 1)); if (e.key === "ArrowLeft") onSeek(Math.max(0, t - 1)) }}
        onMouseMove={(e) => {
          const s = at(e)
          let best = clip.timeline[0]
          for (const p of clip.timeline) if (Math.abs(p[0] - s) < Math.abs((best?.[0] ?? 0) - s)) best = p
          const ev = clip.events.find((v) => s >= v.start && s <= v.end)
          const inc = clip.incidents?.find((v) => s >= v.start && s <= v.end)
          hover.show(e, (
            <>
              <div className="num">{clock(best?.[0] ?? s)}{best && <> · peak {best[1].toFixed(2)}</>}</div>
              {ev && <div className="text-fluoro">alert ({ev.classes.join(", ")})</div>}
              {inc && <div className={inc.caught ? "text-state-ok" : "text-state-err"}>labelled {inc.classes.join(", ")}: {inc.caught ? `caught after ${secs(inc.latency)}` : "missed"}</div>}
            </>
          ))
        }}
        onMouseLeave={hover.hide}>
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="absolute inset-0 size-full">
          {clip.events.map((e, i) => <rect key={i} x={x(e.start)} y={0} height={H} width={Math.max(1.5, x(e.end) - x(e.start))} fill="var(--fluoro)" opacity={0.28} />)}
          {(clip.incidents ?? []).map((inc, i) => <rect key={i} x={x(inc.start)} y={0} height={7} width={Math.max(1.5, x(inc.end) - x(inc.start))} fill={inc.caught ? "var(--state-ok)" : "var(--state-err)"} />)}
          {clip.error_times.map((s, i) => <line key={i} x1={x(s)} x2={x(s)} y1={H - 10} y2={H} stroke="var(--state-err)" vectorEffect="non-scaling-stroke" />)}
          {path && <path d={path} fill="none" stroke="var(--chart-2)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />}
          <line x1={0} x2={W} y1={y(conf)} y2={y(conf)} stroke="var(--tape)" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
          <line x1={x(t)} x2={x(t)} y1={0} y2={H} stroke="var(--foreground)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
        </svg>
      </div>
      <div className="num mt-1 flex justify-between text-[10.5px] text-muted-foreground"><span>0:00</span><span>{clock(clip.duration_s)}</span></div>
    </div>
  )
}
