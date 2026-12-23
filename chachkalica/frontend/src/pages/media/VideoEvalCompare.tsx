import { useEffect, useState } from "react"
import { Link, useSearchParams } from "react-router"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { ArrowLeftRight, ArrowUpRight } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { useNav } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { HoverLayer } from "@/components/visual/Hover"
import { niceMax, Plot } from "@/pages/videos/Plot"
import { clock, hours, pctf, rate, secs, seriesColor, veaGet, withSection, type Compare } from "@/pages/videos/veaApi"
import { SectionBar } from "@/pages/videos/SectionBar"
import { PANEL, resourceRoute, type ClipRow, type CompareCtx, type CompareData, type CompareRules, type RuleSearch, type RunCard, type SearchHit } from "./mediaApi"

/** A and B by identity, not by which is better: cyan and violet, clear of the ok/err delta colours. */
const COLOR = { a: "var(--chart-2)", b: "var(--chart-4)" } as const

type Rule = { conf_a: number; conf_b: number; k: number; n: number; gap: number; min_area: number; classes: string[] | null; gt: string }

function ruleQuery(ctx: CompareCtx, r: Rule): URLSearchParams {
  const p = new URLSearchParams({
    a: String(ctx.a.pk), b: String(ctx.b.pk), conf_a: r.conf_a.toFixed(3), conf_b: r.conf_b.toFixed(3),
    k: String(r.k), n: String(r.n), gap: String(r.gap), min_area: String(r.min_area),
  })
  if (r.classes !== null) p.set("classes", r.classes.join(","))
  if (r.gt) p.set("gt", r.gt)
  return p
}

function ruleFromParams(p: URLSearchParams, ctx: CompareCtx): Rule {
  const f = (k: string, d: number) => { const v = parseFloat(p.get(k) ?? ""); return Number.isFinite(v) ? v : d }
  const gt = p.has("gt") ? p.get("gt")! : (ctx.gt_choices[0]?.value ?? "")
  return {
    conf_a: f("conf_a", ctx.a.score_threshold),
    conf_b: f("conf_b", ctx.b.score_threshold),
    k: Math.max(1, Math.round(f("k", 1))),
    n: Math.max(1, Math.round(f("n", 1))),
    gap: f("gap", 0),
    min_area: f("min_area", 0),
    classes: p.has("classes") ? p.get("classes")!.split(",").filter(Boolean) : null,
    gt: ctx.gt_choices.some((c) => c.value === gt) ? gt : "",
  }
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value)
  useEffect(() => { const h = setTimeout(() => setV(value), ms); return () => clearTimeout(h) }, [value, ms])
  return v
}

/**
 * Two video evals of the same clips, head to head (classic
 * `videos/videoevalrun/compare/`). A shell over the classic `compare/data/`
 * endpoint (videos.services.video_compare), re-asked as the shared rule
 * changes; the rule lives in the query string, so a view is a link.
 * `?ids=x,y` (from the list action) orders the pair like the action: the
 * older run is A.
 */
export function VideoEvalCompare() {
  const [params, setParams] = useSearchParams()
  const ids = params.get("ids")
  const key = ids ? `ids=${ids}` : `a=${params.get("a") ?? ""}&b=${params.get("b") ?? ""}`
  const q = useQuery({
    queryKey: ["media-compare", key],
    queryFn: () => api.get<CompareCtx>(`/api/media/video-evals/compare?${key}`),
    staleTime: 60_000,
  })
  // Settle an ?ids= link into the a/b form the rest of the page (and the classic page) speaks.
  useEffect(() => {
    if (ids && q.data) setParams((p) => { const n = new URLSearchParams(p); n.delete("ids"); n.set("a", String(q.data.a.pk)); n.set("b", String(q.data.b.pk)); return n }, { replace: true })
  }, [ids, q.data, setParams])
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data || ids) return <TableSkeleton />
  return <HoverLayer><Page key={key} ctx={q.data} /></HoverLayer>
}

function Page({ ctx }: { ctx: CompareCtx }) {
  const { data: areas } = useNav()
  const [params, setParams] = useSearchParams()
  const [draft, setDraft] = useState<Rule>(() => ruleFromParams(params, ctx))
  const rule = useDebounced(draft, 200)
  // The section (clips, stride) rides along, so the URL rewrite below keeps it.
  const query = withSection(ruleQuery(ctx, rule), params)
  const ok = ctx.problems.length === 0

  useEffect(() => {
    setParams((cur) => {
      const n = new URLSearchParams(query)
      if (!rule.gt) n.set("gt", "")
      for (const k of ["cmp", "cmpm", "cmps", "srn"]) { const v = cur.get(k); if (v != null) n.set(k, v) }
      return n.toString() === cur.toString() ? cur : n
    }, { replace: true })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query.toString()])

  const data = useQuery({
    queryKey: ["media-compare-data", query.toString()],
    queryFn: () => veaGet<CompareData>(ctx.urls.data, query),
    placeholderData: keepPreviousData,
    enabled: ok,
  })
  const d = data.data
  const evals = resourceRoute(areas, "videos.videoevalrun", "video")
  const swap = new URLSearchParams({ a: String(ctx.b.pk), b: String(ctx.a.pk), conf_a: rule.conf_b.toFixed(3), conf_b: rule.conf_a.toFixed(3), k: String(rule.k), n: String(rule.n), gap: String(rule.gap), min_area: String(rule.min_area), gt: rule.gt })
  if (rule.classes !== null) swap.set("classes", rule.classes.join(","))

  /** That run's alerts page on one clip, under this side's half of the rule. */
  const clipLink = (side: "a" | "b", videoId: number) => {
    const p = new URLSearchParams({ clip: String(videoId), conf: (side === "a" ? rule.conf_a : rule.conf_b).toFixed(3), k: String(rule.k), n: String(rule.n), gap: String(rule.gap), min_area: String(rule.min_area), gt: rule.gt })
    if (rule.classes !== null) p.set("classes", rule.classes.join(","))
    return `/video-evals/${ctx[side].pk}?${p}`
  }

  return (
    <>
      <PageHeader
        title="Head to head"
        crumbs={[{ label: "Video", to: "/video" }, { label: "Video evals", to: evals }, { label: `#${ctx.a.pk} vs #${ctx.b.pk}` }]}
        meta={ok ? (
          <>
            <span>both on <span className="text-graphite-200">{ctx.a.test_set || "the same clips"}</span></span>
            <span>compared over <span className="num text-graphite-200">{ctx.common_clips}</span> clip{ctx.common_clips === 1 ? "" : "s"} both scored</span>
            <span>every delta is B − A; <span className="text-state-ok">B better</span> / <span className="text-state-err">A better</span></span>
          </>
        ) : undefined}
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={classicUrl(ctx.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button variant="outline" size="sm" asChild><Link to={`/video-evals/compare?${swap}`} replace><ArrowLeftRight className="size-3.5" />Swap A and B</Link></Button>
          </>
        }
      />

      <div className="mb-5 grid grid-cols-1 items-stretch gap-3 md:grid-cols-[1fr_auto_1fr]">
        <Side side="a" run={ctx.a} />
        <span className="label hidden self-center text-[15px] font-bold uppercase text-muted-foreground md:block">vs</span>
        <Side side="b" run={ctx.b} />
      </div>

      {!ok ? (
        <div role="alert" className="rounded-md border border-state-err/40 bg-state-err/5 px-4 py-3 text-[13.5px] text-graphite-200">
          <p className="mb-1.5 font-medium text-foreground">These two runs cannot be put head to head:</p>
          <ul className="list-disc space-y-1 pl-5">{ctx.problems.map((p) => <li key={p}>{p}</li>)}</ul>
          <Button variant="outline" size="sm" className="mt-3" asChild><Link to={evals}>Back to video evals</Link></Button>
        </div>
      ) : (
        <div className="flex flex-col gap-6">
          <SectionBar clips={ctx.clips ?? []} strides={[ctx.a.frame_stride, ctx.b.frame_stride]} />
          {ctx.warnings.filter((w) => !(params.get("stride") && /different frames/.test(w))).map((w) => (
            <div key={w} role="note" className="rounded-md border border-state-warn/40 bg-state-warn/5 px-4 py-2.5 text-[13px] text-graphite-200">{w}</div>
          ))}
          <RulePanel ctx={ctx} draft={draft} setDraft={setDraft} d={d} error={data.error as Error | null} />
          {!d ? <Skeleton className="h-40" /> : (
            <div className={cn("flex flex-col gap-6 transition-opacity", data.isFetching && "opacity-70")}>
              <div role="status" className="band rounded-md px-4 py-3 text-[15px] font-semibold">{d.overview.verdict}</div>
              <Overview d={d} />
              <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
                <SweepChart d={d} setConf={(side, c) => setDraft((r) => ({ ...r, [side === "a" ? "conf_a" : "conf_b"]: c }))} />
                <CatchChart d={d} setConf={(side, c) => setDraft((r) => ({ ...r, [side === "a" ? "conf_a" : "conf_b"]: c }))} />
              </div>
              <CompareRulesChart ctx={ctx} rule={rule} setDraft={setDraft} />
              {d.incidents && <Incidents d={d} clipLink={clipLink} />}
              {d.tracks && d.labelled_kind === "tracks" && <Tracks d={d} />}
              <Clips rows={d.clip_rows} clipLink={clipLink} />
            </div>
          )}
        </div>
      )}
    </>
  )
}

function Side({ side, run }: { side: "a" | "b"; run: RunCard }) {
  return (
    <div className={cn(PANEL, "px-4 py-3")}>
      <div className="label flex items-center gap-2 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">
        <span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: COLOR[side] }} />
        {side === "a" ? "A · baseline" : "B · challenger"}
      </div>
      <div className="mt-1 truncate text-[15px] font-semibold text-foreground" title={run.model_label}>{run.model_label}</div>
      <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px] text-muted-foreground">
        <span className="num">[{run.pipeline}]</span>
        <span className="num">run #{run.pk}</span>
        <span>every <span className="num">{run.frame_stride}</span> frame(s)</span>
        <StatusBadge status={run.status} detail={run.status_display} />
        <Link to={`/video-evals/${run.pk}`} className="text-graphite-200 underline decoration-graphite-600 underline-offset-2 hover:text-foreground">alerts page</Link>
      </div>
    </div>
  )
}

function Section({ title, note, children }: { title: string; note?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section aria-label={title}>
      <div className="mb-2.5 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="label text-[17px] font-bold uppercase tracking-[0.03em]">{title}</h2>
        {note && <span className="max-w-[90ch] text-[12.5px] text-muted-foreground">{note}</span>}
      </div>
      {children}
    </section>
  )
}

// ── the shared rule ─────────────────────────────────────────────────────────

function RulePanel({ ctx, draft, setDraft, d, error }: { ctx: CompareCtx; draft: Rule; setDraft: React.Dispatch<React.SetStateAction<Rule>>; d?: CompareData; error: Error | null }) {
  const set = (patch: Partial<Rule>) => setDraft((r) => ({ ...r, ...patch }))
  const [classes, setClasses] = useState<string[]>([])
  // Keep the widest class list seen, so unticking every class doesn't hide the boxes.
  useEffect(() => { if (d && d.classes.length > classes.length) setClasses(d.classes) }, [d, classes.length])
  const w = d?.rules.a.window_s
  const slider = "h-1.5 w-full cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]"
  const field = "label mb-1.5 flex items-baseline justify-between gap-2 text-[12px] font-bold uppercase tracking-[0.05em] text-muted-foreground"
  const val = "num text-[14px] normal-case tracking-normal text-foreground"
  const numIn = "num h-7 w-14 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[13px]"
  return (
    <Section title="Alert rule" note="one rule for both models: the same k-of-n window, merge gap, minimum box area and classes. Only the confidence is set per model, since two models' confidences are not on the same scale; each starts at that run's own threshold.">
      <div className={cn(PANEL, "px-4 py-3.5")}>
        <div className="grid grid-cols-1 gap-x-8 gap-y-4 sm:grid-cols-2 xl:grid-cols-5">
          {(["a", "b"] as const).map((side) => {
            const k = side === "a" ? "conf_a" : "conf_b"
            return (
              <label key={side} className="block">
                <span className={field}>
                  <span className="flex items-center gap-1.5"><span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: COLOR[side] }} />{side.toUpperCase()} confidence ≥</span>
                  <span className={val}>{draft[k].toFixed(2)}</span>
                </span>
                <input type="range" min={ctx[side].prediction_floor} max={0.99} step={0.01} value={draft[k]} className={slider}
                  onChange={(e) => set({ [k]: Number(e.target.value) })} aria-label={`${side.toUpperCase()} confidence threshold`} />
              </label>
            )
          })}
          <div>
            <span className={field}>k of n frames {w != null && <span className="num normal-case tracking-normal text-graphite-200">{w.toFixed(2)} s</span>}</span>
            <span className="flex items-center gap-2 text-[13px] text-muted-foreground">
              <input type="number" min={1} value={draft.k} className={numIn} aria-label="k" onChange={(e) => set({ k: Math.max(1, Number(e.target.value) || 1) })} />
              of
              <input type="number" min={1} value={draft.n} className={numIn} aria-label="n" onChange={(e) => set({ n: Math.max(1, Number(e.target.value) || 1) })} />
            </span>
          </div>
          <label className="block">
            <span className={field}>Merge closer than <span className={val}>{draft.gap ? `${draft.gap} s` : "off"}</span></span>
            <input type="range" min={0} max={30} step={0.5} value={draft.gap} className={slider} onChange={(e) => set({ gap: Number(e.target.value) })} aria-label="Merge gap in seconds" />
          </label>
          <label className="block">
            <span className={field}>Min box area <span className={val}>{draft.min_area ? `${(100 * draft.min_area).toFixed(2)}%` : "any"}</span></span>
            <input type="range" min={0} max={0.1} step={0.0005} value={draft.min_area} className={slider} onChange={(e) => set({ min_area: Number(e.target.value) })} aria-label="Minimum box area, share of the frame" />
          </label>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-graphite-800 pt-3 text-[12.5px]">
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
            <select value={draft.gt} onChange={(e) => set({ gt: e.target.value })} className="h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]">
              <option value="">none: alerts and negative clips only</option>
              {ctx.gt_choices.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </select>
          </label>
          {!ctx.gt_choices.length && <span className="text-[12px] text-muted-foreground">Mark incidents on the clips or label the test set in Label Studio to compare catches, not just false alarms.</span>}
        </div>
        {error && <p role="alert" className="mt-2 text-[12.5px] text-state-err">{error.message}</p>}
      </div>
    </Section>
  )
}

// ── numbers ─────────────────────────────────────────────────────────────────

const deltaTone = (better: "a" | "b" | null) => (better === "b" ? "text-state-ok font-semibold" : better === "a" ? "text-state-err font-semibold" : "text-muted-foreground")
const TH = "label whitespace-nowrap border-b border-graphite-800 px-3 py-2 text-left text-[12px] font-semibold uppercase tracking-[0.04em] text-muted-foreground"
const TD = "border-b border-graphite-850 px-3 py-1.5"

function Overview({ d }: { d: CompareData }) {
  return (
    <Section title="Overview">
      <div className={cn(PANEL, "overflow-x-auto")}>
        <table className="w-full border-collapse text-[13px]" aria-label="Overview, A against B">
          <thead><tr><th className={TH}>Metric</th><th className={cn(TH, "text-right")}>A</th><th className={cn(TH, "text-right")}>B</th><th className={cn(TH, "text-right")}>Δ (B − A)</th></tr></thead>
          <tbody>
            {d.overview.rows.map((r) => (
              <tr key={r.key} className="last:[&>td]:border-0">
                <td className={TD}>{r.label}</td>
                <td className={cn(TD, "num text-right")}>{r.a_text}</td>
                <td className={cn(TD, "num text-right")}>{r.b_text}</td>
                <td className={cn(TD, "num text-right", deltaTone(r.better))}>{r.delta_text}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}

function Figure({ title, note, children }: { title: string; note: string; children: React.ReactNode }) {
  return (
    <figure className={cn(PANEL, "px-3.5 pb-3 pt-3")}>
      <figcaption className="mb-2">
        <span className="label block text-[13px] font-bold uppercase tracking-[0.05em]">{title}</span>
        <span className="text-[12px] text-muted-foreground">{note}</span>
      </figcaption>
      <div className="mb-1 flex gap-4 text-[12px] text-graphite-200">
        {(["a", "b"] as const).map((s) => (
          <span key={s} className="flex items-center gap-1.5"><span aria-hidden className="h-0.5 w-4" style={{ background: COLOR[s] }} />{s.toUpperCase()}</span>
        ))}
        <span className="flex items-center gap-1.5 text-muted-foreground"><span aria-hidden className="size-2.5 rounded-full border-2 border-graphite-950 bg-graphite-400" />current confidence</span>
      </div>
      {children}
    </figure>
  )
}

const Empty = ({ children }: { children: React.ReactNode }) => <p className="py-10 text-center text-[12.5px] text-muted-foreground">{children}</p>
const near = <T extends { conf: number }>(list: T[], conf: number) => list.find((p) => Math.abs(p.conf - conf) < 1e-6)

function SweepChart({ d, setConf }: { d: CompareData; setConf: (side: "a" | "b", c: number) => void }) {
  const sides = ["a", "b"] as const
  return (
    <Figure title="False alarms per hour against confidence" note="Negative clips only, under the shared rule. Lower is better; click a line to move that model's confidence.">
      {!d.negative_hours ? (
        <Empty>No negative clips in these runs, so false alarms per hour cannot be measured. Mark clips without the target objects as negative.</Empty>
      ) : (
        <Plot
          ariaLabel="False alarms per hour against confidence, A and B"
          series={sides.map((s) => ({ key: s, label: s.toUpperCase(), color: COLOR[s], points: d.sweep[s].map((p) => ({ x: p.conf, y: p.per_hour })) }))}
          x={[Math.min(d.floor.a, d.floor.b), 1]} xLabel="confidence threshold" yLabel="false alarms per hour"
          marks={sides.flatMap((s) => { const p = near(d.sweep[s], d.rules[s].conf); return p && p.per_hour != null ? [{ x: p.conf, y: p.per_hour, color: COLOR[s] }] : [] })}
          tip={(si, i) => { const s = sides[si]; const p = d.sweep[s][i]; return <><div className="num">{s.toUpperCase()} at confidence ≥ {p.conf.toFixed(2)}</div><div className="num">{rate(p.per_hour)} / hour <span className="text-muted-foreground">({p.false_alarms} events)</span></div></> }}
          onPick={(si, i) => setConf(sides[si], d.sweep[sides[si]][i].conf)}
        />
      )}
    </Figure>
  )
}

function CatchChart({ d, setConf }: { d: CompareData; setConf: (side: "a" | "b", c: number) => void }) {
  const sides = ["a", "b"] as const
  const op = d.operating
  const pts = (s: "a" | "b") => (op?.[s] ?? []).filter((p) => p.per_hour != null && p.event_recall != null)
  const xMax = niceMax(Math.max(0.01, ...sides.flatMap((s) => pts(s).map((p) => p.per_hour!))) * 1.05)
  return (
    <Figure title="Catch rate against false alarms" note="One point per confidence: incidents caught against false alarms per hour over all quiet footage. Up and to the left is better at any setting.">
      {!op ? <Empty>Pick a ground truth above to compare catch rates.</Empty>
        : !pts("a").length && !pts("b").length ? <Empty>No labelled incidents or quiet footage to score against.</Empty>
        : (
          <Plot
            ariaLabel="Incidents caught against false alarms per hour, A and B"
            series={sides.map((s) => ({ key: s, label: s.toUpperCase(), color: COLOR[s], points: pts(s).map((p) => ({ x: p.per_hour!, y: p.event_recall })) }))}
            x={[0, xMax]} yMax={1} xLabel="false alarms per hour (all quiet footage)" yLabel="incidents caught"
            yFmt={(v) => `${Math.round(100 * v)}%`}
            marks={sides.flatMap((s) => { const p = near(op[s], d.rules[s].conf); return p && p.per_hour != null && p.event_recall != null ? [{ x: p.per_hour, y: p.event_recall, color: COLOR[s] }] : [] })}
            tip={(si, i) => { const s = sides[si]; const p = pts(s)[i]; return <div className="num">{s.toUpperCase()} at ≥ {p.conf.toFixed(2)}: {pctf(p.event_recall)} caught, {rate(p.per_hour)} false alarms / hour</div> }}
            onPick={(si, i) => setConf(sides[si], pts(sides[si])[i].conf)}
          />
        )}
    </Figure>
  )
}

// ── k-of-n rules, both models ───────────────────────────────────────────────

type CmpMetric = "per_hour" | "alert_share" | "recall" | "roc"
const CMP: Record<CmpMetric, { label: string; y: string; share?: boolean; truth?: boolean }> = {
  per_hour: { label: "false alarm events / hour", y: "false alarm events per hour" },
  alert_share: { label: "false alerting time", y: "% of quiet footage spent alerting" },
  recall: { label: "incidents caught", y: "incidents caught", share: true, truth: true },
  roc: { label: "caught vs false alarms", y: "incidents caught", share: true, truth: true },
}
type CmpSides = "ab" | "a" | "b"
const SIDES_SHOWN: Record<CmpSides, ("a" | "b")[]> = { ab: ["a", "b"], a: ["a"], b: ["b"] }
/** B's curves are dashed; colour is the rule, so one rule reads as one hue under both models. */
const DASH = { a: undefined, b: "6 4" } as const

type Variant = Compare["variants"][number]
const variantLabel = (v: Variant) =>
  `${v.k} of ${v.n}${v.window_s != null ? ` (${v.window_s.toFixed(2)} s)` : ""}${v.gap ? `, gap ${v.gap} s` : ""}`

const hitLabel = (h: SearchHit) =>
  `${h.k} of ${h.n}${h.window_s != null ? ` (${h.window_s.toFixed(2)} s)` : ""}${h.gap ? `, gap ${h.gap} s` : ""}`
const SEARCH_NS = [10, 15, 20, 30]

/**
 * Each model's best setting with no false alarm, searched on the server over
 * every k ≤ n ≤ max_n at every sweep confidence (``compare/best/``) — not just
 * the rules drawn on the chart. The shared gap, classes and box size are held.
 */
function BestSettings({ ctx, rule, sides, setDraft }: { ctx: CompareCtx; rule: Rule; sides: ("a" | "b")[]; setDraft: React.Dispatch<React.SetStateAction<Rule>> }) {
  const [params, setParams] = useSearchParams()
  const maxN = Number(params.get("srn") ?? 20) || 20
  const [open, setOpen] = useState(false)
  const q = withSection(ruleQuery(ctx, rule), params)
  q.set("max_n", String(maxN))
  // The confidences are what the search varies, so they stay out of the key.
  q.delete("conf_a"); q.delete("conf_b")
  const res = useQuery({
    queryKey: ["media-compare-best", q.toString()],
    queryFn: () => veaGet<{ a: RuleSearch; b: RuleSearch }>(ctx.urls.best, q),
    placeholderData: keepPreviousData,
    staleTime: 5 * 60_000,
  })
  const d = res.data
  const use = (side: "a" | "b", h: SearchHit) => setDraft((r) => ({ ...r, k: h.k, n: h.n, [side === "a" ? "conf_a" : "conf_b"]: h.conf }))
  const truth = d?.a.has_truth
  return (
    <div className="mt-3 border-t border-graphite-800 pt-3">
      <div className="mb-1.5 flex flex-wrap items-center gap-x-3 gap-y-1">
        <p className="label text-[12px] font-bold uppercase tracking-[0.05em] text-muted-foreground">
          Best setting {truth === false ? "· most sensitive with no false alarm" : "· most incidents caught with no false alarm"}
        </p>
        <label className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
          searching every k of n up to n =
          <select value={maxN} onChange={(e) => setParams((cur) => { const n = new URLSearchParams(cur); if (e.target.value === "20") n.delete("srn"); else n.set("srn", e.target.value); return n }, { replace: true })}
            className="num h-6 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1 text-[12px] text-foreground">
            {SEARCH_NS.map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <span className="num text-[12px] text-muted-foreground">
          {res.isFetching ? "searching…" : d ? `${d.a.rules_tried} rules × ${d.a.confidences} confidences per model` : ""}
        </span>
        {d && <button type="button" onClick={() => setOpen((o) => !o)} className="ml-auto text-[12px] text-graphite-200 underline decoration-graphite-600 underline-offset-2 hover:text-foreground">{open ? "hide runners-up" : "show runners-up"}</button>}
      </div>
      {res.error && <p role="alert" className="mb-2 text-[12.5px] text-state-err">{(res.error as Error).message}</p>}
      {!d ? <Skeleton className="h-12" /> : (
        <ul className={cn("flex flex-col gap-2 text-[13px] transition-opacity", res.isFetching && "opacity-60")}>
          {sides.map((side) => {
            const s = d[side]
            const silent = s.best.length > 0
            const hits = silent ? s.best : s.fewest
            const top = hits[0]
            return (
              <li key={side}>
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                  <span className="flex items-center gap-1.5 font-semibold"><span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: COLOR[side] }} />{side.toUpperCase()}</span>
                  {!top || !s.quiet_hours ? <span className="text-muted-foreground">no quiet footage to measure false alarms on</span> : (
                    <>
                      <span className="num text-foreground">{hitLabel(top)} at confidence ≥ {top.conf.toFixed(2)}</span>
                      <HitNumbers h={top} truth={s.has_truth} silent={silent} />
                      <Button variant="outline" size="sm" className="h-6 px-2 text-[12px]" onClick={() => use(side, top)}>Use</Button>
                    </>
                  )}
                </div>
                {open && hits.length > 1 && (
                  <ol start={2} className="mt-1 ml-5 flex list-decimal flex-col gap-0.5 text-[12.5px] text-muted-foreground">
                    {hits.slice(1).map((h) => (
                      <li key={`${h.k}/${h.n}@${h.conf}`}>
                        <button type="button" onClick={() => use(side, h)} className="text-left hover:text-foreground">
                          <span className="num text-graphite-200">{hitLabel(h)} at ≥ {h.conf.toFixed(2)}</span> <HitNumbers h={h} truth={s.has_truth} silent={silent} />
                        </button>
                      </li>
                    ))}
                  </ol>
                )}
              </li>
            )
          })}
        </ul>
      )}
      {d && (
        <p className="mt-1.5 text-[11.5px] text-muted-foreground">
          Every k of n up to n = {d.a.max_n} at every confidence, with the merge gap, classes and box size above; Use sets the shared k of n, so it changes B's rule too.
          Zero false alarms here is over {hours(d.a.quiet_hours)} of quiet footage, so a longer test set may still find some.
          {sides.some((side) => d[side].best[0]?.n === d.a.max_n) && " The best is at the edge of the search; try a larger n."}
        </p>
      )}
    </div>
  )
}

function HitNumbers({ h, truth, silent }: { h: SearchHit; truth: boolean; silent: boolean }) {
  return (
    <span className="num text-graphite-200">
      {truth && <>{pctf(h.event_recall)} caught ({h.caught}) · </>}
      {silent ? <span className="text-state-ok">0 false alarms</span> : <span className="text-state-warn">{rate(h.per_hour)} false alarms / h ({h.false_alarms}): no setting is silent</span>}
      {truth && h.median_latency != null && <> · median {secs(h.median_latency)} to detect</>}
    </span>
  )
}

/**
 * The alerts page's "Compare k-of-n rules", for A and B at once: the same rule
 * variants, each swept over confidence under both models (own endpoint
 * ``compare/rules/``, since it costs a sweep per variant per run).
 */
function CompareRulesChart({ ctx, rule, setDraft }: { ctx: CompareCtx; rule: Rule; setDraft: React.Dispatch<React.SetStateAction<Rule>> }) {
  const [params, setParams] = useSearchParams()
  const variants = params.get("cmp") ?? ctx.default_variants
  const metric = (params.get("cmpm") ?? "per_hour") as CmpMetric
  const shown = (params.get("cmps") ?? "ab") as CmpSides
  const patch = (k: string, v: string, dflt: string) =>
    setParams((cur) => { const n = new URLSearchParams(cur); if (v === dflt) n.delete(k); else n.set(k, v); return n }, { replace: true })

  const [text, setText] = useState(variants)
  const committed = useDebounced(text, 500)
  useEffect(() => { if (committed !== variants) patch("cmp", committed, ctx.default_variants) }, [committed]) // eslint-disable-line react-hooks/exhaustive-deps

  const q = withSection(ruleQuery(ctx, rule), params)
  q.set("variants", variants)
  const cmp = useQuery({
    queryKey: ["media-compare-rules", q.toString()],
    queryFn: () => veaGet<CompareRules>(ctx.urls.rules, q),
    placeholderData: keepPreviousData,
    staleTime: 60_000,
  })
  const d = cmp.data
  const m = CMP[metric] ?? CMP.per_hour
  let problem: string | null = null
  if (d) {
    if (!d.clips) problem = "Nothing to score: mark clips negative, or pick a ground truth above."
    else if (m.truth && !d.has_truth) problem = "Pick a ground truth above to see incidents caught."
    else if (m.truth && !d.a[0]?.incidents) problem = "No labelled incidents under these classes."
  }
  const yOf = (p: Variant["points"][number]) =>
    metric === "per_hour" ? p.per_hour : metric === "alert_share" ? (p.alert_share == null ? null : 100 * p.alert_share) : p.event_recall
  const ptsOf = (v: Variant) => v.points.filter((p) => metric !== "roc" || p.per_hour != null)

  // One series per (model, rule); `index` maps a series back to them.
  const index: { side: "a" | "b"; v: Variant }[] = []
  const series = d ? SIDES_SHOWN[shown].flatMap((side) => d[side].map((v, i) => {
    index.push({ side, v })
    return {
      key: `${side}:${v.k}/${v.n}@${v.gap}`, label: `${side.toUpperCase()} · ${variantLabel(v)}`,
      color: seriesColor(i), width: v.current ? 3.5 : 1.5, dash: DASH[side], dots: metric === "roc",
      points: ptsOf(v).map((p) => ({ x: metric === "roc" ? p.per_hour! : p.conf, y: yOf(p) })),
    }
  })) : []
  const xMax = metric === "roc" ? niceMax(Math.max(1, ...series.flatMap((s) => s.points.map((p) => p.x)))) : 1
  const marks = d ? SIDES_SHOWN[shown].flatMap((side) => {
    const p = d[side][0]?.points.find((pt) => Math.abs(pt.conf - d.conf[side]) < 1e-6)
    const y = p ? yOf(p) : null
    return p && y != null && (metric !== "roc" || p.per_hour != null) ? [{ x: metric === "roc" ? p.per_hour! : p.conf, y, color: COLOR[side] }] : []
  }) : []
  const seg = (on: boolean, disabled = false) =>
    cn("rounded-[3px] px-2.5 py-1", on ? "band-v bg-graphite-800 pl-3 text-foreground" : "text-graphite-200 hover:bg-graphite-850", disabled && "cursor-not-allowed opacity-40 hover:bg-transparent")

  return (
    <Section title="Compare k-of-n rules" note="the confidence sweep once per rule and per model, with the shared class and size filters above, over the clips both runs scored; click a point to use that rule and that model's confidence">
      <div className={cn(PANEL, "px-3.5 pb-3 pt-3")}>
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-[12.5px]">
          <label className="flex items-center gap-2">
            <span className="text-muted-foreground">Rules</span>
            <input value={text} onChange={(e) => setText(e.target.value)} spellCheck={false}
              className="num h-8 w-64 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]" aria-describedby="h2h-cmp-help" />
          </label>
          <div role="radiogroup" aria-label="Show" className="flex flex-wrap gap-1">
            {(Object.keys(CMP) as CmpMetric[]).map((k) => {
              const disabled = !!CMP[k].truth && !!d && !d.has_truth
              return <button key={k} role="radio" aria-checked={metric === k} disabled={disabled} onClick={() => patch("cmpm", k, "per_hour")} className={seg(metric === k, disabled)}>{CMP[k].label}</button>
            })}
          </div>
          <div role="radiogroup" aria-label="Models" className="flex gap-1">
            {(["ab", "a", "b"] as CmpSides[]).map((k) => (
              <button key={k} role="radio" aria-checked={shown === k} onClick={() => patch("cmps", k, "ab")} className={seg(shown === k)}>{k === "ab" ? "A and B" : `${k.toUpperCase()} only`}</button>
            ))}
          </div>
          <span className="num ml-auto text-[12px] text-muted-foreground">
            {cmp.isFetching ? "computing…" : d && !problem && d.a[0] ? `${d.clips} clip${d.clips === 1 ? "" : "s"} · ${hours(d.a[0].quiet_hours)} quiet${d.has_truth ? ` · ${d.a[0].incidents} incidents` : ""}` : ""}
          </span>
        </div>
        <p id="h2h-cmp-help" className="mb-3 max-w-[90ch] text-[12px] leading-relaxed text-muted-foreground">
          Write rules as <code className="num text-graphite-200">k/n</code>, or <code className="num text-graphite-200">k/n@gap</code> for a merge gap in seconds; the rule on screen is always drawn, thicker.
          Colour is the rule, A is solid and B dashed, so a dashed line under its solid twin means B does better on that rule.
          False alarm <em>events</em> can fall as the window grows, because a longer window merges nearby alerts and stretches some into a real incident; false alerting <em>time</em> shows how noisy a rule really is.
        </p>
        {cmp.error && <p role="alert" className="mb-2 text-[12.5px] text-state-err">{(cmp.error as Error).message}</p>}
        {!d ? <Skeleton className="h-72" /> : problem ? <Empty>{problem}</Empty> : (
          <div className={cn("transition-opacity", cmp.isFetching && "opacity-60")}>
            <ul className="mb-2 flex flex-wrap gap-x-4 gap-y-1">
              {d.a.map((v, i) => (
                <li key={`${v.k}/${v.n}@${v.gap}`} className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
                  <span aria-hidden className="w-4 rounded-full" style={{ background: seriesColor(i), height: v.current ? 3.5 : 1.5 }} />
                  <span className={v.current ? "text-foreground" : undefined}>{variantLabel(v)}{v.current && " · current"}</span>
                </li>
              ))}
              <li className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
                <svg aria-hidden width="16" height="4"><line x1="0" x2="16" y1="2" y2="2" stroke="var(--graphite-200)" strokeWidth="2" /></svg>A
                <svg aria-hidden width="16" height="4" className="ml-1.5"><line x1="0" x2="16" y1="2" y2="2" stroke="var(--graphite-200)" strokeWidth="2" strokeDasharray={DASH.b} /></svg>B
              </li>
              <li className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
                {(["a", "b"] as const).map((s) => <span key={s} aria-hidden className="size-2.5 rounded-full border-2 border-graphite-950" style={{ background: COLOR[s] }} />)}
                each model's current confidence
              </li>
            </ul>
            <Plot
              ariaLabel={`${m.y} for each k-of-n rule, A and B`}
              height={340}
              series={series}
              x={metric === "roc" ? [0, xMax] : [Math.min(d.floor.a, d.floor.b), 1]}
              yMax={m.share ? 1 : undefined}
              yFmt={m.share ? (v) => `${Math.round(v * 100)}%` : metric === "alert_share" ? (v) => `${+v.toFixed(1)}%` : undefined}
              xFmt={metric === "roc" ? (v) => String(+v.toFixed(1)) : undefined}
              xLabel={metric === "roc" ? "false alarm events per hour" : "confidence threshold"}
              yLabel={m.y}
              marks={marks}
              tip={(si, pi) => {
                const { side, v } = index[si]
                const p = ptsOf(v)[pi]
                return (
                  <>
                    <div className="font-medium"><span style={{ color: COLOR[side] }}>{side.toUpperCase()}</span> · {variantLabel(v)}</div>
                    <div className="num">confidence ≥ {p.conf.toFixed(2)}</div>
                    <div className="num">{rate(p.per_hour)} false alarms / h <span className="text-muted-foreground">({p.false_alarms})</span></div>
                    <div className="num">{pctf(p.alert_share)} of quiet time alerting</div>
                    {d.has_truth && p.event_recall != null && <div className="num">{pctf(p.event_recall)} caught</div>}
                    <div className="mt-1 text-fluoro">click to use this rule at {side.toUpperCase()}'s confidence</div>
                  </>
                )
              }}
              onPick={(si, pi) => {
                const { side, v } = index[si]
                const p = ptsOf(v)[pi]
                setDraft((r) => ({ ...r, k: v.k, n: v.n, gap: v.gap, [side === "a" ? "conf_a" : "conf_b"]: p.conf }))
              }}
            />
          </div>
        )}
        <BestSettings ctx={ctx} rule={rule} sides={SIDES_SHOWN[shown]} setDraft={setDraft} />
      </div>
    </Section>
  )
}

// ── tables ──────────────────────────────────────────────────────────────────

const OUTCOME = { only_b: "only B", only_a: "only A", both: "both", neither: "neither" } as const
const OUTCOME_TONE = { only_b: "bg-state-ok/15 text-state-ok", only_a: "bg-state-err/15 text-state-err", both: "bg-graphite-800 text-graphite-200", neither: "bg-graphite-800 text-muted-foreground" } as const

function OpenLinks({ id, clipLink }: { id: number; clipLink: (s: "a" | "b", id: number) => string }) {
  return (
    <span className="whitespace-nowrap">
      <Link to={clipLink("a", id)} className="text-graphite-200 underline decoration-graphite-600 underline-offset-2 hover:text-foreground">A</Link>
      <span className="text-muted-foreground"> · </span>
      <Link to={clipLink("b", id)} className="text-graphite-200 underline decoration-graphite-600 underline-offset-2 hover:text-foreground">B</Link>
    </span>
  )
}

function Incidents({ d, clipLink }: { d: CompareData; clipLink: (s: "a" | "b", id: number) => string }) {
  const inc = d.incidents!
  const tiles = [
    { l: "Caught by both", v: inc.both, tone: "" },
    { l: "Only B caught", v: inc.only_b, tone: "text-state-ok" },
    { l: "Only A caught", v: inc.only_a, tone: "text-state-err" },
    { l: "Missed by both", v: inc.neither, tone: "" },
  ]
  return (
    <Section title="Incidents, head to head" note="every labelled incident, caught or missed by each model; disagreements first. Open a clip on either model's alerts page.">
      <dl className="mb-2 grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-4">
        {tiles.map((t) => (
          <div key={t.l} className="bg-graphite-900 px-3.5 py-2.5">
            <dt className="label text-[11.5px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{t.l}</dt>
            <dd className={cn("num mt-0.5 text-[20px]", t.tone || "text-foreground")}>{t.v}</dd>
          </div>
        ))}
      </dl>
      <p className="mb-2 text-[12.5px] text-muted-foreground">{inc.total ? inc.chance_note : "No labelled incidents on these clips."}</p>
      {inc.rows.length > 0 && (
        <div className={cn(PANEL, "max-h-[380px] overflow-auto")}>
          <table className="w-full min-w-[760px] border-collapse text-[12.5px]" aria-label="Incidents, A against B">
            <thead className="sticky top-0 bg-graphite-900"><tr>
              <th className={TH}>Clip</th><th className={TH}>When</th><th className={TH}>Classes</th><th className={TH}>Outcome</th>
              <th className={cn(TH, "text-right")}>A detects after</th><th className={cn(TH, "text-right")}>B detects after</th><th className={TH}>Open</th>
            </tr></thead>
            <tbody>
              {inc.rows.map((r, i) => (
                <tr key={i}>
                  <td className={TD}>{r.clip}</td>
                  <td className={cn(TD, "num")}>{clock(r.start)}–{clock(r.end)}</td>
                  <td className={TD}>{r.classes.join(", ")}</td>
                  <td className={TD}><span className={cn("label rounded-[3px] px-1.5 py-0.5 text-[11.5px] font-semibold uppercase tracking-[0.04em]", OUTCOME_TONE[r.outcome])}>{OUTCOME[r.outcome]}</span></td>
                  <td className={cn(TD, "num text-right")}>{r.caught_a ? secs(r.latency_a) : <span className="text-state-err">missed</span>}</td>
                  <td className={cn(TD, "num text-right")}>{r.caught_b ? secs(r.latency_b) : <span className="text-state-err">missed</span>}</td>
                  <td className={TD}><OpenLinks id={r.video_id} clipLink={clipLink} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Section>
  )
}

function Tracks({ d }: { d: CompareData }) {
  const rows = d.tracks!
  return (
    <Section title="Tracks, head to head" note="each labelled object: the share of its visible frames each model found it on, biggest change first">
      <div className={cn(PANEL, "max-h-[380px] overflow-auto")}>
        <table className="w-full min-w-[820px] border-collapse text-[12.5px]" aria-label="Tracks, A against B">
          <thead className="sticky top-0 bg-graphite-900"><tr>
            <th className={TH}>Clip</th><th className={TH}>Track</th><th className={TH}>Appears</th>
            <th className={cn(TH, "text-right")}>A found</th><th className={cn(TH, "text-right")}>B found</th><th className={cn(TH, "text-right")}>Δ</th>
            <th className={cn(TH, "text-right")}>A first found after</th><th className={cn(TH, "text-right")}>B first found after</th>
          </tr></thead>
          <tbody>
            {!rows.length ? <tr><td colSpan={8} className="px-3 py-6 text-center text-muted-foreground">No labelled tracks.</td></tr> : rows.map((r) => (
              <tr key={`${r.video_id}:${r.number}`}>
                <td className={TD}>{r.clip}</td>
                <td className={TD}><span className="num text-muted-foreground">#{r.number}</span> {r.label}</td>
                <td className={cn(TD, "num")}>{clock(r.first_seen)}</td>
                <td className={cn(TD, "num text-right")}>{pctf(r.recall_a)}</td>
                <td className={cn(TD, "num text-right")}>{pctf(r.recall_b)}</td>
                <td className={cn(TD, "num text-right", deltaTone(r.delta > 0 ? "b" : r.delta < 0 ? "a" : null))}>{r.delta > 0 ? "+" : ""}{(100 * r.delta).toFixed(1)} pp</td>
                <td className={cn(TD, "num text-right")}>{secs(r.ttd_a)}</td>
                <td className={cn(TD, "num text-right")}>{secs(r.ttd_b)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}

function Clips({ rows, clipLink }: { rows: ClipRow[]; clipLink: (s: "a" | "b", id: number) => string }) {
  const dash = (v: number | null) => (v == null ? "—" : v)
  const signed = (a: number | null, b: number | null) => {
    if (a == null || b == null) return <td className={cn(TD, "num text-right text-muted-foreground")}>—</td>
    const delta = b - a
    return <td className={cn(TD, "num text-right", deltaTone(delta < 0 ? "b" : delta > 0 ? "a" : null))}>{delta > 0 ? "+" : ""}{delta}</td>
  }
  return (
    <Section title="Clips" note="alerts and false alarms per clip. On a clip that is neither negative nor labelled an alert may be real, so it is only counted.">
      <div className={cn(PANEL, "max-h-[480px] overflow-auto")}>
        <table className="w-full min-w-[880px] border-collapse text-[12.5px]" aria-label="Clips, A against B">
          <thead className="sticky top-0 bg-graphite-900"><tr>
            <th className={TH}>Clip</th><th className={TH}>Kind</th>
            <th className={cn(TH, "text-right")}>Alerts A</th><th className={cn(TH, "text-right")}>Alerts B</th>
            <th className={cn(TH, "text-right")}>False alarms A</th><th className={cn(TH, "text-right")}>B</th><th className={cn(TH, "text-right")}>Δ</th>
            <th className={cn(TH, "text-right")}>Caught A</th><th className={cn(TH, "text-right")}>B</th><th className={TH}>Open</th>
          </tr></thead>
          <tbody>
            {!rows.length ? <tr><td colSpan={10} className="px-3 py-6 text-center text-muted-foreground">No clips both runs scored.</td></tr> : rows.map((r) => (
              <tr key={r.video_id}>
                <td className={cn(TD, "font-medium text-foreground")}>{r.name}</td>
                <td className={TD}><span className={r.negative ? "text-tape" : r.labelled ? "text-state-ok" : "text-muted-foreground"}>{r.negative ? "negative" : r.labelled ? "labelled" : "unlabelled"}</span></td>
                <td className={cn(TD, "num text-right")}>{r.alerts_a}</td>
                <td className={cn(TD, "num text-right")}>{r.alerts_b}</td>
                <td className={cn(TD, "num text-right")}>{dash(r.false_a)}</td>
                <td className={cn(TD, "num text-right")}>{dash(r.false_b)}</td>
                {signed(r.false_a, r.false_b)}
                <td className={cn(TD, "num text-right")}>{r.incidents == null ? "—" : `${r.caught_a} / ${r.incidents}`}</td>
                <td className={cn(TD, "num text-right")}>{r.incidents == null ? "—" : `${r.caught_b} / ${r.incidents}`}</td>
                <td className={TD}><OpenLinks id={r.video_id} clipLink={clipLink} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}
