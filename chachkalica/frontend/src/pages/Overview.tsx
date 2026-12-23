import { Link, useNavigate } from "react-router"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { AlertTriangle } from "lucide-react"
import { useOverview } from "@/lib/overview"
import { routes, useMe } from "@/lib/nav"
import { api, getSection } from "@/lib/api"
import { ago, duration, pct } from "@/lib/format"
import type { Job, Overview as OverviewData, Summary } from "@/lib/types"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { HoverLayer, useHover } from "@/components/visual/Hover"
import { EvalMatrix } from "@/components/visual/BespokeViews"
import { statusFill } from "@/components/visual/scales"
import { RangePicker, rangePhrase, rangeStart, useStoredRange } from "@/components/visual/RangePicker"

const jobHref = (j: { area: string; route_key: string; route_pk: string | number }) => routes.detail(j.area, j.route_key, j.route_pk)

export function Overview() {
  const { data, error, isLoading, dataUpdatedAt } = useOverview()
  const { data: me } = useMe()
  const section = getSection()
  const sectionName = me?.sections.find((s) => s.slug === section)?.name

  if (error) return <ErrorPanel message={(error as Error).message} />
  if (isLoading || !data) return <TableSkeleton />

  return (
    <HoverLayer>
      <PageHeader
        title="Overview"
        meta={
          <>
            <span>{sectionName ? `Project ${sectionName}` : "All projects"}</span>
            <span>Updated <span className="num">{new Date(dataUpdatedAt).toLocaleTimeString("en-GB")}</span></span>
          </>
        }
      />
      <div className="flex flex-col gap-5">
        <Now live={data.live} last={data.finished[0]} />
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
          <Daily daily={data.daily} />
          <Health counts={data.counts} />
        </div>
        <Week timeline={data.timeline} />
        <ModelQuality />
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
          <Failures jobs={data.failed} />
          <Infra infra={data.infra} />
        </div>
      </div>
    </HoverLayer>
  )
}

function Card({ title, aside, children, className }: { title: string; aside?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <section aria-label={title} className={cn("rounded-md border border-graphite-800 bg-graphite-900 px-4 pb-4 pt-3", className)}>
      <h2 className="mb-3 flex items-baseline gap-3">
        <span className="label text-[13.5px] font-bold uppercase tracking-[0.05em]">{title}</span>
        {aside && <span className="ml-auto text-[12px] text-muted-foreground">{aside}</span>}
      </h2>
      {children}
    </section>
  )
}

/** What is happening right now: one tile per live job, the lead one in tape. */
function Now({ live, last }: { live: Job[]; last?: Job }) {
  if (live.length === 0) {
    return (
      <section aria-label="Running now" className="flex flex-wrap items-center gap-x-6 gap-y-2 rounded-md bg-graphite-900 px-5 py-4">
        <span className="flex items-baseline gap-2">
          <span className="num text-[34px] leading-none">0</span>
          <span className="label text-[13px] font-bold uppercase tracking-[0.05em] text-muted-foreground">running</span>
        </span>
        {last && (
          <Link to={jobHref(last)} className="flex min-w-0 items-center gap-2 text-[13.5px] text-graphite-200 hover:text-foreground">
            <span className="size-2 rounded-full bg-state-ok" aria-hidden />
            <span className="truncate">{last.label}</span>
            <span className="num shrink-0 text-muted-foreground">{ago(last.finished_at)}</span>
          </Link>
        )}
      </section>
    )
  }
  return (
    <section aria-label="Running now" className="grid grid-cols-1 gap-2 md:grid-cols-2 2xl:grid-cols-3">
      {live.slice(0, 6).map((j, i) => {
        const p = pct(j.done, j.total)
        const lead = i === 0 && j.status === "running"
        return (
          <Link key={`${j.key}:${j.pk}`} to={jobHref(j)}
            className={cn("relative flex flex-col gap-2 overflow-hidden rounded-md px-4 pb-4 pt-3", lead ? "band" : "bg-graphite-900 hover:bg-graphite-850")}>
            <span className="flex items-center gap-2">
              <span className={cn("label text-[12px] font-bold uppercase tracking-[0.06em]", lead ? "text-graphite-800" : "text-muted-foreground")}>{j.kind}</span>
              <span className={cn("ml-auto", lead && "[&_*]:!text-graphite-900")}><StatusBadge status={j.status} /></span>
            </span>
            <span className="truncate text-[15px] font-medium">{j.label}</span>
            <span className="flex items-baseline gap-3">
              <span className="num text-[28px] leading-none">{p !== null ? `${Math.round(p * 100)}%` : duration(j.started_at ?? j.created_at)}</span>
              <span className={cn("num text-[12px]", lead ? "text-graphite-700" : "text-muted-foreground")}>
                {p !== null ? `${j.done?.toLocaleString()} / ${j.total?.toLocaleString()} · ${duration(j.started_at ?? j.created_at)}` : "elapsed"}
              </span>
            </span>
            <span aria-hidden className={cn("absolute inset-x-0 bottom-0 h-1.5", lead ? "bg-graphite-950/15" : "bg-graphite-800")}>
              <span className={cn("block h-full", lead ? "bg-graphite-950" : "bg-fluoro", p === null && "pulse-run w-1/3")} style={p !== null ? { width: `${p * 100}%` } : undefined} />
            </span>
          </Link>
        )
      })}
    </section>
  )
}

/** Done and failed jobs per day, two weeks, stacked on one baseline. */
function Daily({ daily }: { daily: OverviewData["daily"] }) {
  const hover = useHover()
  const max = Math.max(1, ...daily.map((d) => d.done + d.failed))
  const done = daily.reduce((a, d) => a + d.done, 0)
  const failed = daily.reduce((a, d) => a + d.failed, 0)
  const fmt = (k: string) => new Date(k + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" })
  return (
    <Card title="Jobs finished · 14 days" aside={
      <span className="flex items-center gap-3">
        <span className="flex items-center gap-1.5"><span className="size-2 rounded-[2px] bg-state-ok" />done <span className="num text-foreground">{done}</span></span>
        <span className="flex items-center gap-1.5"><span className="size-2 rounded-[2px] bg-state-err" />failed <span className="num text-foreground">{failed}</span></span>
      </span>
    }>
      <div className="flex h-40 items-end gap-1.5" onMouseLeave={hover.hide}>
        {daily.map((d) => {
          const total = d.done + d.failed
          return (
            <div key={d.day} className="flex h-full flex-1 flex-col items-center justify-end gap-1"
              onMouseMove={(e) => hover.show(e, (
                <div>
                  <div className="num mb-1 text-muted-foreground">{fmt(d.day)}</div>
                  <div className="flex gap-3"><span>done <span className="num">{d.done}</span></span><span>failed <span className="num">{d.failed}</span></span></div>
                </div>
              ))}>
              {total > 0 && <span className="num text-[10.5px] text-muted-foreground">{total}</span>}
              <div className="flex w-full max-w-6 flex-col justify-end" style={{ height: `${(total / max) * 100}%` }}>
                {d.failed > 0 && <div className="w-full rounded-t-[4px] bg-state-err" style={{ height: `${(d.failed / total) * 100}%` }} />}
                {d.done > 0 && <div className={cn("w-full bg-state-ok", d.failed > 0 ? "mt-0.5" : "rounded-t-[4px]")} style={{ height: `${(d.done / total) * 100}%` }} />}
              </div>
              {total === 0 && <div className="h-px w-full max-w-6 bg-graphite-700" />}
            </div>
          )
        })}
      </div>
      <div className="num mt-1.5 flex justify-between text-[10.5px] text-muted-foreground">
        <span>{fmt(daily[0].day)}</span><span>{fmt(daily[Math.floor(daily.length / 2)].day)}</span><span>today</span>
      </div>
    </Card>
  )
}

/** Each job kind's week: share done vs failed, live count, on one scale. */
function Health({ counts }: { counts: OverviewData["counts"] }) {
  const rows = Object.entries(counts)
    .map(([key, c]) => ({ key, ...c, total: c.done_7d + c.failed_7d }))
    .filter((r) => r.total + r.live > 0)
    .sort((a, b) => b.total - a.total)
  const max = Math.max(1, ...rows.map((r) => r.total))
  return (
    <Card title="By kind · 7 days" aside="bar length = jobs, colour = outcome">
      {rows.length === 0 ? <p className="text-[13px] text-muted-foreground">No jobs this week.</p> : (
        <ul className="flex flex-col gap-2.5">
          {rows.map((r) => (
            <li key={r.key} className="grid grid-cols-[7.5rem_minmax(0,1fr)_3.5rem] items-center gap-3 text-[13px]">
              <span className="truncate">
                {r.kind}
                {r.live > 0 && <span className="num ml-1.5 text-[11.5px] text-fluoro">+{r.live}</span>}
              </span>
              <span aria-hidden className="flex h-3 gap-0.5" style={{ width: `${Math.max(4, (r.total / max) * 100)}%` }}>
                {r.done_7d > 0 && <span className="h-full rounded-l-[3px] bg-state-ok last:rounded-r-[3px]" style={{ flex: r.done_7d }} />}
                {r.failed_7d > 0 && <span className="h-full rounded-r-[3px] bg-state-err first:rounded-l-[3px]" style={{ flex: r.failed_7d }} />}
              </span>
              <span className="num text-right text-[12px]">
                {r.done_7d}{r.failed_7d > 0 && <span className="text-state-err"> / {r.failed_7d}</span>}
              </span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  )
}

/** The week as swimlanes: one lane per job kind, a dot per finished job, sized by how long it ran. */
function Week({ timeline }: { timeline: OverviewData["timeline"] }) {
  const hover = useHover()
  const navigate = useNavigate()
  if (timeline.length === 0) return null
  const end = Date.now()
  const start = end - 7 * 86400_000
  const lanes = [...new Set(timeline.map((t) => t.kind))]
  // Fixed size ramp: <1m, <10m, <1h, <6h, longer.
  const size = (s: number | null) => (s == null ? 8 : s < 60 ? 8 : s < 600 ? 11 : s < 3600 ? 14 : s < 21600 ? 18 : 23)
  const days = Array.from({ length: 8 }, (_, i) => start + i * 86400_000)
  return (
    <Card title="The week in jobs" aside={
      <span className="flex items-center gap-3">
        <span className="flex items-center gap-1.5"><span className="size-2 rounded-full bg-state-ok" />done</span>
        <span className="flex items-center gap-1.5"><span className="size-2 rounded-full bg-state-err" />failed</span>
        <span className="flex items-center gap-1.5"><span className="size-1.5 rounded-full bg-graphite-400" /><span className="size-3 rounded-full bg-graphite-400" />longer run</span>
      </span>
    }>
      <div className="grid grid-cols-[7.5rem_minmax(0,1fr)] gap-x-3" onMouseLeave={hover.hide}>
        {lanes.map((lane) => (
          <div key={lane} className="contents">
            <span className="flex h-9 items-center truncate text-[13px] text-graphite-200">{lane}</span>
            <div className="relative h-9 border-b border-graphite-850">
              {days.slice(1, -1).map((d) => (
                <span key={d} aria-hidden className="absolute inset-y-0 w-px bg-graphite-850" style={{ left: `${((d - start) / (end - start)) * 100}%` }} />
              ))}
              {timeline.filter((t) => t.kind === lane).map((t, i) => {
                const x = ((new Date(t.at).getTime() - start) / (end - start)) * 100
                const s = size(t.seconds)
                return (
                  <button key={i} aria-label={`${t.label}, ${t.status}`}
                    onClick={() => navigate(jobHref(t))}
                    onMouseMove={(e) => hover.show(e, (
                      <div>
                        <div className="font-medium">{t.label}</div>
                        <div className="mt-1 flex items-center gap-2"><StatusBadge status={t.status} /><span className="num text-muted-foreground">{ago(t.at)}{t.seconds != null && ` · ran ${duration(new Date(new Date(t.at).getTime() - t.seconds * 1000).toISOString(), t.at)}`}</span></div>
                      </div>
                    ))}
                    className="absolute top-1/2 grid -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full p-1 focus-visible:outline-2 focus-visible:outline-fluoro"
                    style={{ left: `${Math.min(99.5, Math.max(0.5, x))}%` }}>
                    <span className="block rounded-full ring-2 ring-graphite-900" style={{ width: s, height: s, background: statusFill(t.status), opacity: 0.9 }} />
                  </button>
                )
              })}
            </div>
          </div>
        ))}
        <span />
        <div className="num relative mt-1.5 h-4 text-[10.5px] text-muted-foreground">
          {days.map((d, i) => (
            <span key={d} className={cn("absolute", i === 0 ? "left-0" : i === days.length - 1 ? "right-0" : "-translate-x-1/2")}
              style={i > 0 && i < days.length - 1 ? { left: `${(i / 7) * 100}%` } : undefined}>
              {i === days.length - 1 ? "now" : new Date(d).toLocaleDateString("en-GB", { weekday: "short", day: "numeric" })}
            </span>
          ))}
        </div>
      </div>
    </Card>
  )
}

/** Where the models stand: the latest mAP of every model on every test set. */
function ModelQuality() {
  const [range, setRange] = useStoredRange("overview.quality", "all")
  const { data, isPlaceholderData } = useQuery({
    queryKey: ["overview-quality", getSection(), range],
    queryFn: () => api.get<Summary>(`/api/r/eval_pipelines/combinedeval/summary?folder=all${range === "all" ? "" : `&_since=${range}`}`),
    staleTime: 60_000,
    placeholderData: keepPreviousData,
  })
  if (!data) return null
  const cells = data.view?.type === "eval_matrix" ? data.view.cells : []
  const parts = data.view?.type === "eval_matrix" ? data.view.parts : undefined
  const picker = <RangePicker value={range} onChange={setRange} />
  if (!cells.length) {
    // Nothing in the window: keep the card (and its picker) so the range can be widened again.
    if (range === "all") return null
    return (
      <Card title="Model quality" aside={picker}>
        <p className="text-[13.5px] text-graphite-200">No evals finished {rangePhrase(range)}.</p>
      </Card>
    )
  }
  return (
    <div className={cn("transition-opacity", isPlaceholderData && "opacity-60")}>
      <EvalMatrix cells={cells} parts={parts} area="evals" resourceKey="eval_pipelines.combinedeval" limit={8} title="Model quality" corner={picker} />
    </div>
  )
}

function Failures({ jobs: week }: { jobs: Job[] }) {
  // The feed carries the last 7 days of failures; shorter windows narrow it here.
  const [range, setRange] = useStoredRange("overview.failures", "7d")
  const from = rangeStart(range)
  const jobs = from ? week.filter((j) => new Date(j.finished_at ?? j.created_at ?? 0) >= from) : week
  return (
    <Card title="Needs attention" aside={
      <span className="flex items-center gap-3">
        {jobs.length > 0 && <span>{jobs.length} failed {rangePhrase(range)}</span>}
        <RangePicker value={range} onChange={setRange} options={["today", "3d", "7d"]} />
      </span>
    }>
      {jobs.length === 0 ? (
        <p className="flex items-center gap-2 text-[13.5px] text-graphite-200"><span className="size-2 rounded-full bg-state-ok" />No failures {rangePhrase(range)}.</p>
      ) : (
        <ul className="flex flex-col gap-1">
          {jobs.slice(0, 6).map((j) => (
            <li key={`${j.key}:${j.pk}`}>
              <Link to={jobHref(j)} className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-start gap-x-3 rounded-sm px-2 py-1.5 hover:bg-graphite-850">
                <AlertTriangle className="mt-0.5 size-4 text-state-err" aria-hidden />
                <span className="min-w-0">
                  <span className="flex items-baseline gap-2">
                    <span className="label shrink-0 text-[11.5px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{j.kind}</span>
                    <span className="truncate text-[13px] font-medium">{j.label}</span>
                  </span>
                  {(j.error_summary || j.error) && (
                    <span className="num mt-0.5 block truncate text-[11.5px] text-graphite-400" title={j.error}>{j.error_summary || j.error}</span>
                  )}
                </span>
                <span className="num text-[11.5px] text-muted-foreground">{ago(j.finished_at ?? j.created_at)}</span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </Card>
  )
}

/** The people and machines jobs run on, one dot each. */
function Infra({ infra }: { infra: OverviewData["infra"] }) {
  const hover = useHover()
  return (
    <Card title="Fleet & machines">
      <div className="flex flex-col gap-3" onMouseLeave={hover.hide}>
        {infra.map((g) => {
          const bad = g.items.filter((i) => ["error", "offline"].includes(i.status)).length
          const ok = g.items.filter((i) => ["ok", "online"].includes(i.status)).length
          const other = g.items.length - bad - ok
          return (
            <div key={g.key} className="grid grid-cols-[7.5rem_minmax(0,1fr)_auto] items-center gap-3">
              <Link to={`/${g.area}/${g.key}`} className="text-[13px] text-graphite-200 hover:text-foreground">{g.label}</Link>
              <span className="flex flex-wrap gap-1.5">
                {g.items.length === 0 && <span className="text-[12px] text-muted-foreground">none registered</span>}
                {g.items.map((i) => (
                  <Link key={i.pk} to={routes.detail(g.area, g.key, i.pk)} aria-label={`${i.label}: ${i.status}`}
                    onMouseMove={(e) => hover.show(e, <div className="flex items-center gap-2"><span className="font-medium">{i.label}</span><StatusBadge status={i.status} /></div>)}
                    className="size-4 rounded-[4px] ring-2 ring-graphite-900 hover:scale-110 focus-visible:outline-2 focus-visible:outline-fluoro"
                    style={{ background: statusFill(i.status) }} />
                ))}
              </span>
              <span className={cn("num text-[12px]", bad ? "text-state-err" : "text-muted-foreground")}>
                {g.items.length ? [bad && `${bad} down`, ok && `${ok} ok`, other && `${other} unknown`].filter(Boolean).join(" · ") : ""}
              </span>
            </div>
          )
        })}
      </div>
    </Card>
  )
}
