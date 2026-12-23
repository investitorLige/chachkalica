import { useMemo } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { useQuery, keepPreviousData } from "@tanstack/react-query"
import { api } from "@/lib/api"
import { routes } from "@/lib/nav"
import type { Summary, SummaryPoint } from "@/lib/types"
import { cn } from "@/lib/utils"
import { StatusBadge } from "@/components/StatusBadge"
import { Skeleton } from "@/components/ui/skeleton"
import { Button } from "@/components/ui/button"
import { HoverLayer, useHover } from "./Hover"
import { statusFill } from "./scales"
import { BespokeView } from "./BespokeViews"
import { RangePicker, isRange, rangePhrase, type Range } from "./RangePicker"

/** Summary over the same rows as the table, minus the status pick, page and sort. */
export function useResourceSummary(resourceKey: string) {
  const [app, model] = resourceKey.split(".")
  const [params] = useSearchParams()
  const p = new URLSearchParams(params)
  ;["_status", "p", "o"].forEach((k) => p.delete(k))
  const qs = p.toString()
  return useQuery({
    queryKey: ["summary", resourceKey, qs],
    queryFn: () => api.get<Summary>(`/api/r/${app}/${model}/summary${qs ? `?${qs}` : ""}`),
    placeholderData: keepPreviousData,
    // Checking for stale labels walks every dataset on the data machine: not every 20 s.
    refetchInterval: params.get("_stale") ? 120_000 : 20_000,
  })
}

export function ListSummary({ area, resourceKey, noun }: { area: string; resourceKey: string; noun: string }) {
  const { data, isLoading } = useResourceSummary(resourceKey)
  const [params, setParams] = useSearchParams()

  if (isLoading || !data) return <Skeleton className="h-36 w-full" />
  if (data.total === 0 && !data.status) return null

  const setParam = (key: string, value: string | null) => {
    const next = new URLSearchParams(params)
    if (value === null || next.get(key) === value) next.delete(key)
    else next.set(key, value)
    next.delete("p")
    setParams(next)
  }

  // One dataset's stale check on or off (``?_stale=<dataset>``, repeatable).
  const toggleStale = (dataset: string) => {
    const next = new URLSearchParams(params)
    const picked = next.getAll("_stale").filter((v) => v !== "1")
    next.delete("_stale")
    for (const v of picked.includes(dataset) ? picked.filter((v) => v !== dataset) : [...picked, dataset]) next.append("_stale", v)
    next.delete("p")
    setParams(next)
  }

  const side = (
    <>
      {data.activity && <Activity activity={data.activity} />}
      {data.facets.map((f) => (
        <FacetBars key={f.name} facet={f} selected={params.get(f.items[0]?.param ?? "")} onPick={setParam} />
      ))}
    </>
  )
  const hasSide = !!data.activity || data.facets.length > 0
  const sinceParam = params.get("_since")
  const range: Range = isRange(sinceParam) ? sinceParam : "all"
  const windowEmpty = !!data.window && data.window.count === 0

  return (
    <HoverLayer>
      <section aria-label={`${noun} at a glance`} className="flex flex-col gap-4">
        {data.status && data.status.counts.length > 0 && (
          <StatusGate status={data.status} total={data.window ? data.window.count : data.total} picked={params.get("_status")} onPick={(s) => setParam("_status", s)} noun={noun} />
        )}
        {data.stale_check && (
          <div className="-mb-1 flex flex-wrap items-center justify-end gap-x-3 gap-y-1 text-[12px] text-muted-foreground">
            <span>
              {data.stale_check === "on"
                ? <>Showing <span className="text-graphite-200">stale</span> evals: their labels or images changed after they ran</>
                : data.stale_datasets?.length
                  ? <>Checking <span className="num text-graphite-200">{data.stale_datasets.length}</span> dataset{data.stale_datasets.length > 1 ? "s" : ""} for stale labels</>
                  : <>Stale labels not checked: it reads the datasets from the data machine. Check one with its row's button, or all</>}
            </span>
            <Button size="sm" variant="outline" className="h-7" onClick={() => { const next = new URLSearchParams(params); const on = next.get("_stale") === "1"; next.delete("_stale"); if (!on) next.set("_stale", "1"); next.delete("p"); setParams(next) }}>
              {data.stale_check === "on" ? "Stop checking" : "Check for stale labels"}
            </Button>
          </div>
        )}
        {data.activity && (
          <div className="-mb-1 flex flex-wrap items-center justify-end gap-x-3 gap-y-1 text-[12px] text-muted-foreground">
            {data.window && (
              <span>
                <span className="num text-graphite-200">{data.window.count}</span> of <span className="num">{data.total}</span> {noun.toLowerCase()} {rangePhrase(range)}
              </span>
            )}
            <RangePicker value={range} onChange={(r) => setParam("_since", r === "all" ? null : r)} />
          </div>
        )}
        <div className={cn("grid grid-cols-1 gap-4", hasSide && "xl:grid-cols-[minmax(0,1fr)_20rem]")}>
          <div className="flex min-w-0 flex-col gap-4">
            {windowEmpty && (
              <p className="rounded-md border border-graphite-800 bg-graphite-900 px-4 py-6 text-center text-[13px] text-muted-foreground">
                No {noun.toLowerCase()} {rangePhrase(range)}.
              </p>
            )}
            {data.view && <BespokeView view={data.view} area={area} resourceKey={resourceKey} picked={params.get("_status")}
              stale={data.stale_check ? { all: data.stale_check === "on", datasets: data.stale_datasets ?? [], toggle: toggleStale } : undefined} />}
            {data.metrics.map((m) => (
              <MetricStrip key={m.name} label={m.label} points={m.points} area={area} resourceKey={resourceKey} picked={params.get("_status")} />
            ))}
            {!data.view && data.metrics.length === 0 && hasSide && <div className="hidden xl:block" />}
          </div>
          {hasSide && <div className="flex min-w-0 flex-col gap-4">{side}</div>}
        </div>
      </section>
    </HoverLayer>
  )
}

/**
 * The first question on every list: which state do you want to look at?
 * Each status is a tile with its count and share; the pick wears the tape.
 */
function StatusGate({ status, total, picked, onPick, noun }: {
  status: NonNullable<Summary["status"]>
  total: number
  picked: string | null
  onPick: (s: string | null) => void
  noun: string
}) {
  const counted = status.counts.reduce((a, c) => a + c.count, 0) || 1
  return (
    <div role="radiogroup" aria-label={`Show ${noun} by ${status.label.toLowerCase()}`} className="grid grid-cols-2 gap-2 sm:grid-cols-[repeat(auto-fit,minmax(9.5rem,1fr))]">
      <Tile active={!picked} onClick={() => onPick(null)} label="All" count={total} share={1} fill="var(--graphite-400)" />
      {status.counts.map((c) => (
        <Tile key={c.status} active={picked === c.status} onClick={() => onPick(c.status)}
          label={c.status} count={c.count} share={c.count / counted} fill={statusFill(c.status)} status={c.status} />
      ))}
    </div>
  )
}

function Tile({ active, onClick, label, count, share, fill, status }: {
  active: boolean; onClick: () => void; label: string; count: number; share: number; fill: string; status?: string
}) {
  return (
    <button
      role="radio"
      aria-checked={active}
      onClick={onClick}
      className={cn(
        "relative flex flex-col items-start gap-1 overflow-hidden rounded-md px-3.5 pb-3.5 pt-2.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-fluoro",
        active ? "band" : "bg-graphite-900 hover:bg-graphite-850",
      )}
    >
      <span className={cn("[&_*]:text-[11.5px]", active && "[&_*]:!text-graphite-900")}>
        {status ? <StatusBadge status={status} /> : <span className="label font-bold uppercase tracking-[0.06em] text-muted-foreground">{label}</span>}
      </span>
      <span className="num text-[26px] leading-none">{count.toLocaleString()}</span>
      <span className={cn("num text-[11.5px]", active ? "text-graphite-700" : "text-muted-foreground")}>
        {status ? `${Math.round(share * 100)}%` : "every status"}
      </span>
      <span aria-hidden className={cn("absolute inset-x-0 bottom-0 h-1", active ? "bg-graphite-950/15" : "bg-graphite-800")}>
        <span className="block h-full rounded-r-[2px]" style={{ width: `${share * 100}%`, background: active ? "var(--graphite-950)" : fill }} />
      </span>
    </button>
  )
}

function Activity({ activity }: { activity: NonNullable<Summary["activity"]> }) {
  const hover = useHover()
  const days = useMemo(() => {
    const byDay = new Map(activity.series.map((s) => [s.day, s.counts]))
    const out: { day: string; counts: Record<string, number>; total: number }[] = []
    const start = new Date(activity.since + "T00:00:00")
    for (let i = 0; i < activity.days; i++) {
      const d = new Date(start)
      d.setDate(start.getDate() + i)
      const key = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`
      const counts = byDay.get(key) ?? {}
      out.push({ day: key, counts, total: Object.values(counts).reduce((a, b) => a + b, 0) })
    }
    return out
  }, [activity])
  const max = Math.max(1, ...days.map((d) => d.total))
  const sum = days.reduce((a, d) => a + d.total, 0)
  const windowFrom = activity.window_start ? days.findIndex((d) => d.day >= activity.window_start!) : -1
  const fmt = (k: string) => new Date(k + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" })

  return (
    <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2.5 pt-2.5">
      <figcaption className="mb-2 flex items-baseline justify-between">
        <span className="label text-[12.5px] font-bold uppercase tracking-[0.05em]">Created per day</span>
        <span className="num text-[11.5px] text-muted-foreground">{sum} in {activity.days}d</span>
      </figcaption>
      <div className="relative flex h-16 items-end gap-px" onMouseLeave={hover.hide}>
        {windowFrom >= 0 && (
          <div aria-hidden title="selected range" className="pointer-events-none absolute inset-y-0 right-0 rounded-[2px] bg-fluoro/10 ring-1 ring-fluoro/30"
            style={{ left: `${(windowFrom / days.length) * 100}%` }} />
        )}
        {days.map((d) => (
          <div
            key={d.day}
            className="relative flex h-full flex-1 flex-col justify-end"
            onMouseMove={(e) =>
              hover.show(e, (
                <div>
                  <div className="num mb-1 text-muted-foreground">{fmt(d.day)}</div>
                  {d.total === 0 ? <div>Nothing created</div> : Object.entries(d.counts).map(([s, n]) => (
                    <div key={s} className="flex items-center gap-2">
                      <span className="size-2 rounded-full" style={{ background: statusFill(s) }} />
                      <span className="capitalize">{s === "rows" ? "rows" : s.replace(/_/g, " ")}</span>
                      <span className="num ml-auto">{n}</span>
                    </div>
                  ))}
                </div>
              ))
            }
          >
            {Object.entries(d.counts).map(([s, n], i, arr) => (
              <div key={s} style={{ height: `${(n / max) * 100}%`, background: statusFill(s) }}
                className={cn("w-full min-h-[2px]", i === arr.length - 1 && "rounded-t-[2px]", i > 0 && "mb-0.5")} />
            ))}
            {d.total === 0 && <div className="h-px w-full bg-graphite-800" />}
          </div>
        ))}
      </div>
      <div className="num mt-1 flex justify-between text-[10.5px] text-muted-foreground">
        <span>{fmt(days[0].day)}</span>
        <span>today</span>
      </div>
    </figure>
  )
}

function FacetBars({ facet, selected, onPick }: {
  facet: Summary["facets"][number]
  selected: string | null
  onPick: (param: string, value: string | null) => void
}) {
  const max = Math.max(1, ...facet.items.map((i) => i.count))
  return (
    <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-2.5">
      <figcaption className="label mb-1.5 text-[12.5px] font-bold uppercase tracking-[0.05em]">By {facet.label.toLowerCase()}</figcaption>
      <ul className="flex flex-col">
        {facet.items.map((it) => {
          const on = selected === it.value
          return (
            <li key={it.value}>
              <button
                onClick={() => onPick(it.param, it.value)}
                aria-pressed={on}
                className={cn("grid w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 rounded-sm px-1 py-1 text-left text-[12.5px] hover:bg-graphite-850", on && "bg-graphite-850")}
              >
                <span className={cn("truncate", on ? "text-fluoro" : "text-graphite-200")} title={it.label}>{it.label}</span>
                <span className="num text-[11.5px] text-muted-foreground">{it.count}</span>
                <span aria-hidden className="col-span-2 mt-0.5 h-1.5 rounded-r-[3px] bg-graphite-800">
                  <span className="block h-full rounded-r-[3px]" style={{ width: `${(it.count / max) * 100}%`, background: on ? "var(--fluoro)" : "var(--chart-1)" }} />
                </span>
              </button>
            </li>
          )
        })}
      </ul>
    </figure>
  )
}

/** Every row's metric on one 0–1 axis; dot = row, colour = its status. */
function MetricStrip({ label, points, area, resourceKey, picked }: {
  label: string; points: SummaryPoint[]; area: string; resourceKey: string; picked: string | null
}) {
  const hover = useHover()
  const navigate = useNavigate()
  const sorted = [...points].map((p) => p.value).sort((a, b) => a - b)
  const median = sorted[Math.floor(sorted.length / 2)]
  // Stack coincident dots so ties stay visible.
  const lanes = new Map<number, number>()
  const placed = points.map((p) => {
    const bucket = Math.round(p.value * 100)
    const lane = lanes.get(bucket) ?? 0
    lanes.set(bucket, lane + 1)
    return { ...p, lane }
  })
  const maxLane = Math.max(0, ...placed.map((p) => p.lane))
  const height = 28 + maxLane * 11
  return (
    <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-4 pb-2 pt-2.5">
      <figcaption className="mb-1 flex items-baseline gap-3">
        <span className="label text-[12.5px] font-bold uppercase tracking-[0.05em]">{label}</span>
        <span className="text-[12px] text-muted-foreground">each dot is one row · median <span className="num text-graphite-200">{median.toFixed(3)}</span></span>
      </figcaption>
      <div className="relative" style={{ height }} onMouseLeave={hover.hide}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <div key={t} className="absolute inset-y-0 w-px bg-graphite-800" style={{ left: `${t * 100}%` }} />
        ))}
        <div className="absolute inset-y-0 w-0.5 bg-tape" style={{ left: `${median * 100}%` }} title="median" />
        {placed.map((p) => {
          const dim = picked && p.status !== picked
          return (
            <button
              key={String(p.pk)}
              aria-label={`${p.label}: ${p.value.toFixed(3)}`}
              onClick={() => navigate(routes.detail(area, resourceKey, p.pk))}
              onMouseMove={(e) => hover.show(e, (
                <div>
                  <div className="font-medium">{p.label}</div>
                  <div className="mt-0.5 flex items-center gap-2"><span className="num">{p.value.toFixed(3)}</span>{p.status && <StatusBadge status={p.status} />}</div>
                </div>
              ))}
              className="absolute grid size-4 -translate-x-1/2 place-items-center"
              style={{ left: `${p.value * 100}%`, bottom: 4 + p.lane * 11 }}
            >
              <span className={cn("size-2.5 rounded-full ring-2 ring-graphite-900 transition-opacity", dim && "opacity-20")} style={{ background: statusFill(p.status) }} />
            </button>
          )
        })}
      </div>
      <div className="num flex justify-between text-[10.5px] text-muted-foreground">
        <span>0</span><span>0.25</span><span>0.5</span><span>0.75</span><span>1</span>
      </div>
    </figure>
  )
}
