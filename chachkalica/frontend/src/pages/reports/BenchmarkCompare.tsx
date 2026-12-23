import { Link, useSearchParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { BENCH_LIST, MatrixTable } from "./BenchmarkReport"
import type { BenchCompare, Cell, CompareRun } from "./rpApi"
import { ClassicLink, Dash, Note, Pill, Section } from "./rpUi"

type Run = CompareRun & { cell: Cell | null }
type Metric = { group: string } | { label: string; get: (c: Cell) => number | null | undefined; unit: string; lower: boolean | null; digits?: number }

// "Better" depends on the direction: lower for latency and memory, higher for
// throughput. Getting it backwards would colour a regression green.
const METRICS: Metric[] = [
  { group: "latency (lower is better)" },
  { label: "p50", get: (c) => c.latency_ms?.p50, unit: "ms", lower: true },
  { label: "p90", get: (c) => c.latency_ms?.p90, unit: "ms", lower: true },
  { label: "p99", get: (c) => c.latency_ms?.p99, unit: "ms", lower: true },
  { group: "throughput (higher is better)" },
  { label: "fps", get: (c) => c.fps, unit: "fps", lower: false, digits: 1 },
  { group: "memory (lower is better)" },
  { label: "Δmem at load", get: (c) => c.mem?.load_delta_mb, unit: "MB", lower: true, digits: 1 },
  { label: "host RSS peak", get: (c) => c.mem?.host_rss_peak_mb, unit: "MB", lower: true, digits: 0 },
  { group: "other" },
  { label: "gpu busy", get: (c) => c.gpu_busy_pct, unit: "%", lower: null, digits: 1 },
  { label: "detections / frame", get: (c) => c.detections_mean, unit: "", lower: null, digits: 1 },
  { label: "first call", get: (c) => c.coldstart?.first_call_ms, unit: "ms", lower: true, digits: 0 },
  { label: "model calls / frame", get: (c) => c.model_calls_per_frame, unit: "", lower: null, digits: 0 },
]

/**
 * Two or more benchmark runs side by side, with deltas against the leftmost
 * (oldest selected) run. Compares each run's batch-1 single-stream cell, the
 * only one every sweep is guaranteed to hold; a run without it shows as
 * missing rather than being compared against a different batch size.
 */
export function BenchmarkCompare() {
  const [params] = useSearchParams()
  const runs = params.get("runs") ?? ""
  const q = useQuery({
    queryKey: ["benchmark-compare", runs],
    queryFn: () => api.get<BenchCompare>(`/api/benchmarks/compare?runs=${encodeURIComponent(runs)}`),
    enabled: !!runs,
    staleTime: 60_000,
  })
  if (!runs) return <ErrorPanel message="Tick two or more finished benchmarks on the Benchmarks list and run “Compare selected…”." />
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const d = q.data
  const rows: Run[] = d.runs.map((run) => ({
    ...run,
    cell: (run.result?.cells ?? []).filter((c) => !c.error).find((c) => c.batch === 1 && c.concurrency === 1) ?? null,
  }))
  const baseline = rows[0]
  const contended = rows.filter((r) => r.contended)

  return (
    <>
      <PageHeader
        title={d.title}
        crumbs={[{ label: "Bundles", to: "/bundles" }, { label: "Benchmarks", to: BENCH_LIST }, { label: "Compare" }]}
        meta={<span>batch 1, one stream · deltas against <span className="text-graphite-200">{baseline?.label}</span></span>}
        actions={<ClassicLink href={d.classic} />}
      />
      {!baseline?.cell ? (
        <Note className="mt-0">
          The leftmost run has no batch-1 single-stream cell, so there is nothing to compare the others against. Re-run it with <span className="num">1</span> in the batch sizes.
        </Note>
      ) : (
        <div className="flex flex-col gap-8">
          {contended.length > 0 && contended.length !== rows.length && (
            <div role="note" className="rounded-md border border-state-warn/50 bg-state-warn/5 px-4 py-3 text-[13px]">
              <b className="text-state-warn">Careful:</b> {contended.map((r) => r.label).join(", ")} ran with another process on the GPU and the others did not, so these
              deltas mix a real change with a difference in conditions.
            </div>
          )}
          <Section title="Headline" note="▲▼ change against the baseline; ±2% and under reads as flat">
            <MatrixTable
              rows={METRICS.map((m) => "group" in m ? m : {
                label: m.label,
                value: (run: Run) => <Value run={run} metric={m} base={baseline.cell ? m.get(baseline.cell) : null} isBase={run === baseline} />,
              })}
              columns={rows}
              head={(run, i) => <RunHead run={run} baseline={i === 0} />}
            />
          </Section>
          <Stages rows={rows} />
        </div>
      )}
    </>
  )
}

function RunHead({ run, baseline }: { run: Run; baseline: boolean }) {
  return (
    <span className="inline-flex flex-col items-end gap-0.5 normal-case">
      <Link to={`/benchmarks/report/${run.id}`} className="underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{run.label}</Link>
      <span className="num text-[11.5px] font-normal text-graphite-400">{run.fmt || "?"} · {run.created.slice(0, 10)}{baseline && " · baseline"}</span>
      {run.contended && <Pill tone="warn">contended</Pill>}
    </span>
  )
}

function Value({ run, metric, base, isBase }: {
  run: Run; metric: Extract<Metric, { label: string }>; base: number | null | undefined; isBase: boolean
}) {
  const value = run.cell ? metric.get(run.cell) : null
  if (value == null) return <Dash />
  const digits = metric.digits ?? 2
  let delta: React.ReactNode = null
  if (!isBase && base) {
    const pct = ((value - base) / base) * 100
    let tone = "text-graphite-600"
    if (Math.abs(pct) >= 2 && metric.lower !== null) tone = (metric.lower ? pct < 0 : pct > 0) ? "text-state-ok" : "text-state-err"
    delta = <span className={cn("block text-[11.5px]", tone)}>{pct >= 0 ? "▲ +" : "▼ "}{pct.toFixed(1)}%</span>
  }
  return <>{value.toFixed(digits)}{metric.unit && <span className="text-muted-foreground"> {metric.unit}</span>}{delta}</>
}

/**
 * Stage shares, only across runs that measured them and only for stage ids
 * every one of them has: two bundle versions may declare different stage
 * sets, and the union would show a stage as absent where it does not exist.
 */
function Stages({ rows }: { rows: Run[] }) {
  const withStages = rows.filter((r) => r.cell && (r.cell.stages ?? []).length)
  if (withStages.length < 2) return null
  const shared = (withStages[0].cell!.stages ?? []).filter((s) => withStages.every((r) => (r.cell!.stages ?? []).some((x) => x.id === s.id)))
  if (!shared.length) return null
  return (
    <Section title="Stage shares" note="% of the stage pass">
      <MatrixTable
        corner="stage"
        rows={shared.map((t) => ({
          label: t.label,
          indent: t.depth ?? 0,
          value: (run: Run) => {
            const s = (run.cell!.stages ?? []).find((x) => x.id === t.id)
            return s?.pct != null ? `${s.pct.toFixed(1)}%` : <Dash />
          },
        }))}
        columns={withStages}
        head={(run) => run.label}
      />
      <Note>Shares, not absolutes: the stage pass synchronizes at every boundary, so its total is inflated in every run alike.</Note>
    </Section>
  )
}
