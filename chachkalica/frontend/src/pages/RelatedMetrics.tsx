import { Link } from "react-router"
import { isPending, videoMetricsQuery } from "@/lib/videoMetrics"
import { useQuery } from "@tanstack/react-query"
import { api } from "@/lib/api"
import { routes } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { ScrollFade } from "@/components/data/ScrollFade"
import { Skeleton } from "@/components/ui/skeleton"
import {
  DATASET_METRICS, VIDEO_METRICS, fmtMetric, metricValue, type MetricDef, type MetricValues,
} from "@/components/visual/evalMetrics"

type DatasetRow = MetricValues & { pk: string; model: string; dataset: string; pipeline: string; images: number | null; targets: number | null }
type VideoRow = { pk: number; model: string; test_set: string; pipeline: string; clips: number }
type RelatedMetricsData = { datasets: DatasetRow[]; videos: VideoRow[] }
type VideoMetrics = MetricValues & {
  gt_label: string | null; gt: string | null; errors: string[]; incidents?: number; quiet_hours?: number
  silent_found?: boolean; silent_rule?: { k: number; n: number; conf: number; window_s: number | null; caught: number } | null
  fewest_rule?: { k: number; n: number; conf: number; false_alarms: number; per_hour: number | null } | null
}

const TH = "label whitespace-nowrap px-3 py-2 text-left text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400"
const TD = "num px-3 py-2 text-right"

/** The metrics behind the mAP50 bars above: the full dataset-eval set, and
 *  for video evals frame metrics plus the best zero-false-alarm k-of-n rule. */
export function RelatedMetrics({ by, pk }: { by: "model" | "dataset" | "testset"; pk: string | number }) {
  const { data, isLoading, error } = useQuery({
    queryKey: ["related-metrics", by, pk],
    queryFn: () => api.get<RelatedMetricsData>(`/api/related-metrics/${by}/${encodeURIComponent(String(pk))}`),
  })
  if (isLoading) return <Skeleton className="mb-8 h-40 w-full" />
  if (error || !data) return null
  const showModel = by !== "model"
  return (
    <>
      {by !== "testset" && data.datasets.length > 0 && <DatasetTable rows={data.datasets} showModel={showModel} />}
      {by !== "dataset" && (
        <VideoTable rows={data.videos} showModel={showModel}
          empty={by === "model" ? "No finished video evals of this model yet." : "No finished video evals on this test set yet."} />
      )}
    </>
  )
}

function Heading({ children, count }: { children: React.ReactNode; count?: number }) {
  return (
    <h2 className="label mb-2 flex items-baseline gap-2 text-[15px] font-bold uppercase tracking-[0.04em] text-graphite-200">
      {children} {count != null && <span className="num text-[13px] font-medium text-muted-foreground">{count}</span>}
    </h2>
  )
}

function MetricHead({ defs }: { defs: MetricDef[] }) {
  return <>{defs.map((d) => <th key={d.key} className={cn(TH, "text-right")} title={d.hint}>{d.short ?? d.label}</th>)}</>
}

function MetricCells({ defs, v }: { defs: MetricDef[]; v: MetricValues | undefined }) {
  return (
    <>
      {defs.map((d) => {
        const x = metricValue(v, d.key)
        const conf = d.confKey ? metricValue(v, d.confKey) : null
        const sub = x != null ? d.sub?.(v ?? {}) : null
        return (
          <td key={d.key} className={TD} title={d.hint}>
            <span className={x == null ? "text-muted-foreground" : "text-graphite-100"}>{fmtMetric(d, x)}</span>
            {sub ? <span className="ml-1.5 text-[11.5px] text-muted-foreground">{sub}</span>
              : conf != null && x != null && <span className="ml-1.5 text-[11.5px] text-muted-foreground">@{conf.toFixed(2)}</span>}
          </td>
        )
      })}
    </>
  )
}

function DatasetTable({ rows, showModel }: { rows: DatasetRow[]; showModel: boolean }) {
  return (
    <section aria-label="Dataset eval metrics" className="mb-8">
      <Heading count={rows.length}>Dataset eval metrics</Heading>
      <ScrollFade className="rounded-md border border-graphite-800">
        <table className="w-full whitespace-nowrap text-[13px]">
          <thead className="bg-graphite-900">
            <tr>
              <th className={TH}>{showModel ? "Model" : "Dataset"}</th>
              <th className={TH}>Pipeline</th>
              <MetricHead defs={DATASET_METRICS} />
              <th className={cn(TH, "text-right")}>Images / objects</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.pk} className="border-t border-graphite-850 hover:bg-graphite-900/60">
                <td className="max-w-[22rem] truncate px-3 py-2">
                  <Link to={routes.detail("evals", "eval_pipelines.combinedeval", r.pk)} className="hover:underline" title={showModel ? r.model : r.dataset}>
                    {showModel ? r.model : r.dataset}
                  </Link>
                </td>
                <td className="px-3 py-2 text-muted-foreground">{r.pipeline}</td>
                <MetricCells defs={DATASET_METRICS} v={r} />
                <td className={cn(TD, "text-muted-foreground")}>{r.images ?? "—"} / {r.targets ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollFade>
      <p className="mt-1.5 text-[12px] text-muted-foreground">
        Latest finished eval per {showModel ? "model" : "dataset"} and pipeline. @ = the confidence a value needs; n/r = the target is never reached.
        Hover a header for its definition.
      </p>
    </section>
  )
}

function VideoTable({ rows, showModel, empty }: { rows: VideoRow[]; showModel: boolean; empty: string }) {
  return (
    <section aria-label="Video eval metrics" className="mb-8">
      <Heading count={rows.length}>Video eval metrics</Heading>
      {rows.length === 0 ? (
        <p className="rounded-md border border-dashed border-graphite-700 px-4 py-5 text-[13.5px] text-muted-foreground">{empty}</p>
      ) : (
        <ScrollFade className="rounded-md border border-graphite-800">
          <table className="w-full whitespace-nowrap text-[13px]">
            <thead className="bg-graphite-900">
              <tr>
                <th className={TH}>{showModel ? "Model" : "Test set"}</th>
                <th className={TH}>Pipeline</th>
                <th className={TH} title="Ground truth incidents and false alarms are judged against">Judged by</th>
                <th className={cn(TH, "text-right")} title="Best k-of-n rule with zero false alarms (n ≤ 20, any confidence): most incidents caught, then fastest">Best 0-FA rule</th>
                <MetricHead defs={VIDEO_METRICS} />
                <th className={cn(TH, "text-right")}>Clips</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => <VideoRowView key={r.pk} r={r} showModel={showModel} />)}
            </tbody>
          </table>
        </ScrollFade>
      )}
      <p className="mt-1.5 text-[12px] text-muted-foreground">
        Latest finished video eval per {showModel ? "model" : "test set"} and pipeline. Frame metrics score every frame against the labelled boxes;
        alert metrics search every k of n at every confidence. Click a rule to open it on the alerts page.
      </p>
    </section>
  )
}

export function useVideoMetrics(pk: number | string) {
  const q = useQuery(videoMetricsQuery<VideoMetrics>(pk))
  // Not scored yet: the metrics worker is on it, so it reads as loading.
  const pending = isPending(q.data)
  return { ...q, data: pending ? undefined : (q.data as VideoMetrics | undefined), isLoading: q.isLoading || pending }
}

function RuleCells({ pk, data }: { pk: number | string; data: VideoMetrics }) {
  const rule = data.silent_rule ?? data.fewest_rule
  const href = rule
    ? `/video-evals/${pk}?${new URLSearchParams({ k: String(rule.k), n: String(rule.n), conf: String(rule.conf), gt: data.gt ?? "" })}`
    : `/video-evals/${pk}`
  return (
    <>
      <td className="px-3 py-2 text-muted-foreground">{data.gt_label ?? "negative clips only"}</td>
      <td className={TD}>
        {rule ? (
          <Link to={href} className={cn("font-semibold hover:underline", data.silent_rule ? "text-graphite-100" : "text-state-warn")}
            title={data.silent_rule ? "Open this rule on the alerts page" : "No rule is silent: this one has the fewest false alarms"}>
            {rule.k} of {rule.n} <span className="font-normal text-muted-foreground">@{rule.conf.toFixed(2)}</span>
            {data.silent_rule?.window_s != null && <span className="ml-1 font-normal text-muted-foreground">{data.silent_rule.window_s.toFixed(2)} s</span>}
            {!data.silent_rule && data.fewest_rule && <span className="ml-1 font-normal">{data.fewest_rule.false_alarms} FA</span>}
          </Link>
        ) : <span className="text-muted-foreground">—</span>}
      </td>
    </>
  )
}

function VideoRowView({ r, showModel }: { r: VideoRow; showModel: boolean }) {
  const { data, isLoading, error } = useVideoMetrics(r.pk)
  const span = VIDEO_METRICS.length + 2
  return (
    <tr className="border-t border-graphite-850 hover:bg-graphite-900/60">
      <td className="max-w-[22rem] truncate px-3 py-2">
        <Link to={routes.detail("video", "videos.videoevalrun", r.pk)} className="hover:underline" title={showModel ? r.model : r.test_set}>
          {showModel ? r.model : r.test_set}
        </Link>
      </td>
      <td className="px-3 py-2 text-muted-foreground">{r.pipeline}</td>
      {isLoading ? <td colSpan={span} className="px-3 py-2"><Skeleton className="h-4 w-full" /></td>
        : error || !data ? <td colSpan={span} className="px-3 py-2 text-state-err">{(error as Error)?.message ?? "Could not score this eval."}</td>
        : <><RuleCells pk={r.pk} data={data} /><MetricCells defs={VIDEO_METRICS} v={data} /></>}
      <td className={cn(TD, "text-muted-foreground")}>{r.clips}</td>
    </tr>
  )
}

/** One video eval's full metric set, on its own page. */
export function VideoEvalMetrics({ pk }: { pk: number | string }) {
  const { data, isLoading, error } = useVideoMetrics(pk)
  if (isLoading) return <Skeleton className="mb-8 h-24 w-full" />
  if (error || !data) return null
  return (
    <section aria-label="Metrics" className="mb-8">
      <Heading>Metrics</Heading>
      <ScrollFade className="rounded-md border border-graphite-800">
        <table className="w-full whitespace-nowrap text-[13px]">
          <thead className="bg-graphite-900">
            <tr>
              <th className={TH}>Judged by</th>
              <th className={cn(TH, "text-right")}>Best 0-FA rule</th>
              <MetricHead defs={VIDEO_METRICS} />
            </tr>
          </thead>
          <tbody>
            <tr className="border-t border-graphite-850"><RuleCells pk={pk} data={data} /><MetricCells defs={VIDEO_METRICS} v={data} /></tr>
          </tbody>
        </table>
      </ScrollFade>
      {data.errors?.length > 0 && <p className="mt-1.5 text-[12px] text-state-warn">{data.errors.join(" · ")}</p>}
    </section>
  )
}
