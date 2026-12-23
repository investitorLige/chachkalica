import { Link, useNavigate, useParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { ArrowUpRight, Images, Pencil, Play } from "lucide-react"
import { api } from "@/lib/api"
import { resourceLabel, routes, useNav } from "@/lib/nav"
import type { Cell, ResourceDetail } from "@/lib/types"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge, toneOf } from "@/components/StatusBadge"
import { CellView } from "@/components/data/CellView"
import { ErrorPanel, TableSkeleton, useRunAction } from "@/components/data/ResourceTable"
import { groupActions } from "@/components/data/ActionBar"
import { DELETE_ACTIONS, openDeleteDialog } from "@/components/data/DeleteDialog"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel,
  DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { lazy, Suspense } from "react"
import { Skeleton } from "@/components/ui/skeleton"

// Charts (recharts) load only where a training run is open.
const EvalPanel = lazy(() => import("./EvalPanel").then((m) => ({ default: m.EvalPanel })))
const TrainingLivePanel = lazy(() => import("./TrainingLivePanel").then((m) => ({ default: m.TrainingLivePanel })))
import { cn } from "@/lib/utils"
import { ScrollFade } from "@/components/data/ScrollFade"
import { RelatedEvals } from "./RelatedEvals"
import { RelatedMetrics, VideoEvalMetrics } from "./RelatedMetrics"
import { Lifecycle } from "./Lifecycle"
import type { EvalMetrics } from "./EvalPanel"

/** Tag analytics is addressed by ?kind=base|pipeline&eval=<pk> across every eval list. */
function evalTarget(resource: string, pk: string): string | null {
  if (!resource.startsWith("eval_pipelines.")) return null
  if (resource === "eval_pipelines.combinedeval") {
    const m = pk.match(/^(be|pe)-(\d+)$/)
    return m ? `kind=${m[1] === "be" ? "base" : "pipeline"}&eval=${m[2]}` : null
  }
  return `kind=${resource === "eval_pipelines.baseeval" ? "base" : "pipeline"}&eval=${pk}`
}

// Shown better by the live panel above the fields.
const HIDDEN_ON_TRAINING = new Set(["epoch_progress"])

export function ResourceDetailPage() {
  const { area = "", resource = "", pk = "" } = useParams()
  const [app, model] = resource.split(".")
  const { data: areas } = useNav()
  const { data, error, isLoading } = useQuery({
    queryKey: ["detail", resource, pk],
    queryFn: () => api.get<ResourceDetail>(`/api/r/${app}/${model}/${encodeURIComponent(pk)}/`),
    refetchInterval: (q) => (["run", "wait", "warn"].includes(toneOf(q.state.data?.status)) ? 5_000 : false),
  })
  const runAction = useRunAction(resource)
  const navigate = useNavigate()
  const areaLabel = areas?.find((a) => a.slug === area)?.label ?? ""
  const listLabel = resourceLabel(areas, resource) ?? model

  if (error) return <ErrorPanel message={(error as Error).message} />
  if (isLoading || !data) return <TableSkeleton />

  const isTrainingRun = resource === "training.trainingrun" || resource === "training.finetuningrun"
  const isEval = resource.startsWith("eval_pipelines.")
  const evalMetrics = isEval
    ? (data.fieldsets.flatMap((fs) => fs.fields).find((f) => f.name === "metrics")?.cell?.value as EvalMetrics | undefined)
    : undefined
  // Both deletes open one dialog, which offers rows-only or with-files.
  const actions = data.actions.filter((a) => !DELETE_ACTIONS.has(a.name))
  const deletable = data.actions.some((a) => DELETE_ACTIONS.has(a.name))
  const openDelete = () => openDeleteDialog({
    resourceKey: resource, ids: [data.pk],
    onDone: () => navigate(routes.list(area, resource)),
  })

  return (
    <>
      <PageHeader
        title={data.label}
        crumbs={[{ label: areaLabel, to: `/${area}` }, { label: listLabel, to: routes.list(area, resource) }]}
        meta={
          <>
            {data.status && <StatusBadge status={data.status} />}
            <span className="capitalize">{data.verbose_name}</span>
            <span className="num">#{data.pk}</span>
          </>
        }
        actions={
          <>
            {data.can_change !== false && data.native_form !== false ? (
              <>
                <Button variant="ghost" size="sm" asChild>
                  <a href={data.classic}>Classic <ArrowUpRight className="size-3.5" /></a>
                </Button>
                <Button variant="outline" size="sm" asChild>
                  <Link to={routes.edit(area, resource, data.pk)}><Pencil className="size-3.5" /> Edit</Link>
                </Button>
              </>
            ) : (
              <Button variant="ghost" size="sm" asChild>
                <a href={data.classic}><Pencil className="size-3.5" /> {data.can_change === false ? "Open in classic" : "Edit in classic"}</a>
              </Button>
            )}
            {evalTarget(resource, String(data.pk)) && (
              <Button variant="outline" size="sm" asChild>
                <Link to={`/tag-analytics?${evalTarget(resource, String(data.pk))}`}>Tag analytics</Link>
              </Button>
            )}
            {resource === "videos.videoevalrun" && (
              <Button variant="outline" size="sm" asChild>
                <Link to={`/video-evals/${data.pk}`}>Alerts &amp; false alarms</Link>
              </Button>
            )}
            {resource === "fleet.dataset" && (
              <>
                <Button variant="outline" size="sm" asChild>
                  <Link to={`/datasets/analytics?ids=${data.pk}`}>Analytics</Link>
                </Button>
                <Button variant="outline" size="sm" asChild>
                  <Link to={`/datasets/labels/${data.pk}`}><Images className="size-3.5" /> Preview labels</Link>
                </Button>
              </>
            )}
            {(actions.length > 0 || deletable) && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button size="sm" disabled={runAction.isPending}><Play className="size-3.5" /> Actions</Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="max-h-[70vh] w-80 overflow-y-auto">
                  {groupActions(actions).map((g, i, all) => (
                    <DropdownMenuGroup key={g.name}>
                      {i > 0 && <DropdownMenuSeparator />}
                      {all.length > 1 && (
                        <DropdownMenuLabel className={cn(
                          "text-[11px] font-semibold uppercase tracking-[0.08em]",
                          g.name === "Danger" ? "text-state-err/80" : "text-graphite-400",
                        )}>
                          {g.name}
                        </DropdownMenuLabel>
                      )}
                      {g.actions.map((a) => (
                        <DropdownMenuItem key={a.name} onSelect={() => runAction.mutate({ action: a.name, ids: [data.pk] })}
                          className={cn((g.name === "Danger" || /purge|remove|kill/i.test(a.name)) && "text-state-err focus:text-state-err")}>
                          {a.label}
                        </DropdownMenuItem>
                      ))}
                    </DropdownMenuGroup>
                  ))}
                  {deletable && (
                    <DropdownMenuItem
                      onSelect={openDelete}
                      className="mt-1 border-t border-graphite-800 pt-2 text-state-err focus:text-state-err"
                    >
                      Delete…
                    </DropdownMenuItem>
                  )}
                </DropdownMenuContent>
              </DropdownMenu>
            )}
          </>
        }
      />

      {!isTrainingRun && <Lifecycle fields={data.fieldsets.flatMap((fs) => fs.fields)} status={data.status} />}
      {isEval && evalMetrics && (
        <Suspense fallback={<Skeleton className="mb-8 h-[420px] w-full" />}>
          <EvalPanel metrics={evalMetrics} />
        </Suspense>
      )}
      {resource === "training.trainedmodel" && <RelatedEvals by="model" pk={data.pk} title="How this model scores" />}
      {resource === "training.trainedmodel" && <RelatedMetrics by="model" pk={data.pk} />}
      {resource === "fleet.dataset" && <RelatedEvals by="dataset" pk={data.pk} title="Models evaluated on this dataset" />}
      {resource === "fleet.dataset" && <RelatedMetrics by="dataset" pk={data.pk} />}
      {resource === "videos.videotestset" && <RelatedMetrics by="testset" pk={data.pk} />}
      {resource === "videos.videoevalrun" && <VideoEvalMetrics pk={data.pk} />}

      {isTrainingRun && (
        <Suspense fallback={<Skeleton className="mb-8 h-[420px] w-full" />}>
          <TrainingLivePanel pk={String(data.pk)} />
        </Suspense>
      )}

      <div className="flex flex-col gap-6">
        {data.fieldsets.map((fs, i) => (
          <section key={i} aria-label={fs.title ?? "Fields"}>
            {fs.title && <h2 className="label mb-2 text-[15px] font-bold uppercase tracking-[0.04em] text-graphite-200">{fs.title}</h2>}
            <dl className="grid grid-cols-1 gap-x-8 border-t border-graphite-800 md:grid-cols-2 2xl:grid-cols-3">
              {fs.fields.filter((f) => !(isTrainingRun && HIDDEN_ON_TRAINING.has(f.name)) && !(isEval && evalMetrics && f.name === "metrics")).map((f) => (
                <div key={f.name} className="grid grid-cols-1 gap-x-3 gap-y-0.5 sm:grid-cols-[minmax(6.5rem,12rem)_minmax(0,1fr)] border-b border-graphite-850 py-2 text-[13.5px]">
                  <dt className="text-muted-foreground first-letter:uppercase">{f.label}</dt>
                  <dd className="min-w-0 break-words"><DetailValue cell={f.cell} kind={f.kind} /></dd>
                </div>
              ))}
            </dl>
          </section>
        ))}

        {data.inlines.map((inl) => (
          <section key={inl.title} aria-label={inl.title}>
            <h2 className="label mb-2 text-[15px] font-bold uppercase tracking-[0.04em] text-graphite-200">
              {inl.title} <span className="num ml-1 text-muted-foreground">{inl.rows.length}</span>
            </h2>
            {inl.rows.length === 0 ? (
              <p className="text-[13px] text-muted-foreground">None.</p>
            ) : (
              <ScrollFade className="rounded-md border border-graphite-800">
                <table className="w-full whitespace-nowrap text-[13px]">
                  <thead className="bg-graphite-900 text-left">
                    <tr>
                      {inl.columns.map((c) => (
                        <th key={c.name} className="label whitespace-nowrap px-3 py-2 text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400">{c.label}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {inl.rows.map((r) => (
                      <tr key={String(r.pk)} className="border-t border-graphite-850">
                        {inl.columns.map((c, ci) => (
                          <td key={c.name} className={cn("px-3 py-2 align-top", ci === 0 && "min-w-48 whitespace-normal")}><CellView cell={r.cells[c.name]} kind={c.kind} name={c.name} inline /></td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </ScrollFade>
            )}
          </section>
        ))}

        {data.native_form === false && data.can_change !== false && (
          <p className="text-[12.5px] text-muted-foreground">
            This one is edited on its classic form.{" "}
            <a href={data.classic} className="inline-flex items-center gap-0.5 text-graphite-200 underline underline-offset-4">
              Open it <ArrowUpRight className="size-3" />
            </a>
          </p>
        )}
      </div>
    </>
  )
}

function DetailValue({ cell, kind }: { cell: Cell; kind: ResourceDetail["fieldsets"][number]["fields"][number]["kind"] }) {
  const v = cell?.value
  if (v && typeof v === "object" && !Array.isArray(v) && !cell.ref) {
    return <ObjectValue value={v as Record<string, unknown>} />
  }
  if (Array.isArray(v)) {
    if (v.length === 0) return <span className="text-graphite-600">empty</span>
    if (v.every((x) => typeof x !== "object")) return <span className="num text-[12.5px]">{v.join(", ")}</span>
    return (
      <details>
        <summary className="cursor-pointer text-graphite-200">{v.length} items</summary>
        <pre className="num mt-1 max-h-80 overflow-auto rounded bg-graphite-900 p-2 text-[11.5px] leading-relaxed">{JSON.stringify(v, null, 2)}</pre>
      </details>
    )
  }
  if (typeof v === "string" && v.length > 140) {
    return <span className="whitespace-pre-wrap text-graphite-200">{v}</span>
  }
  return <CellView cell={cell} kind={kind} />
}

/** Primitives inline as a key/value grid; nested objects fold per key. */
function ObjectValue({ value, depth = 0 }: { value: Record<string, unknown>; depth?: number }) {
  const entries = Object.entries(value)
  if (entries.length === 0) return <span className="text-graphite-600">empty</span>
  if (entries.length > 48 || depth > 2) {
    return (
      <details>
        <summary className="cursor-pointer text-graphite-200">{entries.length} keys</summary>
        <pre className="num mt-1 max-h-80 overflow-auto rounded bg-graphite-900 p-2 text-[11.5px] leading-relaxed">{JSON.stringify(value, null, 2)}</pre>
      </details>
    )
  }
  return (
    <span className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-0.5">
      {entries.map(([k, x]) => (
        <span key={k} className="contents">
          <span className="text-muted-foreground">{k}</span>
          {x !== null && typeof x === "object" ? (
            Array.isArray(x) ? (
              <span className="num text-[12px] text-graphite-200">{x.length > 8 ? `${x.length} items` : JSON.stringify(x)}</span>
            ) : (
              <details>
                <summary className="cursor-pointer text-graphite-200">{Object.keys(x as object).length} keys</summary>
                <span className="mt-1 block border-l border-graphite-800 pl-3"><ObjectValue value={x as Record<string, unknown>} depth={depth + 1} /></span>
              </details>
            )
          ) : (
            <span className="num min-w-0 break-all">{typeof x === "number" ? (Number.isInteger(x) ? x : x.toFixed(4)) : String(x)}</span>
          )}
        </span>
      ))}
    </span>
  )
}
