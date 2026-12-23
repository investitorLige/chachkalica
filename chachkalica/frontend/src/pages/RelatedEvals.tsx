import { Link } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { api } from "@/lib/api"
import { routes } from "@/lib/nav"
import type { EvalCell, Summary } from "@/lib/types"
import { cn } from "@/lib/utils"
import { StatusBadge } from "@/components/StatusBadge"
import { Skeleton } from "@/components/ui/skeleton"
import { seq, seqInk } from "@/components/visual/scales"

/**
 * Every eval that touches this model (or dataset), latest per pair, ranked by
 * mAP50. Read from the combined-eval summary so it uses the same rules
 * (stale detection, section scoping) as the eval list.
 */
export function RelatedEvals({ by, pk, title }: { by: "model" | "dataset"; pk: string | number; title: string }) {
  const param = by === "model" ? "trained_model__id__exact" : "dataset__id__exact"
  const { data, isLoading } = useQuery({
    queryKey: ["related-evals", by, pk],
    queryFn: () => api.get<Summary>(`/api/r/eval_pipelines/combinedeval/summary?folder=all&${param}=${encodeURIComponent(String(pk))}`),
  })
  if (isLoading) return <Skeleton className="mb-8 h-40 w-full" />
  const cells = data?.view?.type === "eval_matrix" ? data.view.cells : []
  const ranked = [...cells].sort((a, b) => (b.map50 ?? -1) - (a.map50 ?? -1))
  const nameOf = (c: EvalCell) => (by === "model" ? c.dataset : c.model)

  return (
    <section aria-label={title} className="mb-8">
      <h2 className="label mb-2 flex items-baseline gap-2 text-[15px] font-bold uppercase tracking-[0.04em] text-graphite-200">
        {title} <span className="num text-[13px] font-medium text-muted-foreground">{ranked.length}</span>
      </h2>
      {ranked.length === 0 ? (
        <p className="rounded-md border border-dashed border-graphite-700 px-4 py-5 text-[13.5px] text-muted-foreground">
          No evals yet. {by === "model" ? "Run Evaluate from this model’s Actions." : "Evaluate a model on this dataset from Models → Actions."}
        </p>
      ) : (
        <ul className="flex flex-col gap-1 rounded-md border border-graphite-800 bg-graphite-900 p-2">
          {ranked.map((c) => (
            <li key={String(c.pk)}>
              <Link to={routes.detail("evals", "eval_pipelines.combinedeval", c.pk)}
                className="grid grid-cols-[minmax(0,16rem)_minmax(0,1fr)_auto] items-center gap-3 rounded-sm px-2 py-1 hover:bg-graphite-850 md:grid-cols-[minmax(0,18rem)_minmax(0,1fr)_7rem_5rem]">
                <span className="truncate text-[13px]" title={nameOf(c)}>{nameOf(c)}</span>
                <span aria-hidden className="relative h-5 rounded-[3px] bg-graphite-850">
                  {c.map50 != null && (
                    <span className="absolute inset-y-0 left-0 flex items-center justify-end rounded-[3px] pr-1.5"
                      style={{ width: `${Math.max(c.map50 * 100, 8)}%`, background: seq(c.map50) }}>
                      <span className="num text-[11px]" style={{ color: seqInk(c.map50) }}>{c.map50.toFixed(3)}</span>
                    </span>
                  )}
                </span>
                <span className="hidden md:block"><StatusBadge status={c.status} /></span>
                <span className={cn("num text-right text-[12px] text-muted-foreground")}>{c.map50_95 != null ? c.map50_95.toFixed(3) : "—"}</span>
              </Link>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-1.5 text-[12px] text-muted-foreground">Bar: mAP50 of the latest eval per {by === "model" ? "dataset" : "model"}. Right column: mAP50–95.</p>
    </section>
  )
}
