import { Link, useSearchParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { ArrowUpRight } from "lucide-react"
import { api } from "@/lib/api"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import type { Compare } from "./evApi"
import { ClassApTable, ConfusionSection, CurvesSection, EvalLinks, OverallTable, Section, TagCompareSection } from "./CompareSections"

/**
 * "Analyze / compare metrics of selected eval(s)": one column per eval, best
 * mAP@50 first. Opened from a list action (``?resource=&ids=``, which runs
 * that list's own action) or from the evals' tokens (``?evals=base:1,pipeline:7``).
 */
export function EvalCompare() {
  const [params] = useSearchParams()
  const q = params.toString()
  const res = useQuery({ queryKey: ["eval-compare", q], queryFn: () => api.get<Compare>(`/api/evals/compare?${q}`), staleTime: 60_000 })
  const data = res.data
  if (res.error) return <ErrorPanel message={(res.error as Error).message} />
  if (!data) return <TableSkeleton />
  const pair = data.columns.length === 2 && data.columns[0].dataset === data.columns[1].dataset
  const tokens = data.eval_tokens.split(",")
  return (
    <>
      <PageHeader
        title={data.title}
        meta={
          <>
            <span>comparing <span className="num text-graphite-200">{data.columns.length}</span> evaluated model{data.columns.length === 1 ? "" : "s"}</span>
            <span>best value per row is lit; count rows are context, not scored</span>
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={data.classic}>Classic list <ArrowUpRight className="size-3.5" /></a></Button>
            {pair && <Button size="sm" asChild><Link to={`/evals/head-to-head?a=${tokens[1]}&b=${tokens[0]}`}>Head to head</Link></Button>}
          </>
        }
      />
      {data.messages.length > 0 && (
        <ul className="mb-4 flex flex-col gap-1">
          {data.messages.map((m, i) => <li key={i} className={m.level === "warning" || m.level === "error" ? "text-[12.5px] text-state-warn" : "text-[12.5px] text-graphite-200"}>{m.text}</li>)}
        </ul>
      )}
      <div className="flex flex-col gap-8">
        <Section title="Overall metrics">
          <div className="rounded-md border border-graphite-800"><OverallTable columns={data.columns} rows={data.overall_rows} /></div>
        </Section>
        <Section title="Per-eval detail"
          note={<><b className="text-graphite-200">Worst images</b> ranks an eval's own frames by difficulty (missed detections, false positives, wrong class, loose boxes), the worst 10%. <b className="text-graphite-200">Tag analytics</b> re-scores the same eval over slices of its dataset. Neither re-runs the model.</>}>
          <EvalLinks columns={data.columns} />
        </Section>
        <ConfusionSection matrices={data.confusion_matrices} />
        <CurvesSection url={data.tag_compare_url} tokens={data.eval_tokens} />
        <TagCompareSection url={data.tag_compare_url} tokens={data.eval_tokens} />
        {data.class_rows.length > 0 && (
          <Section title="Per-class AP">
            <div className="rounded-md border border-graphite-800"><ClassApTable columns={data.columns} rows={data.class_rows} /></div>
          </Section>
        )}
      </div>
    </>
  )
}
