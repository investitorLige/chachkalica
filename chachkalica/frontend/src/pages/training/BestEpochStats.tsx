import { Link, useParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { ArrowUpRight } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { num } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { ScrollFade } from "@/components/data/ScrollFade"
import { PANEL, type BestEpochCtx } from "./trApi"
import { Note, SectionTitle, Tile, TileStrip } from "./shared"

/**
 * "Show best-epoch statistics" for one run result, native: the checkpointed
 * best epoch's history entry and the ingested validation / test metrics,
 * laid out as tables with the raw YAML (what the classic page prints) one
 * click away.
 */
export function BestEpochStats() {
  const { pk = "" } = useParams()
  const q = useQuery({
    queryKey: ["best-epoch", pk],
    queryFn: () => api.get<BestEpochCtx>(`/api/training/results/${pk}/best-epoch`),
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const d = q.data
  return (
    <>
      <PageHeader
        title={<>Best epoch <span className="text-graphite-400">·</span> {d.run_name}</>}
        crumbs={[
          { label: "Training", to: "/training" },
          { label: "Run results", to: "/training/training.runresult" },
          { label: d.run_name, to: `/training/training.runresult/${d.pk}` },
          { label: "Best epoch" },
        ]}
        meta={
          <>
            <span><span className="text-graphite-200">{d.model_arch || "—"}</span> on <span className="text-graphite-200">{d.train_dataset_name || "—"}</span></span>
            <Link to={`/training/training.trainingrun/${d.run_pk}`} className="underline decoration-graphite-600 underline-offset-4 hover:text-foreground">run #{d.run_pk}</Link>
          </>
        }
        actions={
          <Button variant="ghost" size="sm" asChild>
            <a href={classicUrl(d.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a>
          </Button>
        }
      />

      <p className="mb-4 text-[13px] text-muted-foreground">
        Statistics for the checkpointed best epoch: the model saved as{" "}
        <span className="num break-all text-graphite-200">{d.checkpoint || "—"}</span>.
      </p>

      <TileStrip className="mb-8 sm:grid-cols-4">
        <Tile headline value={d.best_epoch ?? "—"} muted={d.best_epoch == null} label="best epoch" />
        <Tile headline value={num(d.best_loss, 4)} muted={d.best_loss == null} label="best loss" />
        <Tile headline value={num(d.map50, 4)} muted={d.map50 == null} label="mAP50" />
        <Tile headline value={num(d.map50_95, 4)} muted={d.map50_95 == null} label="mAP50–95" />
      </TileStrip>

      {d.error && (
        <div role="alert" className="mb-6 rounded-md border border-state-err/40 bg-state-err/5 px-4 py-2.5 text-[13px]">
          <span className="font-medium text-state-err">Error: </span><span className="num text-[12.5px] text-graphite-200">{d.error}</span>
        </div>
      )}

      <div className="flex flex-col gap-10">
        <section aria-label="Best epoch">
          <SectionTitle sub="from history.yaml">Best epoch</SectionTitle>
          {d.entry ? (
            <Block value={d.entry} yaml={d.entry_yaml} />
          ) : (
            <Note className="mt-0">
              No per-epoch history on disk for this run{" "}
              {d.best_epoch == null
                ? "(it never checkpointed a best epoch, e.g. no val set, or it errored early)."
                : <>(<span className="num">{d.run_dir}/history.yaml</span> is missing or empty).</>}
            </Note>
          )}
        </section>
        {d.test && (
          <section aria-label="Test metrics">
            <SectionTitle>Test metrics</SectionTitle>
            <Block value={d.test} yaml={d.test_yaml} />
          </section>
        )}
        {d.val && (
          <section aria-label="Validation metrics">
            <SectionTitle>Validation metrics</SectionTitle>
            <Block value={d.val} yaml={d.val_yaml} />
          </section>
        )}
        {!d.test && !d.val && <Note className="mt-0">No evaluation metrics ingested for this run yet.</Note>}
      </div>
    </>
  )
}

type Obj = Record<string, unknown>
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v)
const isScalar = (v: unknown) => v === null || ["string", "number", "boolean"].includes(typeof v)

function show(v: unknown): string {
  if (v === null || v === undefined) return "—"
  if (typeof v === "number") return num(v, 4)
  if (typeof v === "boolean") return v ? "yes" : "no"
  if (typeof v === "string") return v
  return JSON.stringify(v)
}

/** A metrics mapping as tables, plus the YAML the classic page prints. */
function Block({ value, yaml }: { value: Obj; yaml: string }) {
  return (
    <div className="flex flex-col gap-3">
      <Tree value={value} />
      {yaml && (
        <details className="group">
          <summary className="cursor-pointer text-[12.5px] text-muted-foreground hover:text-foreground">Raw YAML</summary>
          <pre className="num mt-2 max-h-[24em] overflow-auto rounded-md border border-graphite-800 bg-graphite-900 p-3 text-[12px] leading-relaxed text-graphite-200">{yaml}</pre>
        </details>
      )}
    </div>
  )
}

function Tree({ value, depth = 0 }: { value: Obj; depth?: number }) {
  const entries = Object.entries(value)
  const scalars = entries.filter(([, v]) => isScalar(v) || Array.isArray(v))
  const nested = entries.filter(([, v]) => isObj(v)) as [string, Obj][]
  return (
    <div className={cn("flex flex-col gap-4", depth > 0 && "mt-1")}>
      {scalars.length > 0 && (
        <dl className={cn(PANEL, "grid grid-cols-[repeat(auto-fill,minmax(180px,1fr))] gap-x-6 gap-y-2 px-4 py-3")}>
          {scalars.map(([k, v]) => (
            <div key={k} className="min-w-0">
              <dt className="label truncate text-[11.5px] font-bold uppercase tracking-[0.05em] text-muted-foreground" title={k}>{k}</dt>
              <dd className="num break-all text-[13.5px]">{show(v)}</dd>
            </div>
          ))}
        </dl>
      )}
      {nested.map(([k, v]) => {
        const rows = Object.entries(v)
        // A mapping of mappings of scalars (e.g. per_class) reads best as one table.
        const tabular = rows.length > 0 && rows.every(([, r]) => isObj(r) && Object.values(r).every(isScalar))
        return (
          <div key={k}>
            <h3 className="label mb-1.5 text-[13px] font-bold uppercase tracking-[0.05em] text-graphite-200">{k}</h3>
            {tabular ? <Table rows={rows as [string, Obj][]} /> : <Tree value={v} depth={depth + 1} />}
          </div>
        )
      })}
    </div>
  )
}

function Table({ rows }: { rows: [string, Obj][] }) {
  const cols = [...new Set(rows.flatMap(([, r]) => Object.keys(r)))]
  return (
    <ScrollFade className="rounded-md border border-graphite-800">
      <table className="w-full text-[13px]">
        <thead className="bg-graphite-900 text-left">
          <tr>
            <th className="label px-3 py-2 text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400" />
            {cols.map((c) => <th key={c} className="label whitespace-nowrap px-3 py-2 text-right text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400">{c}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map(([k, r]) => (
            <tr key={k} className="border-t border-graphite-850">
              <td className="px-3 py-2 font-medium">{k}</td>
              {cols.map((c) => <td key={c} className="num whitespace-nowrap px-3 py-2 text-right">{show(r[c])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollFade>
  )
}
