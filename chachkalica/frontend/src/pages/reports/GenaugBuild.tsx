import { useEffect, useState } from "react"
import { Link, useParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, Square } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import type { BuildCounters, BuildReport, ManifestRecord, Msg } from "./rpApi"
import { toastMessages } from "./rpApi"
import { ClassicLink, Note, PANEL, ProgressLine, Section, Strip } from "./rpUi"

const BUILDS = "/more/genaug.augbuild"
const POLL_MS = 5000

const trunc = (s: string | undefined, n: number) => (!s ? "" : s.length > n ? `${s.slice(0, n - 1)}…` : s)

/**
 * A GenAug dataset build: its settings, live counters while it runs (the
 * classic progress poll), the summary once it ends, how to train on it, and
 * the newest generated variants with their verdicts. When the build finishes
 * the report is fetched again, as the classic page reloads.
 */
export function GenaugBuild() {
  const { pk = "" } = useParams()
  const qc = useQueryClient()
  const key = ["genaug-build", pk]
  const q = useQuery({ queryKey: key, queryFn: () => api.get<BuildReport>(`/api/genaug/builds/${pk}`) })
  const cancel = useMutation({
    mutationFn: () => api.post<BuildReport & { messages: Msg[] }>(`/api/genaug/builds/${pk}`, { action: "cancel" }),
    onSuccess: (res) => { toastMessages(res.messages); qc.setQueryData(key, res) },
    onError: (e: Error) => toast.error(e.message),
  })
  const b = q.data
  const [live, setLive] = useState<BuildCounters | null>(null)

  // Counters poll while the build runs; on the terminal state, re-ask the whole report once.
  const terminal = live?.terminal ?? b?.counters.terminal ?? true
  useEffect(() => {
    if (!b || b.counters.terminal) return
    let stop = false
    let timer: ReturnType<typeof setTimeout>
    const poll = async () => {
      try {
        const c = await api.get<BuildCounters>(classicUrl(b.urls.progress))
        if (stop) return
        setLive(c)
        if (c.terminal) { setLive(null); qc.invalidateQueries({ queryKey: key }); return }
        timer = setTimeout(poll, POLL_MS)
      } catch {
        if (!stop) timer = setTimeout(poll, POLL_MS * 3)
      }
    }
    poll()
    return () => { stop = true; clearTimeout(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [b?.pk, b?.counters.terminal])

  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!b) return <TableSkeleton />
  const c = live ?? b.counters
  const done = c.terminal ? 1 : c.variants_planned ? c.variants_attempted / c.variants_planned : 0
  const image = classicUrl(b.urls.image)

  return (
    <>
      <PageHeader
        title={<>Build <span className="text-graphite-400">·</span> {b.output_name}</>}
        crumbs={[{ label: "More", to: "/more" }, { label: "GenAug builds", to: BUILDS }, { label: `#${b.pk}`, to: `${BUILDS}/${b.pk}` }, { label: "Report" }]}
        meta={
          <>
            <StatusBadge status={c.status} />
            <span>
              <Link to={`/datasets/fleet.dataset/${b.source_dataset_pk}`} className="text-graphite-200 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{b.source_dataset}</Link>
              {" → "}
              {b.output_dataset_pk
                ? <Link to={`/datasets/fleet.dataset/${b.output_dataset_pk}`} className="text-graphite-200 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{b.output_name}</Link>
                : <span className="text-graphite-200">{b.output_name}</span>}
            </span>
            <span><span className="num">{b.prompt_count}</span> prompt(s)</span>
            <span>fraction <span className="num">{b.fraction}</span></span>
            <span><span className="num">{b.variants_per_image}</span> variant(s)/image</span>
            <span>editor <span className="num text-graphite-200">{b.editor}{b.editor === "firered" && <> {b.transformer}{b.lightning && " + lightning"}</>}</span></span>
          </>
        }
        actions={
          <>
            <ClassicLink href={b.urls.classic} />
            {b.urls.studio && (
              <Button variant="outline" size="sm" asChild>
                <a href={classicUrl(b.urls.studio)}>Studio <ArrowUpRight className="size-3.5" /></a>
              </Button>
            )}
            {!terminal && (
              <Button size="sm" variant="outline" className="border-state-err/50 text-state-err hover:text-state-err"
                disabled={cancel.isPending || c.status === "cancel_requested"} onClick={() => cancel.mutate()}>
                <Square className="size-3.5" /> Stop after the current image
              </Button>
            )}
          </>
        }
      />

      <div className="flex flex-col gap-8">
        <div className="flex flex-col gap-3">
          <ProgressLine value={done} />
          {c.waiting_reason && (
            <div role="status" className="rounded-md border border-state-warn/40 bg-state-warn/5 px-4 py-2.5 text-[13px] text-graphite-200">
              <span className="text-state-warn">Waiting for the GPU:</span> {c.waiting_reason}
            </div>
          )}
          {c.last_error && (
            <div role="alert" className="rounded-md border border-state-err/40 bg-state-err/5 px-4 py-2.5 text-[13px] whitespace-pre-wrap text-state-err">{c.last_error}</div>
          )}
          <Strip
            cols="sm:grid-cols-3 xl:grid-cols-9"
            cells={[
              { v: c.images_total.toLocaleString(), l: "source images" },
              { v: c.images_selected.toLocaleString(), l: "images augmented" },
              { v: c.variants_attempted.toLocaleString(), l: "variants attempted" },
              { v: c.variants_planned.toLocaleString(), l: "planned" },
              { v: c.variants_accepted.toLocaleString(), l: "accepted", tone: c.variants_accepted ? "ok" : undefined },
              { v: c.variants_rejected.toLocaleString(), l: "rejected" },
              { v: c.variants_errored.toLocaleString(), l: "errors", tone: c.variants_errored ? "err" : undefined },
              { v: c.variants_cached.toLocaleString(), l: "from cache" },
              { v: c.acceptance_rate == null ? "—" : `${c.acceptance_rate}%`, l: "acceptance", tone: c.acceptance_rate == null ? "dim" : undefined },
            ]}
          />
          {b.counters.terminal && (
            <pre className={cn(PANEL, "w-fit px-4 py-3 font-mono text-[12.5px] text-graphite-50")}>{b.summary}</pre>
          )}
        </div>

        <Section title="Train on it">
          <p className="max-w-[90ch] text-[13.5px] text-graphite-200">
            Add <b className="text-graphite-50">{b.output_name}</b> to an experiment as a <b className="text-graphite-50">train</b> dataset with label source{" "}
            <b className="text-graphite-50">source labels</b>. Keep your val/test sets as they are — just not {b.source_dataset} itself, which this dataset
            contains. The flip/crop checkboxes still apply on top at training time. Every generated file is traceable through{" "}
            <span className="num">genaug_manifest.jsonl</span> in the dataset folder.
          </p>
        </Section>

        <Section title="Latest variants" note="newest first; labels drawn are the source's">
          {b.records.length === 0 ? (
            <Note className="mt-0">Nothing generated yet.</Note>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-3">
              {b.records.map((r, i) => <Variant key={`${r.source}-${r.generated}-${i}`} r={r} image={image} />)}
            </div>
          )}
        </Section>
      </div>
    </>
  )
}

function Variant({ r, image }: { r: ManifestRecord; image: string }) {
  const q = (kind?: string) => {
    const p = new URLSearchParams({ source: r.source ?? "", generated: r.generated ?? "", boxes: "1" })
    if (kind) p.set("kind", kind)
    return `${image}&${p}`
  }
  return (
    <figure className="flex flex-col gap-1 rounded-md border border-graphite-800 bg-graphite-900 p-1.5 text-[12.5px]">
      {r.cache ? (
        <a href={q()} target="_blank" rel="noreferrer" className="block">
          <img loading="lazy" src={q()} alt={r.augmentation ?? r.source} className="h-[170px] w-full rounded-[3px] bg-graphite-950 object-contain hover:ring-2 hover:ring-fluoro" />
        </a>
      ) : (
        <div className="flex h-[170px] items-center justify-center rounded-[3px] bg-graphite-950 text-muted-foreground">no image</div>
      )}
      <figcaption className="flex flex-col gap-0.5 px-1 pb-0.5">
        <div><b className="font-medium text-graphite-50">{r.augmentation}</b> <span className="text-muted-foreground">· seed <span className="num">{r.seed}</span>{r.cached && " · cached"}</span></div>
        <div className="num truncate text-[12px] text-muted-foreground" title={r.source}>{trunc(r.source, 40)}</div>
        {(r.references ?? []).map((ref) => <div key={ref} className="num truncate text-[12px] text-muted-foreground" title={ref}>+ ref {trunc(ref, 36)}</div>)}
        {r.error ? <div className="font-medium text-state-err" title={r.error}>error: {trunc(r.error, 120)}</div>
          : r.accepted ? <div className="font-medium text-state-ok">✓ accepted</div>
            : <div className="font-medium text-state-err">✗ {r.validation?.reason || "rejected"}</div>}
        <a href={q("source")} target="_blank" rel="noreferrer" className="w-fit text-[12px] text-graphite-400 underline-offset-4 hover:text-foreground hover:underline">original</a>
      </figcaption>
    </figure>
  )
}
