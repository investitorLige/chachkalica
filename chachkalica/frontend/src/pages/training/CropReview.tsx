import { useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, Check, ChevronLeft, ChevronRight, X } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import type { CropReviewCtx } from "./trApi"
import { BoxOverlay, Tile, toastMessages } from "./shared"

const LABEL = "var(--chart-5)"
const FULL = "var(--chart-4)"

/**
 * Person-crop review for a two-stage (people-detect-first) run: what the crop
 * stage built, per dataset, with filters, every crop's labels drawn on, and
 * the approve / reject decision that starts training or stops the run.
 * The decision goes through the classic page's own handler.
 */
export function CropReview() {
  const { pk = "" } = useParams()
  const [params, setParams] = useSearchParams()
  const qc = useQueryClient()
  const q = new URLSearchParams()
  for (const k of ["dataset", "filter", "page"]) if (params.get(k)) q.set(k, params.get(k)!)
  const key = ["crop-review", pk, q.toString()]
  const page = useQuery({
    queryKey: key,
    queryFn: () => api.get<CropReviewCtx>(`/api/training/runs/${pk}/crops${q.toString() ? `?${q}` : ""}`),
    placeholderData: keepPreviousData,
    // The crop stage is still running: watch the crops land.
    refetchInterval: (query) => (query.state.data?.cropping ? 10_000 : false),
  })
  const decide = useMutation({
    mutationFn: (decision: "approve" | "reject") => api.post<CropReviewCtx>(`/api/training/runs/${pk}/crops${q.toString() ? `?${q}` : ""}`, { decision }),
    onSuccess: (res) => {
      toastMessages(res.messages)
      qc.setQueryData(key, res)
      qc.invalidateQueries({ queryKey: ["resource", "training.trainingrun"] })
    },
    onError: (e: Error) => toast.error(e.message),
  })
  const [confirmReject, setConfirmReject] = useState(false)

  if (page.error) return <ErrorPanel message={(page.error as Error).message} />
  if (!page.data) return <TableSkeleton />
  const d = page.data
  const s = d.selected?.summary ?? {}
  const go = (patch: Record<string, string | number | null>) =>
    setParams((cur) => {
      const n = new URLSearchParams(cur)
      for (const [k, v] of Object.entries(patch)) { if (v === null) n.delete(k); else n.set(k, String(v)) }
      return n
    })
  const detail = `/training/${d.resource}/${d.pk}`

  const pager = (
    <div className="flex items-center gap-1.5">
      <Button variant="outline" size="icon-sm" aria-label="Previous page" disabled={d.page <= 1 || page.isFetching} onClick={() => go({ page: d.page - 1 })}><ChevronLeft /></Button>
      <span className="num px-1 text-[12.5px] text-muted-foreground">page {d.page} / {d.pages}</span>
      <Button variant="outline" size="icon-sm" aria-label="Next page" disabled={d.page >= d.pages || page.isFetching} onClick={() => go({ page: d.page + 1 })}><ChevronRight /></Button>
    </div>
  )

  return (
    <>
      <PageHeader
        title={<>Person crops <span className="text-graphite-400">·</span> run #{d.pk}</>}
        crumbs={[
          { label: "Training", to: "/training" },
          { label: d.resource === "training.finetuningrun" ? "Fine-tuning runs" : "Runs", to: `/training/${d.resource}` },
          { label: d.label, to: detail },
          { label: "Person crops" },
        ]}
        meta={<><StatusBadge status={d.status} detail={d.status_display} /><span className="text-graphite-200">{d.label}</span></>}
        actions={
          <Button variant="ghost" size="sm" asChild>
            <a href={classicUrl(d.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a>
          </Button>
        }
      />

      {d.awaiting_review && (
        <section aria-label="Decision" className="band mb-6 flex flex-wrap items-center gap-x-6 gap-y-3 rounded-md px-4 py-3 text-graphite-950">
          <p className="min-w-0 flex-1 text-[13.5px]">
            These crops are what the model will be trained on. Approve to start training on them.
          </p>
          <div className="flex gap-2">
            <Button size="sm" className="bg-graphite-950 text-graphite-50 hover:bg-graphite-900" disabled={decide.isPending} onClick={() => decide.mutate("approve")}>
              <Check className="size-3.5" /> Approve &amp; start training
            </Button>
            <Button size="sm" variant="outline" className="border-graphite-950/40 bg-transparent text-graphite-950 hover:bg-graphite-950/10 dark:bg-transparent dark:hover:bg-graphite-950/10" disabled={decide.isPending} onClick={() => setConfirmReject(true)}>
              <X className="size-3.5" /> Reject
            </Button>
          </div>
        </section>
      )}

      {d.datasets.length === 0 ? (
        <p className="rounded-md border border-dashed border-graphite-700 px-4 py-6 text-[13.5px] text-muted-foreground">
          No person crops on disk for this run.{" "}
          {d.cropping ? "The crop stage is still running; this page checks again every 10 seconds." : "They are built when the run is launched, and cleared once training finishes."}
        </p>
      ) : (
        <>
          <div role="tablist" aria-label="Dataset" className="mb-4 flex flex-wrap items-center gap-1">
            <span className="label mr-2 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Dataset</span>
            {d.datasets.map((ds) => (
              <button
                key={ds.key}
                role="tab"
                aria-selected={ds.active}
                onClick={() => go({ dataset: ds.key, filter: null, page: null })}
                className={cn("rounded-[3px] px-2.5 py-1 text-[12.5px]", ds.active ? "bg-graphite-800 text-foreground" : "text-muted-foreground hover:bg-graphite-900")}
              >
                <span className="label uppercase tracking-[0.04em]">{ds.role}</span> · {ds.name}
              </button>
            ))}
          </div>

          <div className="mb-6 grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-4 xl:grid-cols-7">
            <Tile value={s.frames ?? "?"} label="source frames" />
            <Tile value={s.frames_with_people ?? 0} label="frames with people" />
            <Tile value={s.frames_without_people ?? 0} label={<>no person ({s.full_frame_fallback ? "kept whole" : "dropped"})</>} />
            <Tile value={s.person_crops ?? 0} label="person crops" />
            <Tile value={s.full_frames ?? 0} label="whole-frame samples" />
            <Tile value={<>{s.labels_dropped ?? 0}<span className="text-muted-foreground"> / {s.labels_total ?? 0}</span></>} label="labels dropped (outside every crop)" />
            <Tile value={s.frames_with_dropped_labels ?? 0} label="frames that lost labels" />
          </div>

          <div className="mb-4 flex flex-wrap items-center gap-x-4 gap-y-2">
            <div role="tablist" aria-label="Show" className="flex flex-wrap gap-1">
              {d.filters.map((f) => (
                <button
                  key={f.key}
                  role="tab"
                  aria-selected={f.active}
                  onClick={() => go({ filter: f.key, page: null })}
                  className={cn("rounded-[3px] border px-2.5 py-1 text-[12.5px]", f.active ? "border-transparent bg-graphite-800 text-fluoro" : "border-graphite-800 text-graphite-200 hover:bg-graphite-900")}
                >
                  {f.label}
                </button>
              ))}
            </div>
            <span className="text-[12.5px] text-muted-foreground"><span className="num text-graphite-200">{d.matched.toLocaleString()}</span> sample(s)</span>
            <span className="ml-auto">{pager}</span>
          </div>

          {d.cards.length === 0 ? (
            <p className="text-[13.5px] text-muted-foreground">No samples match this filter.</p>
          ) : (
            <div className={cn("grid grid-cols-[repeat(auto-fill,minmax(190px,1fr))] gap-2.5", page.isFetching && "opacity-70")}>
              {d.cards.map((c, i) => {
                const e = c.entry
                return (
                  <figure key={`${e.crop_image}-${i}`} className="overflow-hidden rounded-md border bg-graphite-900 text-[11.5px]" style={{ borderColor: e.full_frame ? FULL : "var(--graphite-800)" }}>
                    <div className="relative bg-black">
                      <img src={classicUrl(c.image_url)} loading="lazy" alt="" className="block h-auto w-full" />
                      <BoxOverlay boxes={c.boxes.map((b) => ({ ...b, label: b.name }))} color={LABEL} />
                    </div>
                    <figcaption className="space-y-1 px-2 py-1.5 leading-snug">
                      <div className="flex flex-wrap gap-1">
                        <Tag style={e.full_frame ? { background: FULL, color: "white" } : undefined}>{e.full_frame ? "whole frame" : "person crop"}</Tag>
                        <Tag>{e.labels ?? 0} label(s)</Tag>
                        {!!e.source_labels_dropped && (
                          <Tag className="bg-state-warn text-graphite-950" title="labels in the source frame outside every person crop">
                            frame lost {e.source_labels_dropped}/{e.source_labels}
                          </Tag>
                        )}
                      </div>
                      <div className="break-all text-graphite-200" title={e.source_image_path}>{c.source_name}</div>
                      {e.crop_size && (
                        <div className="num text-muted-foreground">
                          {e.crop_size[0]}×{e.crop_size[1]} @ ({e.offset?.[0]}, {e.offset?.[1]})
                        </div>
                      )}
                    </figcaption>
                  </figure>
                )
              })}
            </div>
          )}
          <div className="mt-4 flex justify-end">{pager}</div>
        </>
      )}

      <p className="mt-8 text-[13px]">
        <Link to={detail} className="text-graphite-200 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">Back to run #{d.pk}</Link>
      </p>

      <Dialog open={confirmReject} onOpenChange={setConfirmReject}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Reject these crops?</DialogTitle>
            <DialogDescription>
              Deletes the crops and stops run #{d.pk}. Fix the experiment and generate a new run, or relaunch this one to re-crop.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirmReject(false)}>Cancel</Button>
            <Button className="bg-state-err text-white hover:bg-state-err/90" onClick={() => { setConfirmReject(false); decide.mutate("reject") }}>
              Delete crops &amp; stop the run
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}

function Tag({ children, className, style, title }: { children: React.ReactNode; className?: string; style?: React.CSSProperties; title?: string }) {
  return <span title={title} style={style} className={cn("rounded-[3px] bg-graphite-800 px-1.5 text-graphite-200", className)}>{children}</span>
}
