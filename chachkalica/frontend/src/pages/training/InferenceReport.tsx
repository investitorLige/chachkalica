import { useEffect, useRef, useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, ChevronLeft, ChevronRight, Square } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge, toneOf } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { ScrollFade } from "@/components/data/ScrollFade"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { fixed, PANEL, type InferenceReportCtx, type InfRow, type InfRun, type Pctl } from "./trApi"
import { Note, SectionTitle, Tile, toastMessages } from "./shared"

const POLL_MS = 2_000

/**
 * A dataset inference run's timing report, native: what ran, the three
 * clocks (model, round trip, wall), where the frame goes, the geometry, and
 * every image with its detections. While the run is live the page follows
 * the classic `report-progress/` poll and appends rows; once it ends the
 * summary is re-read from the server, as the classic page reloads.
 */
export function InferenceReport() {
  const { pk = "" } = useParams()
  const [params, setParams] = useSearchParams()
  const only = params.get("only") === "detections"
  const key = ["inference-report", pk, only]
  const q = useQuery({
    queryKey: key,
    queryFn: () => api.get<InferenceReportCtx>(`/api/datasets/inference-runs/${pk}/report${only ? "?only=detections" : ""}`),
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return (
    <Report
      key={`${q.data.pk}-${only}-${q.dataUpdatedAt}`}
      ctx={q.data}
      queryKey={key}
      setOnly={(v) => setParams((cur) => { const n = new URLSearchParams(cur); if (v) n.set("only", "detections"); else n.delete("only"); return n })}
    />
  )
}

type Progress = { run: InfRun; results: InfRow[] }

function Report({ ctx, queryKey, setOnly }: { ctx: InferenceReportCtx; queryKey: unknown[]; setOnly: (v: boolean) => void }) {
  const qc = useQueryClient()
  const [run, setRun] = useState<InfRun>(ctx.run)
  const [rows, setRows] = useState<InfRow[]>(ctx.rows)
  const lastSeq = useRef(ctx.last_seq)
  const [open, setOpen] = useState<number | null>(null)
  const [confirmStop, setConfirmStop] = useState(false)

  // Live: the same poll as the classic page. Not a heartbeat; the run goes on without it.
  useEffect(() => {
    if (ctx.run.terminal) return
    let alive = true
    let timer: ReturnType<typeof setTimeout>
    const poll = async () => {
      try {
        const data = await api.get<Progress>(`${classicUrl(ctx.urls.progress)}?run=${ctx.pk}&after=${lastSeq.current}`)
        if (!alive) return
        if (data.results.length) {
          if (ctx.live_append) setRows((cur) => [...cur, ...data.results].slice(0, ctx.row_limit))
          lastSeq.current = Math.max(lastSeq.current, ...data.results.map((r) => r.seq))
        }
        setRun((cur) => ({ ...cur, ...data.run }))
        // The finished run's statistics come from the server; ask for them once.
        if (data.run.terminal) { qc.invalidateQueries({ queryKey }); return }
        timer = setTimeout(poll, POLL_MS)
      } catch {
        // A transient failure must not end the live view: back off and retry.
        if (alive) timer = setTimeout(poll, POLL_MS * 3)
      }
    }
    poll()
    return () => { alive = false; clearTimeout(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const stop = useMutation({
    mutationFn: () => api.post<InferenceReportCtx>(`/api/datasets/inference-runs/${ctx.pk}/cancel`, {}),
    onSuccess: (res) => {
      toastMessages(res.messages)
      setRun(res.run)
      qc.invalidateQueries({ queryKey: ["resource", "fleet.datasetinferencerun"] })
    },
    onError: (e: Error) => toast.error(e.message),
  })

  const t = ctx.timings ?? {}
  const roundTrip = (run.timing_source ?? t.timing_source) === "request"
  const fps = run.fps ?? t.fps ?? null
  const terminal = run.terminal
  const shownTotal = ctx.live_append ? Math.max(ctx.total_rows, rows.length) : ctx.total_rows
  const maxStage = Math.max(1, ...ctx.stage_rows.map((s) => s.percent))
  const imageUrl = classicUrl(ctx.urls.image)

  return (
    <>
      <PageHeader
        title={ctx.title}
        crumbs={[
          { label: "Datasets", to: "/datasets" },
          { label: "Inference runs", to: "/datasets/fleet.datasetinferencerun" },
          { label: `#${ctx.pk}` },
        ]}
        meta={
          <>
            <StatusBadge status={run.status} />
            {ctx.dataset_pk ? (
              <Link to={`/datasets/fleet.dataset/${ctx.dataset_pk}`} className="text-graphite-200 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{ctx.dataset}</Link>
            ) : (
              <span className="text-graphite-200">{ctx.dataset}</span>
            )}
            <span>{ctx.model_label}</span>
            <span>{ctx.model_source_display}</span>
            <span>pipeline <span className="num text-graphite-200">{ctx.pipeline}</span></span>
            <span>{ctx.image_limit ? `capped at ${ctx.image_limit} image(s)` : "all images"}</span>
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild>
              <a href={classicUrl(ctx.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a>
            </Button>
            {!terminal && (
              <Button variant="outline" size="sm" className="border-state-err/50 text-state-err hover:text-state-err" disabled={stop.isPending || run.status === "cancel_requested"} onClick={() => setConfirmStop(true)}>
                <Square className="size-3 fill-current" /> {run.status === "cancel_requested" ? "Stopping…" : "Stop this run"}
              </Button>
            )}
          </>
        }
      />

      <ProgressBand run={run} />

      {run.last_error && (
        <div role="alert" className="mb-6 rounded-md border border-state-err/40 bg-state-err/5 px-4 py-2.5 text-[13px]">
          <span className="num text-[12.5px] text-graphite-200">{run.last_error}</span>
        </div>
      )}

      <section aria-label="Speed" className="mb-10">
        <SectionTitle>Speed</SectionTitle>
        {roundTrip && (
          <p className="mb-3 max-w-[820px] rounded-md border border-state-warn/40 bg-state-warn/5 px-4 py-2.5 text-[13px] text-graphite-200">
            The trainer reported no per-call timing, so these numbers are the <strong className="text-foreground">whole round trip</strong> (HTTP,
            JSON and the worker included), not the model alone. Rebuild the trainer image to get the model's own time; until then read this
            as an upper bound on the frame cost.
          </p>
        )}
        <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-3 xl:grid-cols-6">
          <Tile headline value={fixed(fps)} muted={fps == null} label={roundTrip ? "fps, round trip" : "fps, model"} />
          <Tile headline value={fixed(run.p50_ms)} muted={run.p50_ms == null} label="median ms / image" />
          <Tile value={fixed(t.model_ms?.p90)} muted={t.model_ms?.p90 == null} label="p90 ms, model" />
          <Tile value={fixed(t.request_fps)} muted={t.request_fps == null} label="fps, round trip" />
          <Tile value={fixed(t.wall_fps)} muted={t.wall_fps == null} label="fps, wall clock" />
          <Tile value={t.images_timed ?? 0} label="images timed" />
        </div>
        <Note>
          Three clocks, on purpose. <strong className="text-graphite-200">Model</strong> is what the trainer measured around its own inference
          call (image read, preprocess, forward, postprocess, synchronized at the end) and is the number a deployment gets.{" "}
          <strong className="text-graphite-200">Round trip</strong> adds the HTTP call to the trainer and this worker's own work; the gap between
          the two <em>is</em> the wrapper overhead, which is why both are shown. <strong className="text-graphite-200">Wall clock</strong> is the
          whole run divided by its images, so it also carries the database writes between images. The first{" "}
          <span className="num">{t.warmup ?? ctx.warmup ?? "—"}</span> call(s) are warmup and counted in none of them.
        </Note>

        {t.model_ms || t.request_ms ? (
          <ScrollFade className="mt-4 w-fit max-w-full rounded-md border border-graphite-800">
            <table className="text-[13px]">
              <thead className="bg-graphite-900">
                <tr>
                  <Th left>Per image</Th>
                  {["mean", "p50", "p90", "p99", "min", "max"].map((h) => <Th key={h}>{h}</Th>)}
                </tr>
              </thead>
              <tbody>
                {t.model_ms && <PctlRow label="model ms" p={t.model_ms} />}
                {t.request_ms && <PctlRow label="round trip ms" p={t.request_ms} />}
              </tbody>
            </table>
          </ScrollFade>
        ) : (
          <p className="mt-4 rounded-md border border-dashed border-graphite-700 px-4 py-3 text-[13px] text-muted-foreground">
            Nothing timed yet. {terminal ? "Every image failed; see the failures below." : "Numbers appear as images are run, and the full tables when the run ends."}
          </p>
        )}

        {ctx.stage_rows.length > 0 && (
          <div className="mt-8">
            <h3 className="label mb-2 text-[13px] font-bold uppercase tracking-[0.05em] text-graphite-200">Where the frame goes</h3>
            <div className={cn(PANEL, "max-w-[720px] px-4 py-3")}>
              {ctx.stage_rows.map((s) => (
                <div key={s.name} className="grid grid-cols-[minmax(90px,140px)_1fr_auto_auto] items-center gap-3 py-1 text-[13px]">
                  <span className="truncate">{s.name}</span>
                  <span aria-hidden className="h-2 rounded-full bg-graphite-800">
                    <span className="block h-full rounded-full" style={{ width: `${(s.percent / maxStage) * 100}%`, background: "var(--chart-2)" }} />
                  </span>
                  <span className="num w-14 text-right">{s.percent}%</span>
                  <span className="num w-20 text-right text-muted-foreground">{s.mean_ms == null ? "—" : `${s.mean_ms.toFixed(2)} ms`}</span>
                </div>
              ))}
            </div>
            <Note>
              Read the <em>shares</em>, not the absolutes: attributing stages needs the GPU synchronized at every boundary, which inflates the
              total being split. A preprocess share far above the forward's is the usual sign of a bundle exported before the GPU-resident
              path; the fix is a re-export, not a faster card.
            </Note>
          </div>
        )}
      </section>

      <section aria-label="What ran" className="mb-10">
        <SectionTitle>What ran</SectionTitle>
        <dl className={cn(PANEL, "grid max-w-[720px] grid-cols-[auto_1fr] gap-x-6 gap-y-1.5 px-4 py-3 text-[13px]")}>
          {ctx.geometry.map((g) => (
            <div key={g.label} className="contents">
              <dt className="whitespace-nowrap text-muted-foreground">{g.label}</dt>
              <dd className={cn("num break-all", g.value === "chachak default" && "text-muted-foreground")}>{String(g.value)}</dd>
            </div>
          ))}
        </dl>
        <Note>
          The geometry is the model's own recorded pipeline unless it was overridden on the form. Serving a model through different geometry
          than it was trained with is quietly wrong rather than an error, so the run records exactly what it used.
        </Note>
      </section>

      <section aria-label="Images">
        <SectionTitle sub={`${rows.length.toLocaleString()}${shownTotal > rows.length ? ` of ${shownTotal.toLocaleString()} (first ${ctx.row_limit})` : ""}`}>Images</SectionTitle>
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2">
          <div role="tablist" aria-label="Which images" className="flex gap-1">
            {[["all", false], ["with detections", true]].map(([label, v]) => (
              <button
                key={String(label)}
                role="tab"
                aria-selected={ctx.only_detections === v}
                onClick={() => setOnly(v as boolean)}
                className={cn("rounded-[3px] border px-2.5 py-1 text-[12.5px]", ctx.only_detections === v ? "border-transparent bg-graphite-800 text-fluoro" : "border-graphite-800 text-graphite-200 hover:bg-graphite-900")}
              >
                {label === "all" ? "All images" : "Only images with detections"}
              </button>
            ))}
          </div>
          <span className="text-[12.5px] text-muted-foreground">
            Click an image to see the model's boxes drawn on it. Boxes are stored per image, so this costs no GPU.
            {ctx.only_detections && !terminal && " The filtered view does not follow the live run."}
          </span>
        </div>
        {rows.length === 0 ? (
          <p className="rounded-md border border-dashed border-graphite-700 px-4 py-6 text-[13.5px] text-muted-foreground">
            {terminal ? "No images to show." : "Waiting for the first image…"}
          </p>
        ) : (
          <ScrollFade className="rounded-md border border-graphite-800">
            <table className="w-full text-[13px]">
              <thead className="bg-graphite-900">
                <tr>
                  <Th>#</Th><Th left>Image</Th><Th left>File</Th><Th>Detections</Th><Th>Model ms</Th><Th>Round trip ms</Th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={r.pk} className="border-t border-graphite-850 hover:bg-graphite-900">
                    <td className="num w-14 px-3 py-1.5 text-right align-top text-muted-foreground">{r.seq}</td>
                    <td className="w-[100px] px-3 py-1.5">
                      <button type="button" onClick={() => setOpen(i)} className="block rounded-[3px] focus-visible:outline-2 focus-visible:outline-fluoro" title="Open with the model's boxes drawn on">
                        <img loading="lazy" src={`${imageUrl}?result=${r.pk}`} alt={r.image} className="h-[60px] w-[84px] rounded-[3px] bg-graphite-800 object-cover" />
                      </button>
                    </td>
                    <td className="px-3 py-1.5 align-top">
                      <span className="break-all">{r.image}</span>
                      {r.error && <div className="mt-0.5 text-[12px] text-state-err">{r.error}</div>}
                    </td>
                    <td className={cn("num px-3 py-1.5 text-right align-top", r.detections === 0 && "text-muted-foreground")}>{r.detections}</td>
                    <td className="num px-3 py-1.5 text-right align-top">{fixed(r.model_ms)}</td>
                    <td className="num px-3 py-1.5 text-right align-top">{fixed(r.request_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollFade>
        )}
      </section>

      <Lightbox rows={rows} index={open} setIndex={setOpen} imageUrl={imageUrl} />

      <Dialog open={confirmStop} onOpenChange={setConfirmStop}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Stop this run?</DialogTitle>
            <DialogDescription>
              It stops after the current image. The images already measured are kept: their numbers are still true of the model.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirmStop(false)}>Cancel</Button>
            <Button className="bg-state-err text-white hover:bg-state-err/90" onClick={() => { setConfirmStop(false); stop.mutate() }}>Stop the run</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}

function ProgressBand({ run }: { run: InfRun }) {
  const tone = toneOf(run.status)
  const live = tone === "run"
  const share = run.images_total ? Math.min(1, run.images_processed / run.images_total) : null
  const cell = (label: string, value: React.ReactNode) => (
    <div>
      <div className={cn("label text-[12px] font-bold uppercase tracking-[0.06em]", live ? "text-graphite-800" : "text-muted-foreground")}>{label}</div>
      <div className="num text-[17px] leading-tight">{value}</div>
    </div>
  )
  return (
    <div className={cn("relative mb-6 flex flex-wrap items-center gap-x-8 gap-y-2 overflow-hidden rounded-md px-4 py-3", live ? "band" : "bg-graphite-900")}>
      {cell("Images", <>{run.images_processed.toLocaleString()}{run.images_total ? <span className={live ? "text-graphite-700" : "text-muted-foreground"}>/{run.images_total.toLocaleString()}</span> : null}</>)}
      {cell("Detections", run.detections_total.toLocaleString())}
      {cell("Failures", <span className={cn(run.errors_count > 0 && !live && "text-state-err")}>{run.errors_count.toLocaleString()}</span>)}
      {share !== null && (
        <div aria-hidden className={cn("absolute inset-x-0 bottom-0 h-[3px]", live ? "bg-graphite-950/20" : "bg-graphite-800")}>
          <div className={cn("h-full", live ? "bg-graphite-950" : tone === "err" ? "bg-state-err" : "bg-state-ok")} style={{ width: `${share * 100}%` }} />
        </div>
      )}
    </div>
  )
}

function Th({ children, left }: { children?: React.ReactNode; left?: boolean }) {
  return <th className={cn("label whitespace-nowrap px-3 py-2 text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400", left ? "text-left" : "text-right")}>{children}</th>
}

function PctlRow({ label, p }: { label: string; p: Pctl }) {
  return (
    <tr className="border-t border-graphite-850">
      <td className="whitespace-nowrap px-3 py-2 font-medium">{label}</td>
      {[p.mean, p.p50, p.p90, p.p99, p.min, p.max].map((v, i) => <td key={i} className="num px-3 py-2 text-right">{fixed(v)}</td>)}
    </tr>
  )
}

function Lightbox({ rows, index, setIndex, imageUrl }: { rows: InfRow[]; index: number | null; setIndex: (i: number | null) => void; imageUrl: string }) {
  const r = index === null ? null : rows[index]
  useEffect(() => {
    if (index === null) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowLeft" && index > 0) setIndex(index - 1)
      else if (e.key === "ArrowRight" && index < rows.length - 1) setIndex(index + 1)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [index, rows.length, setIndex])
  const full = r ? `${imageUrl}?result=${r.pk}&boxes=1` : ""
  return (
    <Dialog open={r !== null} onOpenChange={(o) => !o && setIndex(null)}>
      <DialogContent className="max-w-[min(1400px,95vw)] sm:max-w-[min(1400px,95vw)]">
        {r && (
          <>
            <DialogHeader>
              <DialogTitle className="num break-all text-[14px]">#{r.seq} · {r.image}</DialogTitle>
              <DialogDescription>
                {r.detections} detection(s) · model {fixed(r.model_ms)} ms · round trip {fixed(r.request_ms)} ms
                {r.error && <span className="block text-state-err">{r.error}</span>}
              </DialogDescription>
            </DialogHeader>
            <img src={full} alt={r.image} className="mx-auto block max-h-[72vh] max-w-full rounded-[3px] bg-graphite-900" />
            <DialogFooter className="items-center sm:justify-between">
              <a href={full} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-[12.5px] text-muted-foreground hover:text-foreground">
                Open full size <ArrowUpRight className="size-3.5" />
              </a>
              <div className="flex items-center gap-1.5">
                <Button variant="outline" size="icon-sm" aria-label="Previous image" disabled={index === 0} onClick={() => setIndex(index! - 1)}><ChevronLeft /></Button>
                <span className="num px-1 text-[12.5px] text-muted-foreground">{index! + 1} / {rows.length}</span>
                <Button variant="outline" size="icon-sm" aria-label="Next image" disabled={index === rows.length - 1} onClick={() => setIndex(index! + 1)}><ChevronRight /></Button>
              </div>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}
