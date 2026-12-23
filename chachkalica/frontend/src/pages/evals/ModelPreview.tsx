import { useCallback, useMemo, useState } from "react"
import { Link, useSearchParams } from "react-router"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { ArrowUpRight } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { GT_COLOR, PRED_COLOR, type PreviewContext, type PreviewFrame } from "./evApi"
import { BoxStage, ConfidenceSlider, ConfidenceTicks, JumpBox, Legend, SideHeading, Toggle, useStepKeys, type DrawnBox } from "./Stage"

const SETTING_LABELS: Record<string, string> = {
  pipeline: "pipeline", detector_checkpoint: "detector", detector_expand_ratio: "expand ratio",
  detector_min_box_size: "min box", tile_size_px: "tile px", tile_width_pct: "tile width %",
  tile_height_pct: "tile height %", overlap: "overlap", merge_nms_iou: "merge NMS IoU", chain: "chain",
  score: "score floor", label_source: "labels", annotator: "annotator", explicit_labels_path: "labels path",
}

/**
 * "Preview model on selected dataset": one image at a time, the model run on
 * it live (classic ``preview/data/``), its boxes over the image, ground truth
 * beside them when a label source was picked. Nothing is saved.
 */
export function ModelPreview() {
  const [params] = useSearchParams()
  const shellQuery = useMemo(() => { const q = new URLSearchParams(params); q.delete("start"); return q.toString() }, [params])
  const ctxQ = useQuery({
    queryKey: ["model-preview", shellQuery],
    queryFn: () => api.get<PreviewContext>(`/api/models/preview?${shellQuery}`),
    staleTime: 60_000,
  })
  if (ctxQ.error) return <ErrorPanel message={(ctxQ.error as Error).message} />
  if (!ctxQ.data) return <TableSkeleton />
  return <Viewer ctx={ctxQ.data} />
}

function Viewer({ ctx }: { ctx: PreviewContext }) {
  const [params, setParams] = useSearchParams()
  const n = ctx.images.length
  const start = Number.parseInt(params.get("start") ?? "0", 10)
  const index = Number.isFinite(start) ? Math.min(Math.max(start, 0), Math.max(n - 1, 0)) : 0
  const [cut, setCut] = useState(0.25)
  const [showGt, setShowGt] = useState(false)
  const [showBoxes, setShowBoxes] = useState(true)
  const [names, setNames] = useState(true)

  const go = useCallback((i: number) => {
    if (i < 0 || i >= n) return
    setParams((p) => { const q = new URLSearchParams(p); q.set("start", String(i)); return q }, { replace: true })
  }, [n, setParams])
  const step = useCallback((d: number) => go(Math.min(Math.max(index + d, 0), n - 1)), [go, index, n])
  const jump = useCallback((w: "first" | "last") => go(w === "first" ? 0 : n - 1), [go, n])
  const extra = useMemo(() => ({
    g: () => { if (ctx.has_labels) setShowGt((v) => !v) },
    l: () => setShowBoxes((v) => !v),
    n: () => setNames((v) => !v),
  }), [ctx.has_labels])
  useStepKeys(step, jump, extra)

  // Each image is a live inference on the trainer: fetch only the one on screen, keep what was seen.
  const frameQ = useQuery({
    queryKey: ["model-preview-frame", ctx.query, index],
    queryFn: () => api.get<PreviewFrame>(`${ctx.urls.data}?${ctx.query}&index=${index}`),
    enabled: n > 0,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    retry: false,
  })
  const frame = frameQ.data && frameQ.data.index === index ? frameQ.data : null
  const imageSrc = n ? `${ctx.urls.image}?${ctx.query}&index=${index}` : null
  const thumb = (i: number) => `${ctx.urls.thumb}?${new URLSearchParams({ dataset: String(ctx.dataset.pk), name: ctx.images[i], w: "200" })}`

  const preds = frame?.predictions ?? []
  const shown = preds.filter((b) => (b.confidence ?? 0) >= cut)
  const gt = frame?.ground_truth ?? []
  const boxes: DrawnBox[] = !frame || !showBoxes ? [] : [
    ...(showGt ? gt.map((b) => ({ box: b, color: GT_COLOR, label: b.class_name, dashed: true })) : []),
    ...shown.map((b) => ({ box: b, color: PRED_COLOR, label: `${b.class_name ?? ""} ${Math.round((b.confidence ?? 0) * 100)}%` })),
  ]
  const perClass = new Map<string, { shown: number; all: number; gt: number }>()
  for (const b of preds) {
    const e = perClass.get(b.class_name ?? "?") ?? { shown: 0, all: 0, gt: 0 }
    e.all++; if ((b.confidence ?? 0) >= cut) e.shown++
    perClass.set(b.class_name ?? "?", e)
  }
  for (const b of gt) {
    const e = perClass.get(b.class_name ?? "?") ?? { shown: 0, all: 0, gt: 0 }
    e.gt++
    perClass.set(b.class_name ?? "?", e)
  }

  return (
    <>
      <PageHeader
        title={<>Preview <span className="text-graphite-400">·</span> {ctx.model.name} <span className="text-graphite-400">on</span> {ctx.dataset.name}</>}
        meta={
          <>
            <span>pipeline <span className="num text-graphite-200">{ctx.pipeline_label}</span></span>
            <span><span className="num text-graphite-200">{n.toLocaleString()}</span> images</span>
            <span>{ctx.has_labels ? <>ground truth from <span className="text-graphite-200">{ctx.annotator || ctx.label_source}</span></> : "no ground truth picked"}</span>
            <span>nothing is saved</span>
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={ctx.urls.classic}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button size="sm" variant="outline" asChild><Link to={`/datasets/labels/${ctx.dataset.pk}`}>Dataset labels</Link></Button>
          </>
        }
      />

      {ctx.settings.length > 0 && (
        <dl className="mb-3 flex flex-wrap gap-1.5 text-[12px]">
          {ctx.settings.map((s) => (
            <div key={s.key} className="flex gap-1.5 rounded-[3px] bg-graphite-900 px-2 py-1">
              <dt className="text-muted-foreground">{SETTING_LABELS[s.key] ?? s.key}</dt>
              <dd className="num max-w-80 truncate text-graphite-200" title={s.value}>{s.key === "annotator" ? ctx.annotator || s.value : s.value}</dd>
            </div>
          ))}
        </dl>
      )}

      {n === 0 ? <ErrorPanel message="This dataset has no images." /> : (
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
          <section aria-label="Image" className="min-w-0">
            <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-2">
              <ConfidenceSlider value={cut} onChange={setCut} />
              <div className="ml-auto flex items-center gap-1 text-[12.5px]">
                <Toggle on={showGt} onClick={() => setShowGt((v) => !v)} k="G" disabled={!ctx.has_labels}
                  title={ctx.has_labels ? "Ground truth (G)" : "No label source was picked for this preview"}>Ground truth</Toggle>
                <Toggle on={showBoxes} onClick={() => setShowBoxes((v) => !v)} k="L">Boxes</Toggle>
                <Toggle on={names} onClick={() => setNames((v) => !v)} k="N" disabled={!showBoxes}>Names</Toggle>
              </div>
            </div>
            <BoxStage src={imageSrc} alt={ctx.images[index]} boxes={boxes} names={names}
              loading={!frame && frameQ.isFetching}
              note={!frame && frameQ.isFetching ? `Running the model on image ${index + 1}…` : undefined}
              onPrev={() => step(-1)} onNext={() => step(1)} canPrev={index > 0} canNext={index < n - 1} />
            <Filmstrip n={n} index={index} go={go} thumb={thumb} names={ctx.images} />
          </section>

          <aside className="flex min-w-0 flex-col gap-4 lg:sticky lg:top-[120px] lg:max-h-[calc(100vh-140px)] lg:self-start lg:overflow-y-auto">
            <div className="rounded-md border border-graphite-800 bg-graphite-900 p-3">
              <JumpBox index={index} count={n} go={go} />
              <p className="num mt-2 break-all text-[12px] text-graphite-200">{ctx.images[index]}</p>
              {frameQ.error && !frame ? (
                <p className="mt-2 text-[12px] text-state-err">{(frameQ.error as Error).message}</p>
              ) : frame ? (
                <p className="mt-1 text-[12px] text-muted-foreground">
                  <span className="num text-graphite-200">{shown.length}</span> of <span className="num">{preds.length}</span> predictions at ≥ {cut.toFixed(2)}
                  {ctx.has_labels && <> · <span className="num text-graphite-200">{gt.length}</span> ground-truth boxes</>}
                </p>
              ) : (
                <p className="mt-1 text-[12px] text-muted-foreground">The first image may take a moment while the model loads.</p>
              )}
            </div>

            {frame && preds.length > 0 && (
              <section aria-label="Predictions by confidence" className="pb-4">
                <SideHeading>Predictions by confidence</SideHeading>
                <ConfidenceTicks scores={preds.map((b) => b.confidence ?? 0)} cut={cut} />
              </section>
            )}

            {frame && perClass.size > 0 && (
              <section aria-label="By class">
                <SideHeading>By class</SideHeading>
                <table className="w-full text-[12.5px]">
                  <thead>
                    <tr className="text-left text-[11.5px] text-muted-foreground">
                      <th className="font-normal">class</th><th className="text-right font-normal">shown</th><th className="text-right font-normal">all</th>
                      {ctx.has_labels && <th className="text-right font-normal">truth</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {[...perClass.entries()].sort((a, b) => b[1].all - a[1].all).map(([name, e]) => (
                      <tr key={name} className="border-t border-graphite-850">
                        <td className="py-1">{name}</td>
                        <td className="num py-1 text-right">{e.shown}</td>
                        <td className="num py-1 text-right text-muted-foreground">{e.all}</td>
                        {ctx.has_labels && <td className="num py-1 text-right">{e.gt}</td>}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            )}

            {frame && shown.length > 0 && (
              <section aria-label="Predictions">
                <SideHeading>Predictions <span className="num normal-case tracking-normal">{shown.length}</span></SideHeading>
                <ol className="flex flex-col text-[12.5px]">
                  {[...shown].sort((a, b) => (b.confidence ?? 0) - (a.confidence ?? 0)).map((b, i) => (
                    <li key={i} className="flex items-center gap-2 border-t border-graphite-850 py-1">
                      <span className="size-2.5 shrink-0 rounded-[2px]" style={{ background: PRED_COLOR }} />
                      <span className="truncate">{b.class_name}</span>
                      <span className="num ml-auto">{(b.confidence ?? 0).toFixed(3)}</span>
                    </li>
                  ))}
                </ol>
              </section>
            )}
            {!frame && frameQ.isFetching && <Skeleton className="h-40" />}

            <Legend items={[[PRED_COLOR, "prediction"], [GT_COLOR, "ground truth", true]]} />
            <p className="text-[11.5px] leading-relaxed text-muted-foreground">
              <kbd className="num">←</kbd> <kbd className="num">→</kbd> step (<kbd className="num">⇧</kbd> by 10), <kbd className="num">Home</kbd>/<kbd className="num">End</kbd>.
              The slider only hides boxes; the model ran at the score floor.
            </p>
          </aside>
        </div>
      )}
    </>
  )
}

function Filmstrip({ n, index, go, thumb, names }: { n: number; index: number; go: (i: number) => void; thumb: (i: number) => string; names: string[] }) {
  const lo = Math.max(0, Math.min(index - 4, n - 9))
  const items = Array.from({ length: Math.min(9, n) }, (_, k) => lo + k)
  return (
    <div className="mt-2 grid grid-cols-9 gap-1.5" aria-label="Neighbouring images">
      {items.map((i) => (
        <button key={i} onClick={() => go(i)} aria-current={i === index ? "true" : undefined} title={names[i]}
          className={cn("relative overflow-hidden rounded-[3px] bg-graphite-900", i === index ? "band" : "opacity-75 hover:opacity-100")}>
          <img src={thumb(i)} alt="" loading="lazy" className="aspect-[4/3] w-full object-cover" />
          <span className="num absolute bottom-0 right-0 rounded-tl-[2px] bg-black/70 px-1 text-[10px] text-graphite-200">{i + 1}</span>
        </button>
      ))}
    </div>
  )
}
