import { useCallback, useEffect, useState } from "react"
import { useInfiniteQuery } from "@tanstack/react-query"
import { ChevronLeft, ChevronRight, X } from "lucide-react"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Skeleton } from "@/components/ui/skeleton"
import { api } from "@/lib/api"
import { memberImage, taData, type MemberItem, type Members } from "./taApi"

/**
 * What to show: ``params`` for the classic members endpoint (tag value, curve
 * point, rule…), or ``drivers`` for a measure-range slice of What drives
 * errors (console endpoint, same design rows the charts counted).
 */
export type Selector = {
  title: string
  params?: Record<string, string>
  drivers?: { population: string; cls: string; where: Record<string, unknown>[] }
}

/**
 * The frames (or boxes, people, predictions) behind any number on the page,
 * worst first. A tile opens the lightbox: one frame owns the screen, with
 * every box drawn, and the next one is a keypress away.
 */
export function Gallery({ query, selector, threshold, onClose }: { query: string; selector: Selector; threshold?: number; onClose: () => void }) {
  const [errorsOnly, setErrorsOnly] = useState(false)
  const [open, setOpen] = useState<number | null>(null)
  const q = useInfiniteQuery({
    queryKey: ["ta-members", query, selector.params, selector.drivers, threshold, errorsOnly],
    queryFn: ({ pageParam }) => selector.drivers
      ? api.get<Members>(`/api/drivers/members?${query}&${new URLSearchParams({
          population: selector.drivers.population, class: selector.drivers.cls,
          where: JSON.stringify(selector.drivers.where), offset: String(pageParam), ...(errorsOnly ? { errors: "1" } : {}),
        }).toString()}`)
      : taData<Members>(query, { mode: "members", ...selector.params, offset: pageParam, threshold, errors: errorsOnly ? 1 : undefined }),
    initialPageParam: 0,
    getNextPageParam: (last) => (last.offset + last.items.length < last.matching ? last.offset + last.items.length : undefined),
  })
  const first = q.data?.pages[0]
  const items = q.data?.pages.flatMap((p) => p.items) ?? []
  const kind = first?.kind ?? "frame"
  const noun = { frame: "frames", box: "boxes", person: "people", prediction: "predictions" }[kind]

  return (
    <section aria-label={selector.title} className="rounded-md border border-fluoro/40 bg-graphite-900">
      <header className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-graphite-800 px-4 py-3">
        <h3 className="label text-[14px] font-bold uppercase tracking-[0.05em]">{selector.title}</h3>
        {first && (
          <span className="num text-[12px] text-muted-foreground">
            {first.total.toLocaleString()} {noun} · <span className="text-state-err">{first.errors.toLocaleString()} with errors</span>
          </span>
        )}
        <label className="ml-auto flex items-center gap-2 text-[12.5px] text-graphite-200">
          <Checkbox checked={errorsOnly} onCheckedChange={(v) => setErrorsOnly(!!v)} /> errors only
        </label>
        <Button variant="ghost" size="icon" className="size-8" onClick={onClose} aria-label="Close the images"><X className="size-4" /></Button>
      </header>
      <div className="p-3">
        {q.isLoading ? (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-2">
            {Array.from({ length: 12 }).map((_, i) => <Skeleton key={i} className="aspect-[4/3]" />)}
          </div>
        ) : items.length === 0 ? (
          <p className="px-1 py-4 text-[13px] text-muted-foreground">Nothing in this slice{errorsOnly ? " has errors" : ""}.</p>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-2">
            {items.map((it, i) => (
              <button key={`${it.image}-${it.ref}-${i}`} onClick={() => setOpen(i)}
                className="group relative overflow-hidden rounded-[4px] bg-graphite-950 text-left focus-visible:outline-2 focus-visible:outline-fluoro">
                <img src={memberImage(query, kind, it)} alt={it.image} loading="lazy" className="aspect-[4/3] w-full object-cover transition-transform group-hover:scale-[1.03]" />
                <span className="absolute inset-x-0 bottom-0 flex items-center gap-1.5 bg-gradient-to-t from-black/85 to-transparent px-2 pb-1.5 pt-5 text-[11px]">
                  <Outcome kind={kind} it={it} />
                </span>
              </button>
            ))}
          </div>
        )}
        {q.hasNextPage && (
          <Button variant="outline" size="sm" className="mt-3" disabled={q.isFetchingNextPage} onClick={() => q.fetchNextPage()}>
            {q.isFetchingNextPage ? "Loading…" : `Load more (${((first?.matching ?? 0) - items.length).toLocaleString()} left)`}
          </Button>
        )}
      </div>
      {open !== null && items[open] && (
        <Lightbox query={query} kind={kind} items={items} index={open} setIndex={setOpen}
          more={q.hasNextPage ? () => q.fetchNextPage() : undefined} />
      )}
    </section>
  )
}

function Outcome({ kind, it }: { kind: Members["kind"]; it: MemberItem }) {
  if (kind === "frame") {
    return (
      <>
        {!!it.missed && <span className="rounded-[2px] bg-state-err px-1 font-medium text-black">{it.missed} missed</span>}
        {!!it.false_positives && <span className="rounded-[2px] bg-chart-3 px-1 font-medium text-white">{it.false_positives} false</span>}
        {!it.errors && <span className="rounded-[2px] bg-state-ok px-1 font-medium text-black">clean</span>}
        <span className="num ml-auto truncate text-white/70">{it.gt ?? 0} gt</span>
      </>
    )
  }
  const ok = kind === "box" ? it.found : !it.errors
  return (
    <>
      <span className={cn("rounded-[2px] px-1 font-medium text-black", ok ? "bg-state-ok" : "bg-state-err")}>
        {kind === "box" ? (it.found ? "found" : "missed") : kind === "prediction" ? (it.found ? "matched" : "false alarm") : ok ? "right" : "wrong"}
      </span>
      {it.class && <span className="truncate text-white/80">{it.class}</span>}
      {typeof it.score === "number" && <span className="num ml-auto text-white/70">{it.score.toFixed(2)}</span>}
    </>
  )
}

function Lightbox({ query, kind, items, index, setIndex, more }: {
  query: string; kind: Members["kind"]; items: MemberItem[]; index: number; setIndex: (i: number | null) => void; more?: () => void
}) {
  const it = items[index]
  const go = useCallback((d: number) => {
    const n = index + d
    if (n >= items.length - 3 && more) more()
    if (n >= 0 && n < items.length) setIndex(n)
  }, [index, items.length, more, setIndex])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") go(1)
      else if (e.key === "ArrowLeft") go(-1)
      else if (e.key === "Escape") setIndex(null)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [go, setIndex])
  // Preload the neighbours so the next frame is already there.
  useEffect(() => {
    for (const j of [index + 1, index + 2]) if (items[j]) { const im = new Image(); im.src = memberImage(query, kind, items[j], true) }
  }, [index, items, kind, query])

  return (
    <div role="dialog" aria-modal="true" aria-label={it.image} className="fixed inset-0 z-50 flex bg-black/92">
      <div className="relative flex min-w-0 flex-1 items-center justify-center p-6">
        <img key={it.image + it.ref} src={memberImage(query, kind, it, true)} alt={it.image} className="max-h-full max-w-full object-contain animate-in fade-in duration-150" />
        <button onClick={() => go(-1)} disabled={index === 0} aria-label="Previous"
          className="absolute left-3 top-1/2 grid size-11 -translate-y-1/2 place-items-center rounded-full bg-graphite-850/80 text-foreground hover:bg-graphite-800 disabled:opacity-20">
          <ChevronLeft className="size-5" />
        </button>
        <button onClick={() => go(1)} disabled={index === items.length - 1 && !more} aria-label="Next"
          className="absolute right-3 top-1/2 grid size-11 -translate-y-1/2 place-items-center rounded-full bg-graphite-850/80 text-foreground hover:bg-graphite-800 disabled:opacity-20">
          <ChevronRight className="size-5" />
        </button>
      </div>
      <aside className="flex w-72 shrink-0 flex-col gap-4 border-l border-graphite-800 bg-graphite-900 p-4">
        <div className="flex items-center justify-between">
          <span className="num text-[12px] text-muted-foreground">{index + 1} of {items.length}{more ? "+" : ""}</span>
          <Button variant="ghost" size="icon" className="size-8" onClick={() => setIndex(null)} aria-label="Close"><X className="size-4" /></Button>
        </div>
        <p className="num break-all text-[12px] text-graphite-200">{it.image}</p>
        <div className="flex flex-wrap gap-1.5 text-[11.5px]"><Outcome kind={kind} it={it} /></div>
        <ul className="flex flex-col gap-1.5 text-[12px] text-graphite-200">
          {/* The colours training/services/tag_images.py draws with (BGR there). */}
          {[["#3caf50", "labelled box, found"], ["#e63232", "labelled box, missed"], ["#288cd7", "prediction, matched"], ["#ff9600", "prediction, unmatched"], ["#c83ce6", "VLM label"]].map(([c, l]) => (
            <li key={l} className="flex items-center gap-2"><span className="size-3 rounded-[2px] border-2" style={{ borderColor: c }} />{l}</li>
          ))}
        </ul>
        <p className="mt-auto text-[11.5px] text-muted-foreground">← → to step through, Esc to close.</p>
      </aside>
    </div>
  )
}
