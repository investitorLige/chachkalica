import { memo, useCallback, useEffect, useMemo, useState } from "react"
import { Link, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowLeft, ArrowUpRight, ChevronLeft, ChevronRight, Eye, Lock, Scissors, X } from "lucide-react"
import { api, classicUrl, submitClassicAction } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { anyOk, datasetImage, invalidateAfterPrune, type Msg, type OverlapGroup, type OverlapReview, parseIds, plural, showMessages, type ViewerDataset } from "./dsxApi"
import { Banner, Disclosure, Lightbox, Note, SectionTitle } from "./ViewerBits"

/** Per card, per copy: true = delete. The classic default keeps the first copy. */
type Decisions = boolean[][]
const initial = (groups: OverlapGroup[]): Decisions => groups.map((g) => g.items.map((_, i) => i > 0))

/**
 * "Check for overlapping images" drawn natively: the pairwise match report,
 * then one card per picture listing every copy of it across the selected
 * datasets, with a keep/delete choice per copy, bulk answers, a full-size
 * pager over the cards, and the prune. The prune posts the same one-field
 * selection the classic form does to the classic handler, which validates it
 * (every group keeps a survivor, kept-as-is datasets are skipped).
 *
 * Route: /datasets/overlaps?ids=1,2[&origin=1]
 */
export function OverlapsReview() {
  const [params] = useSearchParams()
  const ids = parseIds(params.get("ids"))
  const origin = parseIds(params.get("origin"))[0] ?? ""
  const idKey = ids.join(",")
  const q = useQuery({
    queryKey: ["dataset-overlap-review", idKey, origin],
    queryFn: () => api.get<OverlapReview>(`/api/datasets/overlaps-review?ids=${idKey}${origin ? `&origin=${origin}` : ""}`),
    enabled: ids.length > 0,
    // Fingerprinting every image is the expensive part; never redo it behind the operator's back.
    staleTime: Infinity, refetchOnWindowFocus: false, retry: false,
  })
  const back = origin ? `/datasets/duplicates/${origin}` : "/datasets/fleet.dataset"

  if (!ids.length) return <ErrorPanel message="Pick two or more datasets on the Datasets list and run “Check for overlapping images”." />
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) {
    return (
      <>
        <PageHeader title="Overlapping images" meta={<span>Matching every image across {ids.length} datasets… this can take a minute or two.</span>} />
        <TableSkeleton />
      </>
    )
  }
  return <Report d={q.data} ids={ids} origin={origin} back={back} />
}

function Report({ d, ids, origin, back }: { d: OverlapReview; ids: string[]; origin: string; back: string }) {
  const qc = useQueryClient()
  const byPk = useMemo(() => new Map<number, ViewerDataset>((d.datasets ?? []).map((x) => [x.pk, x])), [d.datasets])
  const groups = useMemo(() => d.groups ?? [], [d.groups])
  const [dec, setDec] = useState<Decisions>(() => initial(groups))
  const [img, setImg] = useState<{ src: string; name: string } | null>(null)
  const [viewer, setViewer] = useState<number | null>(null)
  const [confirm, setConfirm] = useState(false)
  const [queued, setQueued] = useState<Msg[] | null>(null)
  const backLabel = origin ? "Back to duplicates" : "Back to datasets"
  const name = useCallback((pk: number) => byPk.get(pk)?.name ?? `#${pk}`, [byPk])

  const setCopy = useCallback((g: number, i: number, drop: boolean) => {
    setDec((prev) => prev.map((row, gi) => (gi === g ? row.map((v, ii) => (ii === i ? drop : v)) : row)))
  }, [])

  // Exactly one survivor per card: the first copy from the wanted dataset; a
  // card with nothing from it is left as it was.
  const keepAllFrom = (pk: number) => setDec((prev) => groups.map((g, gi) => {
    const keeper = g.items.findIndex((it) => it.dataset === pk)
    return keeper < 0 ? prev[gi] : g.items.map((_, i) => i !== keeper)
  }))
  // Delete every copy in the wanted dataset and keep every copy elsewhere; a
  // card holding only that dataset's copies still keeps its first one.
  const pruneOnlyFrom = (pk: number) => setDec(groups.map((g) => {
    const hasOther = g.items.some((it) => it.dataset !== pk)
    return g.items.map((it, i) => it.dataset === pk && (hasOther || i > 0))
  }))
  const keepEverything = () => setDec(groups.map((g) => g.items.map(() => false)))

  const { deleting, unresolved } = useMemo(() => {
    let deleting = 0, unresolved = 0
    for (const row of dec) {
      const n = row.filter(Boolean).length
      deleting += n
      if (n === row.length) unresolved++
    }
    return { deleting, unresolved }
  }, [dec])
  const spared = useMemo(() => groups.reduce((n, g, gi) =>
    n + g.items.filter((it, i) => dec[gi]?.[i] && byPk.get(it.dataset)?.keep).length, 0), [groups, dec, byPk])

  const run = useMutation({
    mutationFn: () => api.post<{ ok: boolean; messages: Msg[] }>("/api/datasets/overlaps-review", {
      ids, origin,
      selection: { groups: groups.map((g, gi) => ({
        kind: g.kind, tokens: g.items.map((it) => it.token), delete: g.items.filter((_, i) => dec[gi][i]).map((it) => it.token),
      })) },
    }),
    onSuccess: (res) => {
      showMessages(res.messages)
      if (anyOk(res.messages)) {
        setQueued(res.messages)
        invalidateAfterPrune(qc, [...new Set([origin, ...ids].filter(Boolean))])
      }
    },
    onError: (e: Error) => toast.error(e.message),
  })

  const classic = () => {
    toast.message("Matching images on the classic page…")
    submitClassicAction(classicUrl(d.urls.changelist), "check_overlapping_images", ids)
  }
  const originPk = Number(origin) || null
  const ordered = [...(d.per_dataset ?? [])].sort((a, b) => Number(b.pk === originPk) - Number(a.pk === originPk))

  return (
    <>
      <PageHeader
        title="Overlapping images"
        crumbs={[
          { label: "Datasets", to: "/datasets/fleet.dataset" },
          ...(origin ? [{ label: name(Number(origin)), to: `/datasets/fleet.dataset/${origin}` }, { label: "Duplicates", to: back }] : []),
          { label: "Resolve overlaps" },
        ]}
        meta={(d.datasets ?? []).length > 0 && <span>{(d.datasets ?? []).map((x) => x.name).join(" · ")}</span>}
        actions={
          <>
            <Button variant="ghost" size="sm" onClick={classic}>Classic page <ArrowUpRight className="size-3.5" /></Button>
            <Button variant="outline" size="sm" asChild><Link to={back}><ArrowLeft className="size-3.5" /> {backLabel}</Link></Button>
          </>
        }
      />

      {d.messages?.length > 0 && (
        <Banner tone={d.messages.some((m) => m.level === "error") ? "err" : "warn"}>
          {d.messages.map((m) => <p key={m.text}>{m.text}</p>)}
        </Banner>
      )}
      {queued && (
        <Banner>
          {queued.map((m) => <p key={m.text}>{m.text}</p>)}
          <p className="mt-1 text-muted-foreground">The cards below are from before the prune. <Link to={back} className="underline underline-offset-4 hover:text-foreground">{backLabel}</Link> when it has run.</p>
        </Banner>
      )}

      {(d.pairs ?? []).length > 0 && (
        <section aria-label="Matches by pair" className="mb-10">
          <SectionTitle sub="every match, pair of datasets by pair">Matches</SectionTitle>
          <div className="overflow-x-auto rounded-md border border-graphite-800">
            <table className="w-full min-w-[640px] border-collapse text-[13px]">
              <thead className="bg-graphite-900">
                <tr className="label text-left text-[12px] uppercase tracking-[0.04em] text-muted-foreground">
                  <th className="px-3 py-2 font-semibold">Pair</th>
                  <th className="px-3 py-2 text-right font-semibold">Images</th>
                  <th className="px-3 py-2 text-right font-semibold">Exact</th>
                  <th className="px-3 py-2 text-right font-semibold">Near (re-encoded / resized)</th>
                </tr>
              </thead>
              <tbody>
                {d.pairs.map((p) => (
                  <tr key={`${p.left}-${p.right}`} className="border-t border-graphite-850">
                    <td className="px-3 py-2">{name(p.left)} <span className="text-graphite-400">↔</span> {name(p.right)}</td>
                    <td className="num px-3 py-2 text-right text-graphite-200">{p.left_count.toLocaleString()} / {p.right_count.toLocaleString()}</td>
                    <td className={cn("num px-3 py-2 text-right", p.exact_count ? "text-state-ok" : "text-graphite-400")}>{p.exact_count.toLocaleString()}</td>
                    <td className={cn("num px-3 py-2 text-right", p.near_count ? "text-state-warn" : "text-graphite-400")}>{p.near_count.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-3">
            {d.pairs.map((p) => (
              <Disclosure key={`${p.left}-${p.right}`} title={`${name(p.left)} ↔ ${name(p.right)}`} count={`${p.match_count.toLocaleString()} match${plural(p.match_count, "", "es")}`}>
                {p.matches.length ? (
                  <>
                    <table className="w-full border-collapse text-[12.5px]">
                      <thead>
                        <tr className="label text-left text-[12px] uppercase tracking-[0.04em] text-muted-foreground">
                          <th className="py-1.5 pr-3 font-semibold">{name(p.left)}</th>
                          <th className="py-1.5 pr-3 font-semibold">{name(p.right)}</th>
                          <th className="py-1.5 font-semibold">Match</th>
                        </tr>
                      </thead>
                      <tbody>
                        {p.matches.map(([l, r, kind], i) => (
                          <tr key={i} className="border-t border-graphite-850">
                            <td className="num break-all py-1.5 pr-3">{l}</td>
                            <td className="num break-all py-1.5 pr-3">{r}</td>
                            <td className={cn("label py-1.5 uppercase", kind === "exact" ? "text-state-ok" : "text-state-warn")}>{kind}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {p.match_count > p.matches.length && <Note>Showing the first <span className="num">{p.matches.length}</span> of <span className="num">{p.match_count.toLocaleString()}</span> matches.</Note>}
                  </>
                ) : <Note className="mt-0">No overlapping images between these two.</Note>}
              </Disclosure>
            ))}
          </div>
        </section>
      )}

      {(d.datasets ?? []).length > 0 && (
        <section aria-label="Resolve duplicates">
          <SectionTitle>Resolve duplicates</SectionTitle>
          <Note className="mb-4 mt-0">
            The matches above, regrouped into one card per picture listing every copy of it: a near-duplicate matching
            several images on the other side is one card, not several rows. Exactly one copy per card survives; every copy
            marked delete is copied into <span className="num">.overlap_prune_backups/</span> under the source root before
            removal, so a wrong call can be undone by hand.
          </Note>

          {groups.length > 0 ? (
            <>
              <div className="mb-4 grid gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-4">
                <Stat v={d.group_count.toLocaleString()} l={`group${plural(d.group_count)} · ${d.exact_group_count} exact, ${d.near_group_count} near`} />
                <Stat v={d.copy_count.toLocaleString()} l="copies" />
                <Stat v={d.extra_count.toLocaleString()} l="one kept per group deletes" tone="warn" />
                <div className="bg-graphite-900 px-4 py-3 text-[12.5px]">
                  {(d.per_dataset ?? []).map((row) => (
                    <div key={row.pk} className="flex justify-between gap-2">
                      <span className="truncate text-graphite-200">{name(row.pk)}</span>
                      <span className="num whitespace-nowrap"><span className="text-state-warn">{row.overlapping.toLocaleString()}</span><span className="text-muted-foreground">/{row.image_count.toLocaleString()}</span></span>
                    </div>
                  ))}
                  <div className="label mt-1 text-[12px] text-muted-foreground">overlapping per dataset</div>
                </div>
              </div>

              {d.hidden_group_count > 0 && (
                <Banner tone="warn">
                  Showing the first <span className="num">{d.max_cards.toLocaleString()}</span> groups. Prune these, then run the check again
                  for the remaining <span className="num">{d.hidden_group_count.toLocaleString()}</span>.
                </Banner>
              )}

              {/* The bulk answers and the running count stay pinned under the header. */}
              <div className="sticky top-[88px] z-10 mb-4 flex flex-col gap-2 rounded-md border border-graphite-800 bg-graphite-900/95 px-3 py-2.5 backdrop-blur-sm">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="label mr-1 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Prune only from</span>
                  {ordered.map((row) => (
                    <Button key={row.pk} size="sm" variant={row.pk === originPk ? "default" : "outline"} className="h-7" onClick={() => pruneOnlyFrom(row.pk)}>
                      {name(row.pk)}{row.pk === originPk && " (this dataset)"}
                    </Button>
                  ))}
                  <span className="label ml-3 mr-1 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Keep all from</span>
                  {(d.per_dataset ?? []).map((row) => (
                    <Button key={row.pk} size="sm" variant="outline" className="h-7" onClick={() => keepAllFrom(row.pk)}>{name(row.pk)}</Button>
                  ))}
                  <Button size="sm" variant="ghost" className="h-7" onClick={keepEverything}>Keep everything</Button>
                </div>
                <div className="flex flex-wrap items-center gap-3">
                  <span className="text-[13px]">
                    <span className="num text-[15px] text-state-err">{deleting.toLocaleString()}</span> to delete
                    {unresolved > 0 && <> · <span className="num text-state-warn">{unresolved}</span> <span className="text-state-warn">group{plural(unresolved)} with no copy kept</span></>}
                    {spared > 0 && <span className="text-muted-foreground"> · <span className="num">{spared}</span> in datasets kept as is (skipped)</span>}
                  </span>
                  <div className="ml-auto flex gap-2">
                    <Button size="sm" variant="outline" className="h-7" onClick={() => setViewer(0)}><Eye className="size-3.5" /> Step through full size</Button>
                    <Button size="sm" className="h-7 bg-state-err text-white hover:bg-state-err/90" disabled={unresolved > 0 || deleting === 0 || run.isPending} onClick={() => setConfirm(true)}>
                      <Scissors className="size-3.5" /> Prune the marked copies
                    </Button>
                  </div>
                </div>
              </div>

              <div className="flex flex-col gap-3">
                {groups.map((g, gi) => (
                  <Card key={g.number} gi={gi} g={g} row={dec[gi]} d={d} name={name} byPk={byPk}
                    onSet={setCopy} onOpen={setImg} />
                ))}
              </div>
              <div className="mt-6 flex gap-2">
                <Button size="sm" className="bg-state-err text-white hover:bg-state-err/90" disabled={unresolved > 0 || deleting === 0 || run.isPending} onClick={() => setConfirm(true)}>
                  <Scissors className="size-3.5" /> Prune the marked copies
                </Button>
                <Button variant="ghost" size="sm" asChild><Link to={back}>Cancel</Link></Button>
              </div>
            </>
          ) : <Note className="mt-0">No images overlap between the selected datasets. Nothing to resolve.</Note>}
        </section>
      )}

      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Prune {deleting.toLocaleString()} cop{plural(deleting, "y", "ies")}?</DialogTitle>
            <DialogDescription>
              Each marked image and its label file is copied into the backup dir, then deleted, on the worker. Every group keeps
              the copies marked keep.{spared > 0 && ` ${spared} marked cop${plural(spared, "y", "ies")} in datasets kept as is will be skipped.`}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirm(false)}>Cancel</Button>
            <Button className="bg-state-err text-white hover:bg-state-err/90" onClick={() => { setConfirm(false); run.mutate() }}>Queue the prune</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      <Lightbox img={img} onClose={() => setImg(null)} />
      {viewer !== null && groups.length > 0 && (
        <Pager groups={groups} dec={dec} d={d} name={name} index={viewer} setIndex={setViewer}
          onSet={setCopy} onClose={() => setViewer(null)} />
      )}
    </>
  )
}

// Memoised: a click re-renders only the card it changed, not every card on the page.
const Card = memo(function Card({ gi, g, row, d, name, byPk, onSet, onOpen }: {
  gi: number; g: OverlapGroup; row: boolean[]; d: OverlapReview; name: (pk: number) => string; byPk: Map<number, ViewerDataset>
  onSet: (g: number, i: number, drop: boolean) => void; onOpen: (img: { src: string; name: string }) => void
}) {
  const bad = row.every(Boolean)
  const w = d.thumb_width
  return (
    <div className={cn("rounded-md border bg-graphite-900 px-3 py-2.5 [content-visibility:auto] [contain-intrinsic-size:auto_240px]", bad ? "border-state-err/60" : "border-graphite-800")}>
      <h3 className="label mb-2 text-[12px] font-semibold uppercase tracking-[0.05em] text-muted-foreground">
        Group <span className="num">{g.number}</span> · <span className={g.kind === "exact" ? "text-state-ok" : "text-state-warn"}>{g.kind}</span> · <span className="num">{g.items.length}</span> copies
        {bad && <span className="ml-2 normal-case tracking-normal text-state-err">no copy kept</span>}
      </h3>
      <div className="flex flex-wrap gap-3.5">
        {g.items.map((it, i) => {
          const drop = row[i]
          const kept = byPk.get(it.dataset)?.keep
          return (
            <div key={it.token} style={{ width: w }}>
              <button type="button" onClick={() => onOpen({ src: datasetImage(d.urls, it.dataset, it.name), name: `${name(it.dataset)} / ${it.name}` })}
                className={cn("block overflow-hidden rounded-[3px] border bg-black outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  drop ? "border-state-err/60" : "border-state-ok/70")} style={{ width: w, height: Math.round(w * 0.68) }}>
                <img loading="lazy" alt={it.name} src={datasetImage(d.urls, it.dataset, it.name, w)} className={cn("size-full object-contain", drop && "opacity-35")} />
              </button>
              <p className="mt-1 truncate text-[12.5px] font-semibold text-graphite-200" title={name(it.dataset)}>{name(it.dataset)}</p>
              <p className="num break-all text-[11px] leading-snug text-muted-foreground">{it.name}</p>
              <Decision drop={drop} onSet={(v) => onSet(gi, i, v)} />
              {kept && drop && <p className="mt-0.5 flex items-center gap-1 text-[11.5px] text-muted-foreground"><Lock className="size-3" /> kept as is, will be skipped</p>}
            </div>
          )
        })}
      </div>
    </div>
  )
})

function Decision({ drop, onSet }: { drop: boolean; onSet: (drop: boolean) => void }) {
  return (
    <div role="radiogroup" aria-label="Keep or delete" className="mt-1 inline-flex overflow-hidden rounded-[3px] border border-graphite-700 text-[12px]">
      <button type="button" role="radio" aria-checked={!drop} onClick={() => onSet(false)}
        className={cn("label px-2.5 py-0.5 font-semibold uppercase tracking-[0.04em]", !drop ? "bg-state-ok/20 text-state-ok" : "text-graphite-400 hover:text-foreground")}>Keep</button>
      <button type="button" role="radio" aria-checked={drop} onClick={() => onSet(true)}
        className={cn("label border-l border-graphite-700 px-2.5 py-0.5 font-semibold uppercase tracking-[0.04em]", drop ? "bg-state-err/20 text-state-err" : "text-graphite-400 hover:text-foreground")}>Delete</button>
    </div>
  )
}

/** Every copy of one picture side by side at full size, one group per step (← →). */
function Pager({ groups, dec, d, name, index, setIndex, onSet, onClose }: {
  groups: OverlapGroup[]; dec: Decisions; d: OverlapReview; name: (pk: number) => string
  index: number; setIndex: (i: number) => void; onSet: (g: number, i: number, drop: boolean) => void; onClose: () => void
}) {
  const n = groups.length
  const i = Math.min(Math.max(index, 0), n - 1)
  const g = groups[i]
  const [draft, setDraft] = useState(String(i + 1))
  useEffect(() => setDraft(String(i + 1)), [i])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return
      if (e.key === "ArrowLeft") setIndex(Math.max(i - 1, 0))
      else if (e.key === "ArrowRight") setIndex(Math.min(i + 1, n - 1))
      else if (e.key === "Escape") onClose()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [i, n, setIndex, onClose])
  return (
    <div role="dialog" aria-modal="true" aria-label="Duplicate groups at full size" className="fixed inset-0 z-50 flex flex-col bg-graphite-950/98">
      <div className="flex flex-wrap items-center gap-3 border-b border-graphite-800 bg-graphite-900 px-4 py-2">
        <Button size="sm" variant="outline" className="h-7" disabled={i === 0} onClick={() => setIndex(i - 1)}><ChevronLeft className="size-4" /> Prev</Button>
        <label className="flex items-center gap-1.5 text-[13px]">
          <Input className="num h-7 w-20" value={draft} inputMode="numeric" aria-label="Group number"
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") { const v = Number.parseInt(draft, 10); if (!Number.isNaN(v)) setIndex(Math.min(Math.max(v - 1, 0), n - 1)) } }} />
          <span className="num text-muted-foreground">/ {n}</span>
        </label>
        <Button size="sm" variant="outline" className="h-7" disabled={i === n - 1} onClick={() => setIndex(i + 1)}>Next <ChevronRight className="size-4" /></Button>
        <span className={cn("label text-[13px] font-semibold uppercase tracking-[0.04em]", g.kind === "exact" ? "text-state-ok" : "text-state-warn")}>
          {g.kind === "exact" ? "byte-identical" : "near-duplicate"}
        </span>
        <span className="text-[13px] text-muted-foreground">Group <span className="num">{g.number}</span> · <span className="num">{g.items.length}</span> copies · ← → to step</span>
        <Button size="sm" variant="ghost" className="ml-auto h-7" onClick={onClose}><X className="size-4" /> Close</Button>
      </div>
      <div className="flex flex-1 flex-wrap items-start gap-4 overflow-auto p-4">
        {g.items.map((it, k) => {
          const drop = dec[i][k]
          return (
            <figure key={it.token} className="m-0 min-w-[300px] flex-[1_1_340px]">
              <img src={datasetImage(d.urls, it.dataset, it.name)} alt={it.name}
                className={cn("block max-h-[72vh] w-full rounded-[3px] border bg-black object-contain", drop ? "border-state-err/60" : "border-state-ok/70")} />
              <figcaption className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1">
                <span className="text-[13px] font-semibold text-graphite-50">{name(it.dataset)}</span>
                <span className="num break-all text-[12px] text-muted-foreground">{it.name}</span>
                <Decision drop={drop} onSet={(v) => onSet(i, k, v)} />
              </figcaption>
            </figure>
          )
        })}
      </div>
    </div>
  )
}

function Stat({ v, l, tone }: { v: string; l: string; tone?: "warn" }) {
  return (
    <div className="bg-graphite-900 px-4 py-3">
      <div className={cn("num text-[20px] leading-none", tone === "warn" && "text-state-warn")}>{v}</div>
      <div className="label mt-1.5 text-[12px] text-muted-foreground">{l}</div>
    </div>
  )
}
