import { useMemo, useState } from "react"
import { Link, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowLeft, ArrowUpRight, Lock, Scissors } from "lucide-react"
import { api, classicUrl, submitClassicAction } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { anyOk, datasetImage, type DupReport, type DupReview, invalidateAfterPrune, type Msg, parseIds, plural, showMessages } from "./dsxApi"
import { Banner, Disclosure, Lightbox, Note, SectionTitle, Thumb } from "./ViewerBits"

// Rows are capped like the classic page: each carries thumbnails.
const GROUP_ROWS = 100
const PAIR_ROWS = 200
const GROUP_THUMBS = 12

const similarity = (bits: number, total: number) => 100 * (1 - bits / total)
const maxBits = (threshold: number, total: number) => Math.floor(((100 - threshold) * total) / 100 + 1e-9)
const pct = (v: number) => `${Math.round(v * 10) / 10}%`

/** The grouping at one threshold, read from the precomputed levels. */
function levelAt(r: DupReport, threshold: number) {
  const d = r.pair_data
  const loosest = Object.keys(d.levels).length - 1
  const bits = Math.min(maxBits(threshold, d.bits), loosest)
  const level = d.levels[String(bits)] ?? { pairs: 0, groups: [], sample: [] }
  const extra = level.groups.reduce((n, g) => n + g.length - 3, 0)
  return { bits, level, extra }
}

/**
 * "Check for duplicate images" drawn natively: every duplicate inside each
 * selected dataset, regrouped live by a per-dataset similarity slider, and the
 * prune that keeps the first image of each group. The prune runs the classic
 * action's own handler (fleet/admin.py check_duplicate_images).
 *
 * Route: /datasets/duplicates-review?ids=1,2[&origin=1]
 */
export function DuplicatesReview() {
  const [params] = useSearchParams()
  const ids = parseIds(params.get("ids"))
  const origin = parseIds(params.get("origin"))[0] ?? ""
  const idKey = ids.join(",")
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ["dataset-dup-review", idKey, origin],
    queryFn: () => api.get<DupReview>(`/api/datasets/duplicates-review?ids=${idKey}${origin ? `&origin=${origin}` : ""}`),
    enabled: ids.length > 0,
    // Hashing a dataset is the expensive part; never redo it behind the operator's back.
    staleTime: Infinity, refetchOnWindowFocus: false, retry: false,
  })
  const [thresholds, setThresholds] = useState<Record<number, number>>({})
  const [prune, setPrune] = useState<Set<number>>(new Set())
  const [confirm, setConfirm] = useState(false)
  const [img, setImg] = useState<{ src: string; name: string } | null>(null)
  const [queued, setQueued] = useState<Msg[] | null>(null)

  const run = useMutation({
    mutationFn: (body: { prune: number[]; similarity: Record<string, number> }) =>
      api.post<{ ok: boolean; messages: Msg[] }>("/api/datasets/duplicates-review", { ids, origin, ...body }),
    onSuccess: (res, body) => {
      showMessages(res.messages)
      if (anyOk(res.messages)) {
        setQueued(res.messages)
        setPrune(new Set())
        invalidateAfterPrune(qc, [...new Set([origin, ...body.prune.map(String)].filter(Boolean))])
      }
    },
    onError: (e: Error) => toast.error(e.message),
  })

  const back = origin ? `/datasets/duplicates/${origin}` : "/datasets/fleet.dataset"
  const backLabel = origin ? "Back to duplicates" : "Back to datasets"

  if (!ids.length) return <ErrorPanel message="Pick datasets on the Datasets list and run “Check for duplicate images”." />
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) {
    return (
      <>
        <PageHeader title="Duplicate images" meta={<span>Hashing every image of {ids.length} dataset{plural(ids.length)}… this can take a minute or two on a big one.</span>} />
        <TableSkeleton />
      </>
    )
  }
  const d = q.data
  const single = d.reports.length === 1 ? d.reports[0] : null
  const thr = (pk: number) => thresholds[pk] ?? d.default_similarity
  const prunable = d.reports.filter((r) => r.has_pairs)
  const chosen = prunable.filter((r) => prune.has(r.dataset.pk) && !r.dataset.keep)
  const classic = () => {
    toast.message("Hashing images on the classic page…")
    submitClassicAction(classicUrl(d.urls.changelist), "check_duplicate_images", ids)
  }

  return (
    <>
      <PageHeader
        title={single ? <>Duplicate images <span className="text-graphite-400">·</span> {single.dataset.name}</> : "Duplicate images"}
        crumbs={[
          { label: "Datasets", to: "/datasets/fleet.dataset" },
          ...(single ? [{ label: single.dataset.name, to: `/datasets/fleet.dataset/${single.dataset.pk}` }] : []),
          ...(origin ? [{ label: "Duplicates", to: back }] : []),
          { label: "Review & prune" },
        ]}
        meta={!single && d.reports.length > 0 && <span><span className="num text-graphite-200">{d.reports.length}</span> datasets</span>}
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
          <p className="mt-1 text-muted-foreground">The groups below are from before the prune. <Link to={back} className="underline underline-offset-4 hover:text-foreground">{backLabel}</Link> when it has run.</p>
        </Banner>
      )}

      {d.reports.length > 0 && (
        <Note className="mb-6 mt-0">
          Each pair of images gets a similarity: the share of an 8×8 difference hash the two agree on, so 100% is the
          same picture (or the same file) and lower means more of it changed. A re-export at another size or
          compression usually stays above 90%. Images count as duplicates at or above each dataset's threshold, and
          anything linked through a third image joins the same group. Pairs are listed down to{" "}
          <span className="num">{d.min_similarity}%</span>; below that the hash no longer tells the same picture from a
          similar one. Only images inside each dataset are compared; to compare datasets against each other, resolve their
          overlaps.
        </Note>
      )}

      <div className="flex flex-col gap-10">
        {d.reports.map((r) => (
          <ReportView key={r.dataset.pk} r={r} d={d} showName={!single} threshold={thr(r.dataset.pk)}
            setThreshold={(v) => setThresholds((t) => ({ ...t, [r.dataset.pk]: v }))} onOpen={setImg} />
        ))}
      </div>

      {prunable.length > 0 && (
        <section aria-label="Prune" className="mt-10 rounded-md border border-graphite-800 bg-graphite-900 px-4 py-4">
          <SectionTitle>Prune</SectionTitle>
          <p className="max-w-[78ch] text-[13px] text-graphite-200">
            Pruning keeps the first image of each group and deletes the rest, grouping at the threshold each dataset's
            slider is set to. It runs as a background job that re-hashes the dataset first; deleted images and their
            label files are backed up before removal.
          </p>
          <ul className="mt-3 flex flex-col gap-2">
            {prunable.map((r) => {
              const t = thr(r.dataset.pk)
              const { extra } = levelAt(r, t)
              const id = `prune-${r.dataset.pk}`
              return (
                <li key={r.dataset.pk} className="flex items-center gap-2.5 text-[13.5px]">
                  <Checkbox id={id} disabled={r.dataset.keep || !extra} checked={prune.has(r.dataset.pk) && !r.dataset.keep}
                    onCheckedChange={(c) => setPrune((s) => { const n = new Set(s); if (c) n.add(r.dataset.pk); else n.delete(r.dataset.pk); return n })} />
                  <label htmlFor={id} className={cn(r.dataset.keep && "text-muted-foreground")}>
                    Prune <span className="num text-state-warn">{extra.toLocaleString()}</span> duplicate image{plural(extra)} from{" "}
                    <span className="font-semibold">{r.dataset.name}</span> at ≥<span className="num">{t}%</span> similarity
                  </label>
                  {r.dataset.keep && <span className="flex items-center gap-1 text-[12px] text-muted-foreground"><Lock className="size-3" /> kept as is, never pruned</span>}
                </li>
              )
            })}
          </ul>
          <div className="mt-4 flex gap-2">
            <Button size="sm" className="bg-state-err text-white hover:bg-state-err/90" disabled={!chosen.length || run.isPending} onClick={() => setConfirm(true)}>
              <Scissors className="size-3.5" /> Prune duplicate images
            </Button>
            <Button variant="ghost" size="sm" asChild><Link to={back}>Cancel</Link></Button>
          </div>
        </section>
      )}

      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Prune duplicates from {chosen.length === 1 ? chosen[0].dataset.name : `${chosen.length} datasets`}?</DialogTitle>
            <DialogDescription>
              {chosen.map((r) => `${r.dataset.name}: ${levelAt(r, thr(r.dataset.pk)).extra} at ≥${thr(r.dataset.pk)}%`).join(" · ")}.
              The worker re-hashes each dataset, keeps the first image of every group and backs up the rest before deleting them.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirm(false)}>Cancel</Button>
            <Button className="bg-state-err text-white hover:bg-state-err/90" onClick={() => {
              setConfirm(false)
              run.mutate({
                prune: chosen.map((r) => r.dataset.pk),
                similarity: Object.fromEntries(chosen.map((r) => [String(r.dataset.pk), thr(r.dataset.pk)])),
              })
            }}>
              Queue the prune
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      <Lightbox img={img} onClose={() => setImg(null)} />
    </>
  )
}

function ReportView({ r, d, showName, threshold, setThreshold, onOpen }: {
  r: DupReport; d: DupReview; showName: boolean; threshold: number; setThreshold: (v: number) => void
  onOpen: (img: { src: string; name: string }) => void
}) {
  const { bits, level, extra } = levelAt(r, threshold)
  const total = r.pair_data.bits
  const names = r.pair_data.names
  const size = d.thumb_width
  const thumb = (name: string, keep = false) => (
    <Thumb key={name} name={name} size={Math.round(size * 0.7)} keep={keep} onOpen={onOpen}
      src={datasetImage(d.urls, r.dataset.pk, name, size)} full={datasetImage(d.urls, r.dataset.pk, name)} />
  )

  // Least alike first: the borderline pairs the threshold decides.
  const pairs = useMemo(() => {
    const out: { a: string; b: string; s: number }[] = []
    let sampled = false
    for (let b = bits; b >= 0 && out.length < PAIR_ROWS; b--) {
      const step = r.pair_data.levels[String(b)]
      if (!step) continue
      const exactly = step.pairs - (b > 0 ? r.pair_data.levels[String(b - 1)]?.pairs ?? 0 : 0)
      if (step.sample.length < exactly) sampled = true
      const s = similarity(b, total)
      for (const p of step.sample.slice(0, PAIR_ROWS - out.length)) out.push({ a: names[p[0]], b: names[p[1]], s })
    }
    return { rows: out, sampled }
  }, [bits, r, names, total])

  return (
    <section aria-label={r.dataset.name}>
      {showName && (
        <header className="mb-3 flex items-baseline gap-3 border-b border-graphite-800 pb-2">
          <h2 className="label text-[20px] font-bold">{r.dataset.name}</h2>
          <Link to={`/datasets/duplicates/${r.dataset.pk}`} className="text-[12.5px] text-graphite-400 underline-offset-4 hover:text-foreground hover:underline">Duplicates verdict</Link>
        </header>
      )}
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-4">
        <Stat v={r.image_count.toLocaleString()} l="images" />
        <Stat v={extra.toLocaleString()} l={`duplicate${plural(extra)}`} tone={extra ? "warn" : "ok"} />
        <Stat v={level.groups.length.toLocaleString()} l={`group${plural(level.groups.length)}`} />
        <Stat v={level.pairs.toLocaleString()} l={`similar pair${plural(level.pairs)}`} />
      </div>

      {r.has_pairs ? (
        <>
          <label className="mt-4 flex max-w-xl items-center gap-3 text-[13px] text-graphite-200">
            <span className="label whitespace-nowrap font-semibold uppercase tracking-[0.04em]">Prune at ≥</span>
            <input type="range" min={d.min_similarity} max={100} step={1} value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))} aria-label={`Similarity threshold for ${r.dataset.name}`}
              className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" />
            <span className="num w-14 text-right text-[15px] text-fluoro">{threshold}%</span>
            <span className="text-muted-foreground">similarity</span>
          </label>

          <div className="mt-4">
            <Disclosure title="Groups" count={level.groups.length.toLocaleString()} defaultOpen>
              {level.groups.length ? (
                <div className="overflow-x-auto rounded-md border border-graphite-800">
                  <table className="w-full border-collapse text-[12.5px]">
                    <thead className="bg-graphite-900">
                      <tr className="label text-left text-[12px] uppercase tracking-[0.04em] text-muted-foreground">
                        <th className="px-3 py-2 font-semibold">Keep</th>
                        <th className="px-3 py-2 font-semibold">Duplicates (pruned)</th>
                        <th className="px-3 py-2 text-right font-semibold">Similarity</th>
                      </tr>
                    </thead>
                    <tbody>
                      {level.groups.slice(0, GROUP_ROWS).map((g) => {
                        const most = similarity(g[0], total), least = similarity(g[1], total)
                        const extras = g.slice(3).map((i) => names[i])
                        return (
                          <tr key={g[2]} className="border-t border-graphite-850 align-top">
                            <td className="px-3 py-2">{thumb(names[g[2]], true)}</td>
                            <td className="px-3 py-2">
                              <div className="flex flex-wrap gap-2">{extras.slice(0, GROUP_THUMBS).map((n) => thumb(n))}</div>
                              {extras.length > GROUP_THUMBS && (
                                <p className="mt-1.5 break-all text-[12px] text-muted-foreground">
                                  +<span className="num">{extras.length - GROUP_THUMBS}</span> more: {extras.slice(GROUP_THUMBS).join(", ")}
                                </p>
                              )}
                            </td>
                            <td className={cn("num whitespace-nowrap px-3 py-2 text-right", least === 100 ? "text-state-ok" : "text-state-warn")}>
                              {most === least ? pct(most) : `${pct(least)}–${pct(most)}`}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              ) : <Note className="mt-0">No groups at this threshold.</Note>}
              {level.groups.length > GROUP_ROWS && <Note>Showing the first <span className="num">{GROUP_ROWS}</span> of <span className="num">{level.groups.length}</span> groups.</Note>}
            </Disclosure>
            <Disclosure title="Duplicate pairs" count={level.pairs.toLocaleString()}>
              {pairs.rows.length ? (
                <div className="overflow-x-auto rounded-md border border-graphite-800">
                  <table className="w-full border-collapse text-[12.5px]">
                    <thead className="bg-graphite-900">
                      <tr className="label text-left text-[12px] uppercase tracking-[0.04em] text-muted-foreground">
                        <th className="px-3 py-2 font-semibold">Image</th>
                        <th className="px-3 py-2 font-semibold">Matches</th>
                        <th className="px-3 py-2 text-right font-semibold">Similarity</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pairs.rows.map((p, i) => (
                        <tr key={`${p.a}|${p.b}|${i}`} className="border-t border-graphite-850 align-top">
                          <td className="px-3 py-2">{thumb(p.a)}</td>
                          <td className="px-3 py-2">{thumb(p.b)}</td>
                          <td className={cn("num whitespace-nowrap px-3 py-2 text-right", p.s === 100 ? "text-state-ok" : "text-state-warn")}>{pct(p.s)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : <Note className="mt-0">No pairs at this threshold.</Note>}
              {pairs.rows.length < level.pairs && (
                <Note>
                  Showing <span className="num">{pairs.rows.length}</span> of <span className="num">{level.pairs}</span> pairs, least similar first
                  {pairs.sampled ? " (a sample of each similarity step)." : "."}
                </Note>
              )}
            </Disclosure>
          </div>
        </>
      ) : (
        <Note>No images in this dataset are <span className="num">{d.min_similarity}%</span> similar or more.</Note>
      )}
    </section>
  )
}

function Stat({ v, l, tone }: { v: string; l: string; tone?: "ok" | "warn" }) {
  return (
    <div className="bg-graphite-900 px-4 py-3">
      <div className={cn("num text-[20px] leading-none", tone === "warn" && "text-state-warn", tone === "ok" && "text-state-ok")}>{v}</div>
      <div className="label mt-1.5 text-[12px] text-muted-foreground">{l}</div>
    </div>
  )
}
