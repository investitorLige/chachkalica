import { useCallback, useEffect, useState } from "react"
import { Link, useSearchParams } from "react-router"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { ArrowLeftRight, ArrowUpRight, ChevronLeft, ChevronRight, X } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { ScrollFade } from "@/components/data/ScrollFade"
import { Button } from "@/components/ui/button"
import type { Column, Delta, H2H, HeadToHead as H2HData, PairRow, Paired } from "./evApi"
import { ConfusionSection, CurvesSection, EvalLinks, Section, TagCompareSection } from "./CompareSections"

const DEFAULT_LIMIT = 24

/**
 * Two evals of one dataset head to head (``?a=base:12&b=pipeline:7``): the
 * classic ``compare-two/`` page. A is the baseline, B the challenger; every
 * delta is B − A. Below the paired breakdown sit the compare page's own
 * sections (confusion, curves, per tag).
 */
export function HeadToHead() {
  const [params, setParams] = useSearchParams()
  const a = params.get("a") ?? "", b = params.get("b") ?? ""
  const limit = Number.parseInt(params.get("limit") ?? "", 10) || DEFAULT_LIMIT
  const res = useQuery({
    queryKey: ["head-to-head", a, b, limit],
    queryFn: () => api.get<H2HData>(`/api/evals/head-to-head?${new URLSearchParams({ a, b, limit: String(limit) })}`),
    placeholderData: keepPreviousData,
    staleTime: 60_000,
  })
  if (res.error) return <ErrorPanel message={(res.error as Error).message} />
  if (!res.data) return <TableSkeleton />
  const d = res.data
  if (d.refused) {
    return (
      <>
        <PageHeader title="Head to head" actions={<Button variant="ghost" size="sm" asChild><a href={d.classic}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>} />
        <div className="max-w-[90ch] rounded-md border border-state-err/40 bg-state-err/5 px-4 py-3">
          <p className="mb-2 text-[13.5px]">These two evals cannot be put head to head:</p>
          <ul className="list-disc space-y-1 pl-5 text-[13px] text-graphite-200">{d.problems.map((p, i) => <li key={i}>{p}</li>)}</ul>
          <p className="mt-3 text-[12.5px] text-muted-foreground">A: {d.eval_a}<br />B: {d.eval_b}</p>
        </div>
      </>
    )
  }
  const h = d.h2h
  const swap = () => setParams({ a: b, b: a, ...(params.get("limit") ? { limit: String(limit) } : {}) })
  const more = () => setParams((p) => { const q = new URLSearchParams(p); q.set("limit", String(Math.min(200, limit * 2))); return q }, { replace: true })
  return (
    <>
      <PageHeader
        title={<>Head to head <span className="text-graphite-400">·</span> {h.a.model} <span className="text-graphite-400">vs</span> {h.b.model}</>}
        meta={<><span>both scored on <span className="text-graphite-200">{h.a.dataset}</span></span><span>every delta is B − A</span></>}
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={d.classic}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button size="sm" variant="outline" asChild><Link to={`/evals/compare?evals=${d.eval_tokens}`}>Compare page</Link></Button>
            <Button size="sm" onClick={swap}><ArrowLeftRight className="size-3.5" /> Swap A and B</Button>
          </>
        }
      />

      <div className="mb-3 grid grid-cols-1 items-stretch gap-3 md:grid-cols-[1fr_auto_1fr]">
        <Side tag="A · baseline" c={h.a} color="var(--chart-2)" />
        <span className="label hidden self-center text-[14px] font-bold uppercase text-muted-foreground md:block">vs</span>
        <Side tag="B · challenger" c={h.b} color="var(--chart-1)" />
      </div>
      {h.warnings.map((w, i) => <p key={i} className="mb-2 rounded-[3px] border border-state-warn/40 bg-state-warn/5 px-3 py-2 text-[12.5px] text-graphite-200">{w}</p>)}
      {/* The verdict is the one thing this page is about: it wears the tape. */}
      <p className="band mb-6 rounded-md px-4 py-3 text-[15px] font-semibold">{h.overview.verdict}</p>

      <div className="flex flex-col gap-8">
        <Section title="Overview" note="Green: B is better. Orange: A is.">
          <div className="max-w-3xl rounded-md border border-graphite-800">
            <DeltaTable rows={h.overview.rows.map((r) => ({ label: r.label, cols: [r.a_text, r.b_text], delta: r }))} heads={["A", "B", "Δ (B − A)"]} />
          </div>
        </Section>

        <Section title="What changed hands">
          {h.paired_error ? <p className="rounded-[3px] border border-state-warn/40 bg-state-warn/5 px-3 py-2 text-[12.5px] text-graphite-200">{h.paired_error}</p>
            : h.paired ? <ChangedHands p={h.paired} /> : null}
        </Section>

        {h.class_deltas.length > 0 && (
          <Section title="Per-class deltas" note="Biggest AP@50 move first.">
            <div className="rounded-md border border-graphite-800">
              <ScrollFade>
                <table className="w-full whitespace-nowrap text-[13px]">
                  <thead className="bg-graphite-900">
                    <tr>{["Class", "AP@50 A", "B", "Δ", "AP@50-95 Δ", "Precision Δ", "Recall Δ"].map((t, i) => (
                      <th key={t} className={cn("label px-3 py-2 text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400", i ? "text-right" : "text-left")}>{t}</th>
                    ))}</tr>
                  </thead>
                  <tbody>
                    {h.class_deltas.map((r) => (
                      <tr key={r.class_name} className="border-t border-graphite-850">
                        <td className="px-3 py-1.5 font-medium">{r.class_name}</td>
                        <td className="num px-3 py-1.5 text-right">{r.ap50.a_text}</td>
                        <td className="num px-3 py-1.5 text-right">{r.ap50.b_text}</td>
                        <DeltaCell d={r.ap50} /><DeltaCell d={r.ap50_95} /><DeltaCell d={r.precision} /><DeltaCell d={r.recall} />
                      </tr>
                    ))}
                  </tbody>
                </table>
              </ScrollFade>
            </div>
          </Section>
        )}

        {h.paired && (
          <>
            <PairGallery title="Where B did better" note="Images where B makes the fewest mistakes compared with A, most improved first."
              rows={h.paired.b_better} total={h.paired.images.b_better} h={h} onMore={more} />
            <PairGallery title="Where A did better" note="Images where B regressed: more misses or false positives than A, worst first."
              rows={h.paired.a_better} total={h.paired.images.a_better} h={h} onMore={more} />
          </>
        )}

        <Section title="Per-eval detail"><EvalLinks columns={d.columns} /></Section>
        <ConfusionSection matrices={d.confusion_matrices} />
        <CurvesSection url={d.tag_compare_url} tokens={d.eval_tokens} defaultOpen />
        <TagCompareSection url={d.tag_compare_url} tokens={d.eval_tokens} />
      </div>
    </>
  )
}

function Side({ tag, c, color }: { tag: string; c: Column; color: string }) {
  return (
    <div className="rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3" style={{ boxShadow: `inset 3px 0 0 ${color}` }}>
      <div className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{tag}</div>
      <div className="mt-0.5 text-[15px] font-semibold">{c.model}</div>
      <div className="text-[12px] text-muted-foreground">{c.arch} · {c.kind} eval <span className="num">#{c.orig_id}</span>{c.evaluated_at && <> · evaluated <span className="num">{c.evaluated_at.replace("T", " ")}</span></>}</div>
    </div>
  )
}

const tone = (better: Delta["better"]) => better === "b" ? "text-state-ok font-semibold" : better === "a" ? "text-state-err font-semibold" : "text-muted-foreground"

function DeltaCell({ d }: { d: Delta }) {
  return <td className={cn("num px-3 py-1.5 text-right", tone(d.better))}>{d.delta_text}</td>
}

function DeltaTable({ rows, heads }: { rows: { label: string; cols: string[]; delta: Delta }[]; heads: string[] }) {
  return (
    <table className="w-full whitespace-nowrap text-[13px]">
      <thead className="bg-graphite-900">
        <tr>
          <th className="label px-3 py-2 text-left text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400">Metric</th>
          {heads.map((t) => <th key={t} className="label px-3 py-2 text-right text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400">{t}</th>)}
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.label} className="border-t border-graphite-850">
            <td className="px-3 py-1.5 font-medium">{r.label}</td>
            {r.cols.map((v, i) => <td key={i} className={cn("num px-3 py-1.5 text-right", (i === 0 ? r.delta.a : r.delta.b) == null && "text-muted-foreground")}>{v}</td>)}
            <DeltaCell d={r.delta} />
          </tr>
        ))}
      </tbody>
    </table>
  )
}

const BUCKETS: { key: "both" | "only_b" | "only_a" | "neither"; label: string; color: string }[] = [
  { key: "both", label: "both", color: "var(--graphite-400)" },
  { key: "only_b", label: "only B", color: "var(--state-ok)" },
  { key: "only_a", label: "only A", color: "var(--state-err)" },
  { key: "neither", label: "neither", color: "var(--graphite-700)" },
]

function ChangedHands({ p }: { p: Paired }) {
  const bx = p.boxes
  const tiles: [string, React.ReactNode, string, string?][] = [
    ["Found by both", bx.both, `of ${bx.total} labelled boxes`],
    ["Only B found", bx.only_b, "B's gains", "text-state-ok"],
    ["Only A found", bx.only_a, "B's regressions", "text-state-err"],
    ["Neither found", bx.neither, "missed by both"],
    ["False positives", <>{p.false_positives.a} → {p.false_positives.b}</>, "A → B, at each eval's confidence"],
  ]
  return (
    <div className="flex flex-col gap-3">
      <p className="max-w-[100ch] text-[12.5px] text-muted-foreground">
        Every labelled box, paired across the two evals. A box counts as found when the model's box matches it at IoU ≥ <span className="num">{p.iou}</span> and
        the eval's own confidence (A ≥ <span className="num">{p.score_threshold_a}</span>, B ≥ <span className="num">{p.score_threshold_b}</span>): the same boxes the recall above counts.
      </p>
      <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-3 xl:grid-cols-5">
        {tiles.map(([k, v, s, c]) => (
          <div key={k} className="bg-graphite-900 px-4 py-3">
            <dt className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{k}</dt>
            <dd className={cn("num mt-0.5 text-[20px]", c)}>{v}</dd>
            <dd className="text-[11.5px] text-muted-foreground">{s}</dd>
          </div>
        ))}
      </dl>
      {bx.total > 0 && (
        <div>
          <div className="flex h-3 max-w-3xl gap-[2px] overflow-hidden rounded-[3px]" role="img"
            aria-label={BUCKETS.map((b) => `${b.label} ${bx[b.key]}`).join(", ")}>
            {BUCKETS.map((b) => bx[b.key] > 0 && <span key={b.key} title={`${b.label}: ${bx[b.key]}`} style={{ flex: bx[b.key], background: b.color }} />)}
          </div>
          <ul className="mt-1.5 flex flex-wrap gap-x-4 text-[12px] text-muted-foreground">
            {BUCKETS.map((b) => <li key={b.key} className="flex items-center gap-1.5"><i className="inline-block size-2.5 rounded-[2px]" style={{ background: b.color }} />{b.label} <span className="num text-graphite-200">{bx[b.key]}</span></li>)}
          </ul>
        </div>
      )}
      <p className="text-[13px] text-graphite-200">{bx.chance_note}</p>
      <p className="max-w-[100ch] text-[12.5px] text-muted-foreground">
        Images: B makes fewer mistakes on <b className="num text-graphite-200">{p.images.b_better}</b>, A on <b className="num text-graphite-200">{p.images.a_better}</b>;
        {" "}<span className="num">{p.images.tied_wrong}</span> have the same number of mistakes and <span className="num">{p.images.clean}</span> are perfect for both (a mistake is a missed box or a false positive).
        {(p.images.only_in_a > 0 || p.images.only_in_b > 0) && <> <span className="num">{p.images.only_in_a}</span> image(s) only A scored and <span className="num">{p.images.only_in_b}</span> only B scored were left out.</>}
        {p.unpaired_boxes > 0 && <> <span className="num">{p.unpaired_boxes}</span> box(es) of A had no counterpart in B and were left out.</>}
      </p>
      {p.class_rows.length > 1 && (
        <div className="max-w-4xl rounded-md border border-graphite-800">
          <ScrollFade>
            <table className="w-full whitespace-nowrap text-[13px]">
              <thead className="bg-graphite-900">
                <tr>{["Class", "both", "only B", "only A", "neither", "net for B", "sign test p"].map((t, i) => (
                  <th key={t} className={cn("label px-3 py-2 text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400", i ? "text-right" : "text-left")}>{t}</th>
                ))}</tr>
              </thead>
              <tbody>
                {p.class_rows.map((r) => (
                  <tr key={r.class_name} className="border-t border-graphite-850">
                    <td className="px-3 py-1.5 font-medium">{r.class_name}</td>
                    <td className="num px-3 py-1.5 text-right">{r.both}</td>
                    <td className="num px-3 py-1.5 text-right">{r.only_b}</td>
                    <td className="num px-3 py-1.5 text-right">{r.only_a}</td>
                    <td className="num px-3 py-1.5 text-right">{r.neither}</td>
                    <td className={cn("num px-3 py-1.5 text-right", r.net > 0 ? "font-semibold text-state-ok" : r.net < 0 ? "font-semibold text-state-err" : "text-muted-foreground")}>{r.net > 0 ? "+" : ""}{r.net}</td>
                    <td className={cn("num px-3 py-1.5 text-right", r.p_value == null && "text-muted-foreground")}>{r.p_value == null ? "—" : r.p_value.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollFade>
        </div>
      )}
    </div>
  )
}

const pairImage = (base: string, image: string) => `${base}&image=${encodeURIComponent(image)}`

function PairCaption({ r }: { r: PairRow }) {
  return (
    <span className="text-[12px] text-muted-foreground">
      mistakes <b className="num text-graphite-200">{r.errors_a} → {r.errors_b}</b> · found A <span className="num">{r.found_a}/{r.gt}</span>, B <span className="num">{r.found_b}/{r.gt}</span> · false positives A <span className="num">{r.fp_a}</span>, B <span className="num">{r.fp_b}</span>
    </span>
  )
}

function PairGallery({ title, note, rows, total, h, onMore }: { title: string; note: string; rows: PairRow[]; total: number; h: H2H; onMore: () => void }) {
  const [open, setOpen] = useState<number | null>(null)
  return (
    <Section title={title} note={note} aside={<span className="num text-[12px] text-muted-foreground">{rows.length} of {total}</span>}>
      <p className="mb-2 text-[12px] text-muted-foreground">Each frame shows that model's boxes: labelled boxes green when found, red when missed; predictions blue, orange where they matched nothing.</p>
      {rows.length === 0 ? <p className="text-[12.5px] text-muted-foreground">None.</p> : (
        <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
          {rows.map((r, i) => (
            <button key={r.image} onClick={() => setOpen(i)} className="rounded-md border border-graphite-800 bg-graphite-900 p-2 text-left hover:border-graphite-700 focus-visible:outline-2 focus-visible:outline-fluoro">
              <div className="mb-1.5 flex flex-wrap items-baseline justify-between gap-2 px-0.5">
                <code className="num truncate text-[12px] text-graphite-200">{r.image}</code>
                <PairCaption r={r} />
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {(["A", "B"] as const).map((s) => (
                  <figure key={s} className="m-0">
                    <figcaption className="label mb-0.5 text-[11px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{s}</figcaption>
                    <img loading="lazy" alt={`${r.image} with ${s}'s boxes`} src={pairImage(s === "A" ? h.image_url_a : h.image_url_b, r.image)}
                      className="aspect-[4/3] w-full rounded-[3px] bg-black object-contain" />
                  </figure>
                ))}
              </div>
            </button>
          ))}
        </div>
      )}
      {total > rows.length && (
        <Button variant="outline" size="sm" className="mt-3" onClick={onMore}>Show more ({(total - rows.length).toLocaleString()} left)</Button>
      )}
      {open !== null && rows[open] && <PairLightbox rows={rows} index={open} setIndex={setOpen} h={h} />}
    </Section>
  )
}

/** A's frame beside B's, one pair per screen; ← → step, Esc closes. */
function PairLightbox({ rows, index, setIndex, h }: { rows: PairRow[]; index: number; setIndex: (i: number | null) => void; h: H2H }) {
  const r = rows[index]
  const go = useCallback((d: number) => { const n = index + d; if (n >= 0 && n < rows.length) setIndex(n) }, [index, rows.length, setIndex])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") go(1)
      else if (e.key === "ArrowLeft") go(-1)
      else if (e.key === "Escape") setIndex(null)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [go, setIndex])
  useEffect(() => {
    const next = rows[index + 1]
    if (next) for (const base of [h.image_url_a, h.image_url_b]) { const im = new Image(); im.src = pairImage(base, next.image) }
  }, [index, rows, h])
  return (
    <div role="dialog" aria-modal="true" aria-label={r.image} className="fixed inset-0 z-50 flex flex-col bg-black/92">
      <div className="flex items-center gap-3 border-b border-graphite-800 bg-graphite-900 px-4 py-2">
        <span className="num text-[12px] text-muted-foreground">{index + 1} of {rows.length}</span>
        <code className="num truncate text-[12.5px] text-graphite-200">{r.image}</code>
        <PairCaption r={r} />
        <Button variant="ghost" size="icon" className="ml-auto size-8" onClick={() => setIndex(null)} aria-label="Close"><X className="size-4" /></Button>
      </div>
      <div className="relative grid min-h-0 flex-1 grid-cols-1 gap-2 p-4 md:grid-cols-2">
        {(["A", "B"] as const).map((s) => (
          <figure key={s} className="m-0 flex min-h-0 flex-col">
            <figcaption className="label mb-1 text-[12px] font-bold uppercase tracking-[0.06em] text-graphite-200">{s} · {s === "A" ? h.a.model : h.b.model}</figcaption>
            <img key={r.image} src={pairImage(s === "A" ? h.image_url_a : h.image_url_b, r.image)} alt={`${r.image} with ${s}'s boxes`}
              className="min-h-0 flex-1 object-contain animate-in fade-in duration-150" />
          </figure>
        ))}
        <button onClick={() => go(-1)} disabled={index === 0} aria-label="Previous pair"
          className="absolute left-3 top-1/2 grid size-11 -translate-y-1/2 place-items-center rounded-full bg-graphite-850/80 hover:bg-graphite-800 disabled:opacity-20"><ChevronLeft className="size-5" /></button>
        <button onClick={() => go(1)} disabled={index === rows.length - 1} aria-label="Next pair"
          className="absolute right-3 top-1/2 grid size-11 -translate-y-1/2 place-items-center rounded-full bg-graphite-850/80 hover:bg-graphite-800 disabled:opacity-20"><ChevronRight className="size-5" /></button>
      </div>
      <p className="px-4 pb-2 text-[11.5px] text-muted-foreground">← → to step through, Esc to close. Green found, red missed, blue matched prediction, orange unmatched.</p>
    </div>
  )
}
