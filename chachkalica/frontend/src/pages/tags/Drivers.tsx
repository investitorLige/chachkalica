import { createContext, useContext, useEffect, useId, useMemo, useState } from "react"
import { useSearchParams } from "react-router"
import { useQuery, keepPreviousData } from "@tanstack/react-query"
import { ArrowDownRight, ArrowUpRight, ChevronDown, Images } from "lucide-react"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel } from "@/components/data/ResourceTable"
import { ScrollFade } from "@/components/data/ScrollFade"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { HoverLayer, useHover } from "@/components/visual/Hover"
import { DragBand, fitY, svgPoint, useSpanZoom, ZoomFrame } from "@/components/visual/zoom"
import { Gallery, type Selector } from "./Gallery"
import { SourcePicker } from "./SourcePicker"
import { ScopeBar } from "./ScopeBar"
import { GlossaryProvider, Term, TermText } from "./Term"
import { api } from "@/lib/api"
import { driversData, fmtX, safeSummary, taUrl, type TaContext, type Drivers as DriversData, type Effect, type ModelCurve, type Pair, type Trend } from "./taApi"

const pct = (v: number | null | undefined, d = 0) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`)
// Diverging: ocean for "moves opposite", magenta for "moves together", graphite at zero.
const div = (r: number | null) => {
  if (r == null) return "var(--graphite-850)"
  const a = Math.min(1, Math.abs(r))
  return `oklch(${(0.26 + a * 0.36).toFixed(3)} ${(0.01 + a * 0.15).toFixed(3)} ${r < 0 ? 230 : 350})`
}
// Error rate on the dark ground: one hue (hi-vis orange), dark → hot.
const heat = (t: number | null, max = 1) => {
  if (t == null) return "var(--graphite-850)"
  const v = Math.max(0, Math.min(1, t / max))
  return `oklch(${(0.27 + v * 0.45).toFixed(3)} ${(0.04 + v * 0.15).toFixed(3)} 38)`
}

type Cond = { feature: string; lo?: number | null; hi?: number | null; closed?: boolean; level?: string; missing?: boolean; q_lo?: number; q_hi?: number }
/** Open the images behind a slice, inside the section the click came from. */
const ShowCtx = createContext<(title: string, where: Cond[] | null, params?: Record<string, string>) => void>(() => {})
const useShow = () => useContext(ShowCtx)

/** Bin edges halfway between neighbouring x values: the rows a point stands for. */
function midRanges(xs: number[]) {
  return xs.map((x, i) => ({
    lo: i === 0 ? null : (xs[i - 1] + x) / 2,
    hi: i === xs.length - 1 ? null : (x + xs[i + 1]) / 2,
  }))
}

/** "19 px–53 px" / "12%–30%" / "0.05–0.09" → numbers on the measure's own scale. */
function parseRange(label: string): { lo: number | null; hi: number | null } {
  const parts = label.split(/–|—/).map((p) => p.trim())
  const num = (p: string) => {
    if (!p) return null
    const m = p.replace(/,/g, "").match(/-?\d+(\.\d+)?/)
    if (!m) return null
    let v = Number(m[0])
    if (/\dk\b|k px/.test(p)) v *= 1000
    if (p.includes("%")) v /= 100
    return v
  }
  return { lo: num(parts[0]), hi: num(parts[1] ?? "") }
}

const OPEN_KEY = "chk.drivers.open"

export function Drivers() {
  const [params, setParams] = useSearchParams()
  const query = useMemo(() => {
    const p = new URLSearchParams()
    for (const k of ["kind", "eval", "source", "hide", "scope", "scope_frames"]) if (params.get(k)) p.set(k, params.get(k)!)
    return p.toString()
  }, [params])
  const population = (params.get("population") as "miss" | "false_alarm") || "miss"
  const cls = params.get("class") ?? ""
  const d = useQuery({
    queryKey: ["drivers", query, population, cls],
    queryFn: () => driversData<DriversData>(query, { population, class: cls }),
    placeholderData: keepPreviousData,
    staleTime: 300_000,
  })
  const [open, setOpen] = useState<Set<number>>(() => {
    try { const raw = localStorage.getItem(OPEN_KEY); if (raw) return new Set(JSON.parse(raw) as number[]) } catch { /* default */ }
    return new Set([1])
  })
  useEffect(() => { try { localStorage.setItem(OPEN_KEY, JSON.stringify([...open])) } catch { /* not essential */ } }, [open])
  const toggle = (n: number, force?: boolean) => setOpen((cur) => {
    const next = new Set(cur)
    if (force ?? !next.has(n)) next.add(n); else next.delete(n)
    return next
  })
  // Tag analytics' own tag groups (model input, frame quality, hands…), to
  // organise section 1 the way that page organises its tags.
  const ctx = useQuery({
    queryKey: ["ta-context", query],
    queryFn: () => api.get<TaContext>(`/api/tag-analytics?${query}`),
    staleTime: 300_000,
  })
  const groups = useMemo(() => {
    const m = new Map<string, string>()
    const r = ctx.data?.report as unknown as { breakdowns?: { name: string; group?: string }[]; person_breakdowns?: { name: string; group?: string }[] } | undefined
    for (const b of [...(r?.breakdowns ?? []), ...(r?.person_breakdowns ?? [])]) if (b.group) m.set(b.name, b.group)
    return m
  }, [ctx.data])
  const [gallery, setGallery] = useState<{ section: number; selector: Selector } | null>(null)
  const [pairPick, setPairPick] = useState<[string, string] | null>(null)
  const set = (k: string, v: string) => { const n = new URLSearchParams(params); if (v) n.set(k, v); else n.delete(k); setParams(n) }

  if (!params.get("eval")) return <ErrorPanel message="Open this page from an eval's Tag analytics." />
  if (d.error) return <ErrorPanel message={(d.error as Error).message} />
  const data = d.data
  const rate = population === "miss" ? "miss rate" : "false-alarm rate"
  const showIn = (section: number) => (title: string, where: Cond[] | null, extra?: Record<string, string>) => {
    setGallery({
      section,
      selector: where ? { title, drivers: { population, cls, where: where as unknown as Record<string, unknown>[] } } : { title, params: extra ?? {} },
    })
    requestAnimationFrame(() => document.getElementById(`dr-gallery-${section}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" }))
  }
  const galleryFor = (n: number) => (
    <div id={`dr-gallery-${n}`}>
      {gallery?.section === n && <div className="mt-3"><Gallery query={query} selector={gallery.selector} onClose={() => setGallery(null)} /></div>}
    </div>
  )

  return (
    <HoverLayer>
     <GlossaryProvider glossary={data?.glossary}>
      <PageHeader
        title="What drives errors"
        crumbs={[{ label: "Tag analytics", to: `/tag-analytics?${query}` }]}
        meta={data && <>
          <span><span className="num text-graphite-200">{data.rows.toLocaleString()}</span> {data.population_label}</span>
          <span>scored at confidence <span className="num text-graphite-200">{data.score_cut}</span>, IoU <span className="num text-graphite-200">{data.iou}</span></span>
        </>}
        actions={<Button variant="ghost" size="sm" asChild><a href={taUrl("drivers/", query)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>}
      />

      {ctx.data && <SourcePicker current={ctx.data.source} choices={ctx.data.source_choices} onPick={() => { setGallery(null); setPairPick(null) }} />}
      {ctx.data && <ScopeBar scope={ctx.data.scope} onChange={() => { setGallery(null); setPairPick(null) }} />}

      <div className="mb-5 flex flex-wrap items-center gap-3">
        <div role="radiogroup" aria-label="Which errors" className="flex rounded-md bg-graphite-900 p-1">
          {([["miss", "Missed boxes"], ["false_alarm", "False alarms"]] as const).map(([k, l]) => (
            <button key={k} role="radio" aria-checked={population === k} onClick={() => { setGallery(null); set("population", k === "miss" ? "" : k) }}
              className={cn("rounded-[4px] px-4 py-1.5 text-[13.5px]", population === k ? "band font-medium" : "text-graphite-200 hover:bg-graphite-850")}>{l}</button>
          ))}
        </div>
        {data && data.classes.length > 1 && (
          <select value={cls} onChange={(e) => { setGallery(null); set("class", e.target.value) }} aria-label="Class"
            className="h-9 rounded-md border border-graphite-700 bg-graphite-950 px-2.5 text-[13px]">
            <option value="">all classes</option>
            {data.classes.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
        )}
        {d.isFetching && <span className="text-[12.5px] text-muted-foreground">Fitting… this takes a few seconds.</span>}
        <span className="ml-auto flex gap-3 text-[12.5px]">
          <button className="text-graphite-200 underline underline-offset-4 hover:text-foreground" onClick={() => setOpen(new Set([1, 2, 3, 4, 5]))}>Open all</button>
          <button className="text-graphite-200 underline underline-offset-4 hover:text-foreground" onClick={() => setOpen(new Set())}>Close all</button>
        </span>
      </div>

      {!data ? <Skeleton className="h-[600px]" /> : (
        <div className={cn("flex flex-col gap-4", d.isFetching && "opacity-60 transition-opacity")}>
          <Intro />
          <Standout data={data} rate={rate} />

          <ShowCtx.Provider value={showIn(1)}>
            <DSection n={1} title="Trends, one measure at a time" open={open.has(1)} onToggle={() => toggle(1)}
              preview={trendPreview(data)} explain={<ExplainTrends />}>
              {ctx.isLoading ? <Skeleton className="h-40" /> : <Trends key={groups.size} data={data} rate={rate} groups={groups} />}
              {galleryFor(1)}
            </DSection>
          </ShowCtx.Provider>

          <ShowCtx.Provider value={showIn(2)}>
            <DSection n={2} title="Every measure at once (logistic regression)" open={open.has(2)} onToggle={() => toggle(2)}
              preview={regressionPreview(data)} explain={<ExplainRegression />}>
              {data.regression.available ? (
                <>
                  <Forest effects={data.regression.effects ?? []} rate={rate} r2={data.regression.pseudo_r2} />
                  {data.curves.available && <RegressionCurves data={data} rate={rate} />}
                </>
              ) : <Unavailable why={data.regression.why} />}
              {galleryFor(2)}
            </DSection>
          </ShowCtx.Provider>

          <ShowCtx.Provider value={showIn(3)}>
            <DSection n={3} title="A tree model for curves and combinations" open={open.has(3)} onToggle={() => toggle(3)}
              preview={data.model.available && data.model.auc != null ? `AUC ${data.model.auc.toFixed(2)} on held-out rows` : "not fitted"} explain={<ExplainTree />}>
              {data.model.available ? (
                <>
                  <Importance data={data} rate={rate} />
                  {(data.model.numeric?.length ?? 0) >= 2 && <PairMap data={data} query={query} population={population} cls={cls} rate={rate} pick={pairPick} />}
                </>
              ) : <Unavailable why={data.model.why} />}
              {galleryFor(3)}
            </DSection>
          </ShowCtx.Provider>

          <ShowCtx.Provider value={showIn(4)}>
            <DSection n={4} title="Worst slices, as plain rules" open={open.has(4)} onToggle={() => toggle(4)}
              preview={rulesPreview(data)} explain={<ExplainRules />}>
              {data.rules.available ? <Rules data={data} rate={rate} population={population} cls={cls} /> : <Unavailable why={data.rules.why} />}
              {galleryFor(4)}
            </DSection>
          </ShowCtx.Provider>

          <ShowCtx.Provider value={showIn(5)}>
            <DSection n={5} title="Which measures move together" open={open.has(5)} onToggle={() => toggle(5)}
              preview={`${data.correlation.tangled.filter((t) => Math.abs(t.rho) >= 0.5).length} tangled pairs`} explain={<ExplainCorrelation />}>
              <Correlation data={data} onPair={(a, b) => { setPairPick([a, b]); toggle(3, true); requestAnimationFrame(() => document.getElementById("dr-pair")?.scrollIntoView({ behavior: "smooth", block: "start" })) }} />
              {galleryFor(5)}
            </DSection>
          </ShowCtx.Provider>

          <LeftOut data={data} />
        </div>
      )}
     </GlossaryProvider>
    </HoverLayer>
  )
}

function trendPreview(d: DriversData) {
  const v = (t: Trend) => t.smooth?.verdict ?? t.test?.verdict ?? "none"
  const clear = d.trends.filter((t) => v(t) === "clear").length
  const weak = d.trends.filter((t) => v(t) === "weak").length
  return `${clear} clear · ${weak} weak of ${d.trends.length} measures`
}
function regressionPreview(d: DriversData) {
  if (!d.regression.available) return "not fitted"
  const sig = (d.regression.effects ?? []).filter((e) => e.p_value < 0.05).length
  return `${sig} effects clear of ×1${d.regression.pseudo_r2 != null ? ` · pseudo-R² ${d.regression.pseudo_r2.toFixed(2)}` : ""}`
}
function rulesPreview(d: DriversData) {
  const l = [...(d.rules.leaves ?? [])].sort((a, b) => b.rate - a.rate)[0]
  return l ? `worst slice ${pct(l.rate)} · ${pct(l.share_events)} of all errors` : "no slices"
}

function DSection({ n, title, preview, explain, open, onToggle, children }: {
  n: number; title: string; preview: string; explain: React.ReactNode; open: boolean; onToggle: () => void; children: React.ReactNode
}) {
  return (
    <section aria-label={title} className={cn("rounded-md border bg-graphite-900/40", open ? "border-graphite-700" : "border-graphite-800")}>
      <h2>
        <button onClick={onToggle} aria-expanded={open}
          className="flex w-full items-center gap-4 rounded-md px-4 py-3.5 text-left hover:bg-graphite-900 focus-visible:outline-2 focus-visible:outline-fluoro">
          <span className={cn("num grid size-8 shrink-0 place-items-center rounded-full text-[14px] font-medium", open ? "bg-fluoro text-fluoro-ink" : "bg-graphite-800 text-graphite-200")}>{n}</span>
          <span className="label text-[17px] font-bold uppercase tracking-[0.03em]">{title}</span>
          <span className="ml-auto hidden text-[12.5px] text-muted-foreground md:inline">{preview}</span>
          <ChevronDown className={cn("size-5 shrink-0 text-muted-foreground transition-transform", open && "rotate-180")} aria-hidden />
        </button>
      </h2>
      {open && (
        <div className="flex flex-col gap-4 px-4 pb-4">
          <details open className="rounded-md border border-graphite-800 bg-graphite-950/60 px-4 py-3 text-[13px] leading-relaxed text-graphite-200">
            <summary className="cursor-pointer select-none text-[12.5px] font-medium text-foreground marker:text-muted-foreground">How to read it</summary>
            <div className="mt-2.5">{explain}</div>
          </details>
          {children}
        </div>
      )}
    </section>
  )
}

function Terms({ items }: { items: [string, React.ReactNode][] }) {
  return (
    <dl className="grid grid-cols-1 gap-x-6 gap-y-2 md:grid-cols-[9rem_minmax(0,1fr)]">
      {items.map(([t, d]) => (
        <div key={t} className="contents">
          <dt className="font-semibold text-foreground">{t}</dt>
          <dd className="text-graphite-200">{d}</dd>
        </div>
      ))}
    </dl>
  )
}

function Intro() {
  return (
    <details className="rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3 text-[13px] leading-relaxed text-graphite-200">
      <summary className="cursor-pointer select-none font-medium text-foreground">What this page does</summary>
      <div className="mt-2 flex max-w-[75ch] flex-col gap-2">
        <p>Your eval becomes one table. Each row is a ground-truth box (did the model miss it?) or, under <b className="text-foreground">False alarms</b>, a prediction kept at the eval&apos;s confidence (was it wrong?). Each column is something known about that row: the measured tags (box size, brightness, crowding, pose angles…), the annotator tags, and the class.</p>
        <p>The tag analytics page shows one measure at a time, which looks like noise for two reasons: each row is just 0 or 1, so a trend only appears as an average with a margin of error; and measures are tangled (small boxes sit in crowded frames), so one measure&apos;s chart partly shows another. The five sections below fix that, from simplest to most powerful. Each one says what it is and how to read it.</p>
        <p className="text-muted-foreground">Click any dot, bar, row or cell to see the boxes behind it.</p>
      </div>
    </details>
  )
}

function ExplainTrends() {
  return (
    <div className="flex flex-col gap-3">
      <p>One measure on its own against the error rate. A row is one box (a ground-truth box under Missed boxes, a kept prediction under False alarms), not an image.</p>
      <Terms items={[
        ["Dots", "Rows sorted by the measure, cut into equal-size groups; each dot is one group's error rate. Few-value measures (crowding: 1, 2, 3…) get one dot per value. Click a dot for its boxes."],
        ["Whiskers", "Not a spread: the 95% range for that group's true rate. More rows, shorter whisker. Two dots differ only if their whiskers don't overlap."],
        ["Line and band", "The trend, fitted to every row at once; it smooths the dots rather than joining them. The band is its 95% range."],
        ["Dashed line", "The overall error rate: the “no effect” reference."],
        ["Grey bars", "How many rows sit at each value. Short bars = thin data, so trust the line less there."],
        ["p", "How often chance alone would draw a pattern this strong if the measure had no effect. Smaller = surer. It says whether there is a trend, not how big."],
        ["Swing", "How big: the caption's “31% → 84%”, read across the middle 90% of rows. This is what says whether it matters."],
        ["Clear / weak", "Clear: p < 0.001 and a swing of 3+ points. Weak: p < 0.05 and 1.5+ points."],
      ]} />
      <p className="text-muted-foreground">Alone can mislead: a measure can look important only because it travels with another one; sections 2 and 5 check that. Frame-wide p is optimistic: boxes in one frame fail together, so the real p is larger than shown.</p>
    </div>
  )
}

function ExplainRegression() {
  return (
    <div className="flex flex-col gap-3">
      <p>One model fitted on every column at once, so each effect is shown with all the other measures held fixed: a measure can no longer borrow another&apos;s effect. Each row asks: if only this one thing changes, how do the odds of an error move?</p>
      <Terms items={[
        ["Square", "How many times the odds of an error multiply, others fixed. ×1 = no effect, ×2 = doubled, ×½ = halved. Right of the ×1 line means more errors."],
        ["Whisker", "The 95% range for that multiplier. If it crosses ×1 the effect can't be told from none, and the row is faded."],
        ["Hollow ring", "The same measure fitted alone, nothing else in the model: what section 1 sees."],
        ["Right column", "The same effect as error rates (“38% → 52%”): every box set to the low value, then the high value, keeping its other columns, predictions averaged."],
        ["low / high", "Open the boxes at the measure's low end (bottom quarter) or high end (top quarter); for a category, the reference value or the tested one."],
      ]} />
      <Terms items={[
        ["Dot ≈ ring", "Trust section 1. The measure's own chart was telling the truth."],
        ["Dot near ×1, ring far", "Borrowed. It only looked important because it travels with something else."],
        ["Dot further than ring", "Hidden. Another measure was masking it; it matters more than its chart shows."],
      ]} />
      <p className="text-muted-foreground">Straight lines only: a hill or a cliff from section 1 can read as ×1 here, so the curves below let each measure bend. Tangled measures (section 5) share credit and both get wide whiskers. Pseudo-R² is how much of the errors these columns explain; low is normal.</p>
    </div>
  )
}

function ExplainTree() {
  return (
    <div className="flex flex-col gap-3">
      <p>A tree model learns to predict which rows go wrong: many small yes/no flowcharts (&ldquo;size &lt; 20 px? then brightness &lt; 80?&rdquo;), each one fixing what the earlier ones still got wrong. Unlike section 2 it is free to learn any shape: cliffs, hills, and &ldquo;only bad when both&rdquo;.</p>
      <Terms items={[
        ["AUC", "How well it ranks rows that go wrong above rows that don't, on rows held back from training. 0.5 is a coin flip, 1.0 perfect."],
        ["Importance", "How much worse the held-back predictions get when a measure is shuffled. Read only big gaps; twins share credit."],
        ["Effect curve", "Every real row set to this value, keeping its own other values, run through all the trees and averaged. Steppy because the trees cut at bin edges."],
        ["Grey dots", "The raw rate, nothing held fixed, with 95% whiskers. Click one for its boxes."],
        ["Heatmap", "Two measures set together; hotter = more errors. Model = others held fixed; Raw counts = plain rate per cell. Click a cell for its boxes."],
      ]} />
      <p className="text-muted-foreground">Start with the AUC, then the importance bars, then the curves of the measures at the top of that list. A step without support from section 2&apos;s curve is not a finding.</p>
    </div>
  )
}

function ExplainRules() {
  return (
    <div className="flex flex-col gap-2">
      <p><b className="text-foreground">What it is:</b> one decision tree, at most three questions deep, that splits the rows into the groups whose error rates differ the most. Every split has to be statistically solid (p &lt; 0.001) and every group holds a minimum number of rows, so these are real slices, not carved-up noise.</p>
      <p><b className="text-foreground">How to read it:</b> the worst groups come first. The bar is the group&apos;s error rate with its 95% range, and the tick marks the overall average. Share of all errors is how much of your total problem lives in that group: a bad but tiny slice matters less than a moderately bad big one. Click a row for the slice&apos;s boxes, errors first.</p>
    </div>
  )
}

function ExplainCorrelation() {
  return (
    <div className="flex flex-col gap-2">
      <p><b className="text-foreground">What it is:</b> how strongly each pair of measures rises and falls together (Spearman&apos;s ρ, from −1 to +1; rank-based, so curves count too). The last row and column put each measure against the error itself.</p>
      <p><b className="text-foreground">How to read it:</b> magenta means they rise together and ocean means one rises as the other falls. At |ρ| ≥ 0.5 two measures are tangled: each one&apos;s trend in section 1 partly shows the other, and the regression gives both wider whiskers. Believe sections 2 and 3 over section 1 for those. Click a cell for the boxes that are high on both, or open the pair as a heatmap.</p>
    </div>
  )
}

function Unavailable({ why }: { why?: string }) {
  return <p className="rounded-md border border-dashed border-graphite-700 px-4 py-4 text-[13px] text-muted-foreground">Not fitted for this population{why ? `: ${why}` : "."}</p>
}

/** The headline: how often it goes wrong, how predictable that is, and the sentences that say why. */
function Standout({ data, rate }: { data: DriversData; rate: string }) {
  return (
    <section aria-label="What stands out" className="grid grid-cols-1 gap-3 xl:grid-cols-[18rem_minmax(0,1fr)]">
      <div className="flex flex-col gap-3 rounded-md bg-graphite-900 px-5 py-4">
        <div>
          <div className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Average {rate}</div>
          <div className="num text-[40px] leading-none">{pct(data.baseline)}</div>
          <div className="num mt-1 text-[12px] text-muted-foreground">{data.events.toLocaleString()} of {data.rows.toLocaleString()} {data.population_label}</div>
          <span aria-hidden className="mt-2 block h-2 rounded-full bg-graphite-800"><span className="block h-full rounded-full bg-state-err" style={{ width: pct(data.baseline, 1) }} /></span>
        </div>
        {data.model.available && data.model.auc != null && (
          <div>
            <div className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Predictable from the measures</div>
            <div className="flex items-baseline gap-2"><span className="num text-[26px] leading-none">{data.model.auc.toFixed(2)}</span><span className="text-[12px] text-muted-foreground">AUC on held-out rows</span></div>
            <div className="mt-2">
              <div className="relative h-2 rounded-full bg-gradient-to-r from-graphite-700 to-fluoro">
                <span className="absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-foreground ring-2 ring-graphite-900" style={{ left: `${Math.max(0, (data.model.auc - 0.5) / 0.5) * 100}%` }} />
              </div>
              <div className="num mt-1 flex justify-between text-[10.5px] text-muted-foreground"><span>0.5 coin flip</span><span>1.0 perfect</span></div>
            </div>
          </div>
        )}
      </div>
      <div className="flex flex-col gap-1.5">
        <h2 className="label text-[13px] font-bold uppercase tracking-[0.05em] text-graphite-200">What stands out</h2>
        <ul className="flex flex-col gap-1.5">
          {data.summary.map((s, i) => (
            <li key={i} className="flex items-start gap-3 rounded-md bg-graphite-900 px-4 py-3 text-[13.5px] leading-relaxed [&_b]:font-semibold [&_b]:text-foreground [&_i]:not-italic [&_i]:text-muted-foreground">
              <span className={cn("mt-0.5 grid size-6 shrink-0 place-items-center rounded-full", s.direction === "up" ? "bg-state-err/15 text-state-err" : s.direction === "down" ? "bg-state-ok/15 text-state-ok" : "bg-graphite-800 text-graphite-200")}>
                {s.direction === "down" ? <ArrowDownRight className="size-3.5" /> : <ArrowUpRight className="size-3.5" />}
              </span>
              <span className="text-graphite-200" dangerouslySetInnerHTML={{ __html: safeSummary(s.html) }} />
            </li>
          ))}
        </ul>
      </div>
    </section>
  )
}

type Dot = { x: number; y: number; low?: number; high?: number; n?: number; onClick?: () => void; label?: string }

/** A small SVG rate chart: optional band, line(s), clickable dots with whiskers, baseline, histogram strip. */
function RateChart({ line, line2, band, dots, baseline, log, x_format, height = 160, hist }: {
  line?: { x: number; y: number }[]
  line2?: { x: number; y: number }[]
  band?: { x: number; low: number; high: number }[]
  dots?: Dot[]
  baseline: number; log: boolean; x_format: string; height?: number
  hist?: { edges?: number[]; counts: number[] } | null
}) {
  const hover = useHover()
  const zoom = useSpanZoom()
  const clip = `rate-clip-${useId().replace(/:/g, "")}`
  const W = 520, H = height, L = 38, R = 8, T = 8, B = hist ? 40 : 22
  const xs = [...(line ?? []).map((p) => p.x), ...(dots ?? []).map((p) => p.x), ...(band ?? []).map((p) => p.x)].filter((v) => Number.isFinite(v) && (!log || v > 0))
  if (!xs.length) return <p className="py-6 text-center text-[12px] text-muted-foreground">No numeric spread to draw.</p>
  const tx = (v: number) => (log ? Math.log10(Math.max(v, 1e-9)) : v)
  // Zoom works in the drawn (possibly log) x space.
  const [x0, x1] = zoom.span ?? [tx(Math.min(...xs)), tx(Math.max(...xs))]
  const vis = (x: number) => !zoom.span || (tx(x) >= x0 && tx(x) <= x1)
  const ys = [baseline, ...(line ?? []).filter((p) => vis(p.x)).map((p) => p.y), ...(line2 ?? []).filter((p) => vis(p.x)).map((p) => p.y), ...(dots ?? []).filter((p) => vis(p.x)).map((p) => p.high ?? p.y), ...(band ?? []).filter((p) => vis(p.x)).map((p) => p.high)]
  const lows = [baseline, ...(line ?? []).filter((p) => vis(p.x)).map((p) => p.y), ...(line2 ?? []).filter((p) => vis(p.x)).map((p) => p.y), ...(dots ?? []).filter((p) => vis(p.x)).map((p) => p.low ?? p.y), ...(band ?? []).filter((p) => vis(p.x)).map((p) => p.low)]
  const [yMin, yMax] = (zoom.span && fitY([...ys, ...lows], [0, 1])) || [0, Math.min(1, Math.max(0.05, ...ys) * 1.1)]
  const sx = (v: number) => L + ((tx(v) - x0) / Math.max(1e-9, x1 - x0)) * (W - L - R)
  const sy = (v: number) => T + (1 - (v - yMin) / (yMax - yMin || 1)) * (H - T - B)
  const inv = (px: number) => Math.min(x1, Math.max(x0, x0 + ((px - L) / (W - L - R)) * (x1 - x0)))
  const unTx = (v: number) => (log ? 10 ** v : v)
  const pctTick = (t: number) => `${(t * 100).toFixed(yMax - yMin < 0.06 ? 1 : 0)}%`
  const keep = (x: number) => !log || x > 0
  const path = (pts: { x: number; y: number }[]) => pts.filter((p) => keep(p.x)).map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("")
  const histMax = hist ? Math.max(1, ...hist.counts) : 1
  const bandPts = (band ?? []).filter((p) => keep(p.x))
  return (
    <ZoomFrame zoomed={zoom.span != null} onReset={zoom.reset}>
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full cursor-crosshair" style={{ height: `${H}px` }} role="img"
      onMouseDown={(e) => zoom.down(inv(svgPoint(e).x), e.clientX)}
      onMouseMove={(e) => zoom.dragging && zoom.move(inv(svgPoint(e).x), e.clientX)}
      onMouseUp={zoom.up}
      onClickCapture={(e) => { if (zoom.consumeDrag()) e.stopPropagation() }}
      onMouseLeave={() => { hover.hide(); zoom.cancel() }}>
      <defs><clipPath id={clip}><rect x={L - 6} y={T - 6} width={W - L - R + 12} height={H - T - B + 12} /></clipPath></defs>
      {[yMin, (yMin + yMax) / 2, yMax].map((t) => (
        <g key={t}>
          <line x1={L} x2={W - R} y1={sy(t)} y2={sy(t)} stroke="var(--graphite-800)" />
          <text x={L - 5} y={sy(t) + 3} textAnchor="end" fontSize="10" fill="var(--graphite-400)" fontFamily="JetBrains Mono">{pctTick(t)}</text>
        </g>
      ))}
      {[unTx(x0), unTx(x1)].map((t, i) => (
        <text key={i} x={sx(t)} y={H - (hist ? 2 : 6)} textAnchor={i ? "end" : "start"} fontSize="10" fill="var(--graphite-400)" fontFamily="JetBrains Mono">{fmtX(t, x_format)}</text>
      ))}
      <g clipPath={`url(#${clip})`}>
      <line x1={L} x2={W - R} y1={sy(baseline)} y2={sy(baseline)} stroke="var(--tape)" strokeDasharray="4 4" />
      {bandPts.length > 1 && (
        <path d={`${bandPts.map((p, i) => `${i ? "L" : "M"}${sx(p.x)},${sy(p.high)}`).join("")}${[...bandPts].reverse().map((p) => `L${sx(p.x)},${sy(p.low)}`).join("")}Z`} fill="var(--state-err)" fillOpacity="0.12" />
      )}
      {line2 && line2.length > 1 && <path d={path(line2)} fill="none" stroke="var(--graphite-400)" strokeWidth="1.5" strokeDasharray="5 4" />}
      {line && line.length > 1 && <path d={path(line)} fill="none" stroke="var(--state-err)" strokeWidth="2" strokeLinejoin="round" />}
      {dots?.filter((p) => keep(p.x)).map((p, i) => (
        <g key={i} className={p.onClick ? "cursor-pointer" : undefined} onClick={p.onClick}
          onMouseMove={(e) => hover.show(e, <div><div className="num">{p.label ?? fmtX(p.x, x_format)}</div><div className="num">{pct(p.y, 1)}{p.n != null && <span className="text-muted-foreground"> · n={p.n}</span>}</div>{p.low != null && <div className="num text-muted-foreground">95% {pct(p.low)}–{pct(p.high)}</div>}{p.onClick && <div className="mt-1 text-fluoro">click for the boxes</div>}</div>)}>
          {p.low != null && p.high != null && <line x1={sx(p.x)} x2={sx(p.x)} y1={sy(p.low)} y2={sy(p.high)} stroke="var(--graphite-400)" strokeWidth="1.5" />}
          <circle cx={sx(p.x)} cy={sy(p.y)} r="4.5" fill="var(--foreground)" stroke="var(--graphite-900)" strokeWidth="2" />
          <circle cx={sx(p.x)} cy={sy(p.y)} r="12" fill="transparent" />
        </g>
      ))}
      </g>
      {zoom.drag && <DragBand x1={L + ((zoom.drag[0] - x0) / Math.max(1e-9, x1 - x0)) * (W - L - R)} x2={L + ((zoom.drag[1] - x0) / Math.max(1e-9, x1 - x0)) * (W - L - R)} top={T} bottom={H - B} />}
      {hist && hist.edges && hist.counts.map((c, i) => {
        const a = hist.edges![i], b = hist.edges![i + 1]
        if (a == null || b == null || (log && a <= 0)) return null
        const lo = Math.max(Math.min(...xs), unTx(x0)), hi = Math.min(Math.max(...xs), unTx(x1))
        if (b < lo || a > hi) return null
        const x = sx(Math.max(a, lo)), w = Math.max(1, sx(Math.min(b, hi)) - x - 1)
        const h = (c / histMax) * 14
        return <rect key={i} x={x} y={H - 16 - h} width={w} height={h} fill="var(--graphite-600)" />
      })}
    </svg>
    </ZoomFrame>
  )
}

const VERDICT_ORDER = { clear: 0, weak: 1, none: 2 } as const

const verdictOf = (t: Trend) => t.smooth?.verdict ?? t.test?.verdict ?? "none"

/**
 * The trends grouped the way Tag analytics groups its tags (model input,
 * frame quality, on the person, layout, box visibility, hands…), each group a
 * sub-heading that opens and closes. Groups with clear trends come first and
 * start open; inside a group, clear trends first, then by swing.
 */
function Trends({ data, rate, groups }: { data: DriversData; rate: string; groups: Map<string, string> }) {
  const grouped = useMemo(() => {
    const by = new Map<string, Trend[]>()
    for (const t of data.trends) {
      const g = groups.get(t.key) ?? (t.key.startsWith("auto:") ? "basic measures" : "annotator tags")
      by.set(g, [...(by.get(g) ?? []), t])
    }
    const rank = (ts: Trend[]) => [ts.filter((t) => verdictOf(t) === "clear").length, ts.filter((t) => verdictOf(t) === "weak").length]
    return [...by.entries()]
      .map(([name, ts]) => ({
        name,
        trends: ts.sort((a, b) => (VERDICT_ORDER[verdictOf(a)] - VERDICT_ORDER[verdictOf(b)]) || ((b.smooth?.swing ?? 0) - (a.smooth?.swing ?? 0))),
        clear: rank(ts)[0], weak: rank(ts)[1],
      }))
      .sort((a, b) => (b.clear - a.clear) || (b.weak - a.weak) || a.name.localeCompare(b.name))
  }, [data.trends, groups])
  const [open, setOpen] = useState<Set<string>>(() => new Set(grouped.filter((g) => g.clear > 0).map((g) => g.name)))
  const toggle = (n: string) => setOpen((cur) => { const next = new Set(cur); if (next.has(n)) next.delete(n); else next.add(n); return next })

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-3 text-[12.5px]">
        <span className="text-muted-foreground">{grouped.length} groups</span>
        <button className="text-graphite-200 underline underline-offset-4 hover:text-foreground" onClick={() => setOpen(new Set(grouped.map((g) => g.name)))}>open all groups</button>
        <button className="text-graphite-200 underline underline-offset-4 hover:text-foreground" onClick={() => setOpen(new Set())}>close all</button>
      </div>
      {grouped.map((g) => {
        const isOpen = open.has(g.name)
        return (
          <div key={g.name} className="rounded-md border border-graphite-800">
            <h3>
              <button onClick={() => toggle(g.name)} aria-expanded={isOpen}
                className="flex w-full items-center gap-3 rounded-md px-3.5 py-2.5 text-left hover:bg-graphite-900 focus-visible:outline-2 focus-visible:outline-fluoro">
                <span className="label text-[14.5px] font-bold uppercase tracking-[0.04em]">{g.name}</span>
                <span className="num text-[12px] text-muted-foreground">{g.trends.length} {g.trends.length === 1 ? "measure" : "measures"}</span>
                <span className="ml-auto flex items-center gap-1.5">
                  {g.clear > 0 && <span className="rounded-[3px] bg-state-err/15 px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-[0.04em] text-state-err">{g.clear} clear</span>}
                  {g.weak > 0 && <span className="rounded-[3px] bg-state-warn/15 px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-[0.04em] text-state-warn">{g.weak} weak</span>}
                  {g.clear + g.weak === 0 && <span className="text-[11.5px] text-muted-foreground">no trends</span>}
                  {/* Mini strip: one tick per measure, coloured by verdict, so a closed group still shows its shape. */}
                  <span aria-hidden className="ml-2 hidden gap-0.5 sm:flex">
                    {g.trends.map((t) => <span key={t.key} className={cn("h-3 w-1.5 rounded-[1px]", verdictOf(t) === "clear" ? "bg-state-err" : verdictOf(t) === "weak" ? "bg-state-warn" : "bg-graphite-700")} />)}
                  </span>
                  <ChevronDown className={cn("ml-2 size-4 text-muted-foreground transition-transform", isOpen && "rotate-180")} aria-hidden />
                </span>
              </button>
            </h3>
            {isOpen && (
              <div className="grid grid-cols-1 gap-3 px-3 pb-3 lg:grid-cols-2 2xl:grid-cols-3">
                {g.trends.map((t) => <TrendCard key={t.key} t={t} rate={rate} glossary={data.glossary[t.label]} />)}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

function Verdict({ v }: { v: "clear" | "weak" | "none" }) {
  return (
    <span className={cn("shrink-0 rounded-[3px] px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-[0.04em]",
      v === "clear" ? "bg-state-err/15 text-state-err" : v === "weak" ? "bg-state-warn/15 text-state-warn" : "bg-graphite-800 text-muted-foreground")}>
      {v === "none" ? "no trend" : `${v} trend`}
    </span>
  )
}

function TrendCard({ t, rate }: { t: Trend; rate: string; glossary?: string }) {
  const show = useShow()
  const verdict = t.smooth?.verdict ?? t.test?.verdict ?? "none"
  const numeric = t.bins.every((b) => typeof b.x === "number")
  return (
    <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
      <figcaption className="mb-1 flex items-start gap-2 px-1">
        <span className="min-w-0">
          <span className="label block truncate text-[13px] font-bold uppercase tracking-[0.04em]"><Term term={t.label} /></span>
          <span className="block truncate text-[11.5px] text-muted-foreground" title={t.unit}>{t.scope} · {t.unit}</span>
        </span>
        <span className="ml-auto"><Verdict v={verdict} /></span>
      </figcaption>
      {numeric ? (
        <RateChart
          log={t.log} x_format={t.x_format} baseline={t.baseline} hist={t.histogram}
          band={t.smooth ? t.smooth.x.map((x, i) => ({ x, low: t.smooth!.low[i], high: t.smooth!.high[i] })) : undefined}
          line={t.smooth ? t.smooth.x.map((x, i) => ({ x, y: t.smooth!.rate[i] })) : undefined}
          dots={t.bins.map((b, i) => {
            const lo = b.lo ?? (b.x as number), hi = b.hi ?? (b.x as number)
            const label = b.lo != null && b.hi != null ? `${fmtX(b.lo, t.x_format)}–${fmtX(b.hi, t.x_format)}` : fmtX(b.x as number, t.x_format)
            return {
              x: b.x as number, y: b.rate, low: b.low, high: b.high, n: b.n, label,
              onClick: () => show(`${t.label} ${label} · ${pct(b.rate)} ${rate}`, [{ feature: t.key, lo, hi, closed: i === t.bins.length - 1 || b.lo == null }]),
            }
          })}
        />
      ) : (
        <ul className="flex flex-col gap-1 py-2">
          {t.bins.map((b) => (
            <li key={String(b.x)}>
              <button onClick={() => show(`${t.label} = ${b.x} · ${pct(b.rate)} ${rate}`, [{ feature: t.key, level: String(b.x) }])}
                className="grid w-full grid-cols-[minmax(0,7rem)_minmax(0,1fr)_3rem] items-center gap-2 rounded-sm px-1 py-0.5 text-left text-[12px] hover:bg-graphite-850">
                <span className="truncate">{String(b.x)}</span>
                <span className="relative h-3 rounded-[2px] bg-graphite-850"><span className="absolute inset-y-0 left-0 rounded-r-[3px]" style={{ width: pct(b.rate, 1), background: heat(b.rate) }} /><span className="absolute -inset-y-0.5 w-0.5 bg-tape" style={{ left: pct(t.baseline, 1) }} /></span>
                <span className="num text-right">{pct(b.rate)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {t.smooth && verdict !== "none" && (
        <p className="px-1 text-[11.5px] text-muted-foreground">
          from <span className="num text-graphite-200">{fmtX(t.smooth.from_x, t.x_format)}</span> to <span className="num text-graphite-200">{fmtX(t.smooth.to_x, t.x_format)}</span>: <span className="num text-graphite-200">{pct(t.smooth.start)} → {pct(t.smooth.end)}</span> · p <span className="num">{t.smooth.p_value < 0.001 ? "<0.001" : t.smooth.p_value.toFixed(3)}</span>
        </p>
      )}
    </figure>
  )
}

/** The conditions for an effect's low and high end: bottom/top quarter, or reference/tested category. */
function effectEnds(e: Effect): { low: Cond[]; high: Cond[]; lowLabel: string; highLabel: string } {
  if (e.level) return { low: [{ feature: e.feature, level: e.from }], high: [{ feature: e.feature, level: e.to }], lowLabel: `= ${e.from}`, highLabel: `= ${e.to}` }
  if (e.missing) return { low: [{ feature: e.feature, q_lo: 0 }], high: [{ feature: e.feature, missing: true }], lowLabel: "measured", highLabel: e.missing_label ?? "not measured" }
  return { low: [{ feature: e.feature, q_hi: 0.25 }], high: [{ feature: e.feature, q_lo: 0.75 }], lowLabel: "in its bottom quarter", highLabel: "in its top quarter" }
}

/** Logistic regression as a forest plot: odds ratios on a log axis, the "alone" estimate hollow behind. */
function Forest({ effects, rate, r2 }: { effects: Effect[]; rate: string; r2?: number }) {
  const hover = useHover()
  const show = useShow()
  const [all, setAll] = useState(false)
  const sorted = [...effects].sort((a, b) => Math.abs(Math.log(b.odds_ratio)) - Math.abs(Math.log(a.odds_ratio)))
  const rows = all ? sorted : sorted.slice(0, 18)
  const lo = Math.log10(0.05), hi = Math.log10(20)
  const x = (v: number) => `${((Math.log10(Math.min(20, Math.max(0.05, v))) - lo) / (hi - lo)) * 100}%`
  return (
    <div className="rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3" onMouseLeave={hover.hide}>
      <div className="num ml-[15rem] mr-[13rem] flex justify-between pb-1 text-[10.5px] text-muted-foreground">
        <span>0.05×</span><span>0.2×</span><span>1×</span><span>5×</span><span>20×</span>
      </div>
      <ul>
        {rows.map((e) => {
          const up = e.odds_ratio > 1
          const sig = e.p_value < 0.05
          const ends = effectEnds(e)
          const name = `${e.label}${e.level ? ` = ${e.level}` : e.missing ? " not measured" : ""}`
          return (
            <li key={e.feature + (e.level ?? "") + (e.missing ? "m" : "")} className="grid grid-cols-[15rem_minmax(0,1fr)_7rem_6rem] items-center border-t border-graphite-850 py-1.5 first:border-0">
              <span className="truncate pr-3 text-[12.5px]">
                <Term term={e.label} />{e.level && <span className="text-muted-foreground"> = {e.level}</span>}{e.missing && <span className="text-muted-foreground"> not measured</span>}
                {e.confounded && <span className="ml-1 text-state-warn" title="Looks different alone">⚠</span>}
              </span>
              <span className="relative h-5"
                onMouseMove={(ev) => hover.show(ev, (
                  <div>
                    <div className="font-medium">{name}</div>
                    <div className="num text-muted-foreground">{e.from} → {e.to}</div>
                    <div className="num mt-1">{rate} {pct(e.rate_from)} → {pct(e.rate_to)}</div>
                    <div className="num">odds ×{e.odds_ratio.toFixed(2)} <span className="text-muted-foreground">(95% {e.low.toFixed(2)}–{e.high.toFixed(2)}, p {e.p_value.toFixed(3)})</span></div>
                    {e.alone && <div className="num text-muted-foreground">alone ×{e.alone.odds_ratio.toFixed(2)}</div>}
                  </div>
                ))}>
                <span aria-hidden className="absolute inset-y-0 w-px bg-tape/70" style={{ left: x(1) }} />
                {e.alone && <span aria-hidden className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-graphite-400" style={{ left: x(e.alone.odds_ratio) }} />}
                <span aria-hidden className="absolute top-1/2 h-0.5 -translate-y-1/2" style={{ left: x(e.low), width: `calc(${x(e.high)} - ${x(e.low)})`, background: up ? "var(--state-err)" : "var(--state-ok)", opacity: sig ? 1 : 0.4 }} />
                <span aria-hidden className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-[2px] ring-2 ring-graphite-900" style={{ left: x(e.odds_ratio), background: up ? "var(--state-err)" : "var(--state-ok)", opacity: sig ? 1 : 0.45 }} />
              </span>
              <span className="num pl-3 text-right text-[11.5px] text-muted-foreground">{pct(e.rate_from)} → <span className={up ? "text-state-err" : "text-state-ok"}>{pct(e.rate_to)}</span></span>
              <span className="flex justify-end gap-1">
                <button onClick={() => show(`${e.label} ${ends.lowLabel}`, ends.low)} className="rounded-[3px] bg-graphite-800 px-1.5 py-0.5 text-[11px] hover:bg-graphite-700" title={`Boxes with ${e.label} ${ends.lowLabel}`}>low</button>
                <button onClick={() => show(`${e.label} ${ends.highLabel}`, ends.high)} className="rounded-[3px] bg-graphite-800 px-1.5 py-0.5 text-[11px] hover:bg-graphite-700" title={`Boxes with ${e.label} ${ends.highLabel}`}>high</button>
              </span>
            </li>
          )
        })}
      </ul>
      <div className="mt-2 flex flex-wrap items-center gap-3">
        {sorted.length > 18 && <Button variant="outline" size="sm" onClick={() => setAll((v) => !v)}>{all ? "Show the strongest 18" : `Show all ${sorted.length} rows`}</Button>}
        {r2 != null && <span className="text-[11.5px] text-muted-foreground">pseudo-R² <span className="num text-graphite-200">{r2.toFixed(2)}</span></span>}
        <span className="text-[11.5px] text-muted-foreground">⚠ looks different alone · low / high open the boxes at each end</span>
      </div>
    </div>
  )
}

/** The same regression, each measure free to bend; the straight model dashed for comparison. */
function RegressionCurves({ data, rate }: { data: DriversData; rate: string }) {
  const show = useShow()
  const [all, setAll] = useState(false)
  type C = { key: string; label: string; scope: string; unit: string; log: boolean; x_format: string; x: number[]; rate: number[]; low: number[]; high: number[]; straight: number[] | unknown; bins?: { x: number; lo: number; hi: number; n: number; rate: number; low: number; high: number }[]; verdict: "clear" | "weak" | "none"; swing: number; from_x: number; to_x: number; start: number; end: number; p_value: number; p_curved?: number }
  const curves = ([...(data.curves as unknown as { curves?: C[] }).curves ?? []]).sort((a, b) => (VERDICT_ORDER[a.verdict] - VERDICT_ORDER[b.verdict]) || (b.swing - a.swing))
  const shown = all ? curves : curves.slice(0, 6)
  const baseline = (data.curves as unknown as { baseline?: number }).baseline ?? data.baseline
  return (
    <div>
      <h3 className="label mb-1 text-[14px] font-bold uppercase tracking-[0.04em]">Curves, every measure at once</h3>
      <p className="mb-3 max-w-[80ch] text-[12.5px] text-muted-foreground">The same model, but each measure may bend instead of being one straight slope, so a hill or a plateau survives being adjusted for everything else. Each curve is &ldquo;everyone set to this value&rdquo;. Dashed grey: the straight model above. Dots: the raw rate, nothing held fixed; click one for its boxes.</p>
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2 2xl:grid-cols-3">
        {shown.map((c) => (
          <figure key={c.key} className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
            <figcaption className="mb-1 flex items-start gap-2 px-1">
              <span className="min-w-0">
                <span className="label block truncate text-[13px] font-bold uppercase tracking-[0.04em]"><Term term={c.label} /></span>
                <span className="block truncate text-[11.5px] text-muted-foreground">{c.scope} · {c.unit}</span>
              </span>
              <span className="ml-auto"><Verdict v={c.verdict} /></span>
            </figcaption>
            <RateChart
              log={c.log} x_format={c.x_format} baseline={baseline}
              band={c.x.map((x, i) => ({ x, low: c.low[i], high: c.high[i] }))}
              line={c.x.map((x, i) => ({ x, y: c.rate[i] }))}
              line2={Array.isArray(c.straight) ? c.x.map((x, i) => ({ x, y: (c.straight as number[])[i] })) : undefined}
              dots={(c.bins ?? []).map((b, i, arr) => ({
                x: b.x, y: b.rate, low: b.low, high: b.high, n: b.n, label: `${fmtX(b.lo, c.x_format)}–${fmtX(b.hi, c.x_format)}`,
                onClick: () => show(`${c.label} ${fmtX(b.lo, c.x_format)}–${fmtX(b.hi, c.x_format)} · ${pct(b.rate)} ${rate}`, [{ feature: c.key, lo: b.lo, hi: b.hi, closed: i === arr.length - 1 }]),
              }))}
            />
            <p className="px-1 text-[11.5px] text-muted-foreground">{fmtX(c.from_x, c.x_format)} → {fmtX(c.to_x, c.x_format)}: <span className="num text-graphite-200">{pct(c.start)} → {pct(c.end)}</span> · p <span className="num">{c.p_value < 0.001 ? "<0.001" : c.p_value.toFixed(3)}</span>{c.p_curved != null && <> · bends p <span className="num">{c.p_curved < 0.001 ? "<0.001" : c.p_curved.toFixed(3)}</span></>}</p>
          </figure>
        ))}
      </div>
      {curves.length > 6 && <Button variant="outline" size="sm" className="mt-3" onClick={() => setAll((v) => !v)}>{all ? "Show the first 6" : `Show all ${curves.length} curves`}</Button>}
    </div>
  )
}

/** What the tree model leans on most, and what each of those does to the error rate. */
function Importance({ data, rate }: { data: DriversData; rate: string }) {
  const imp = (data.model.importance ?? []).slice(0, 12)
  const max = Math.max(...imp.map((i) => i.drop), 0.0001)
  const curves = new Map((data.model.curves ?? []).map((c) => [c.feature, c]))
  const [pick, setPick] = useState(imp[0]?.feature)
  const curve = pick ? curves.get(pick) : undefined
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-x-8 gap-y-2 rounded-md bg-graphite-900 px-4 py-3 text-[12.5px]">
        {[["AUC on held-out rows", data.model.auc?.toFixed(2)], ["rows", data.model.rows?.toLocaleString()], ["held back", data.model.holdout?.toLocaleString()]].map(([l, v]) => (
          <span key={l as string}><span className="text-muted-foreground">{l}</span> <span className="num text-[15px] text-foreground">{v ?? "—"}</span></span>
        ))}
      </div>
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <div className="rounded-md border border-graphite-800 bg-graphite-900 p-2">
          <h3 className="label px-2 pb-1.5 pt-1 text-[13px] font-bold uppercase tracking-[0.04em]">Importance</h3>
          <ul className="flex flex-col gap-1">
            {imp.map((i) => (
              <li key={i.feature}>
                <button onClick={() => setPick(i.feature)} aria-pressed={pick === i.feature} disabled={!curves.has(i.feature)}
                  className={cn("grid w-full grid-cols-[minmax(0,11rem)_minmax(0,1fr)_3.5rem] items-center gap-3 rounded-[4px] px-2 py-1.5 text-left text-[13px] disabled:opacity-60",
                    pick === i.feature ? "band-v bg-graphite-850 pl-3" : "hover:bg-graphite-850")}>
                  <span className="truncate"><Term term={i.label} focusable={false} /></span>
                  <span aria-hidden className="h-3 rounded-r-[3px] bg-chart-1" style={{ width: `${(i.drop / max) * 100}%` }} />
                  <span className="num text-right text-[11.5px] text-muted-foreground">{i.drop.toFixed(3)}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
        <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-4 pb-3 pt-3">
          <figcaption className="mb-1 flex items-baseline gap-3">
            <span className="label text-[13px] font-bold uppercase tracking-[0.04em]">Effect curve · {curve ? <Term term={curve.label} /> : "—"}</span>
            <span className="text-[12px] text-muted-foreground">{rate}, others held fixed</span>
          </figcaption>
          {curve && <EffectChart curve={curve} baseline={data.baseline} rate={rate} />}
          <p className="mt-1 text-[11.5px] text-muted-foreground">Line: the tree model, every other measure kept at each row&apos;s own value. Dots: observed per bin; click one for its boxes. Dashed: the average.</p>
        </figure>
      </div>
    </div>
  )
}

function EffectChart({ curve, baseline, rate }: { curve: ModelCurve; baseline: number; rate: string }) {
  const show = useShow()
  if (curve.kind === "categorical") {
    const max = Math.max(baseline * 1.5, ...curve.bars.map((b) => Math.max(b.rate, b.observed)))
    return (
      <ul className="flex flex-col gap-1.5 py-2">
        {curve.bars.map((b) => (
          <li key={b.level}>
            <button onClick={() => show(`${curve.label} = ${b.level}`, [{ feature: curve.feature, level: b.level }])}
              className="grid w-full grid-cols-[minmax(0,8rem)_minmax(0,1fr)_3.5rem] items-center gap-3 rounded-sm px-1 py-0.5 text-left text-[12.5px] hover:bg-graphite-850">
              <span className="truncate">{b.level}</span>
              <span className="relative h-3.5 rounded-[2px] bg-graphite-850">
                <span className="absolute inset-y-0 left-0 rounded-r-[3px]" style={{ width: `${(b.rate / max) * 100}%`, background: heat(b.rate, max) }} />
                <span aria-hidden className="absolute -inset-y-0.5 w-0.5 bg-graphite-400" style={{ left: `${(b.observed / max) * 100}%` }} title="raw rate" />
                <span aria-hidden className="absolute -inset-y-0.5 w-0.5 bg-tape" style={{ left: `${(baseline / max) * 100}%` }} />
              </span>
              <span className="num text-right">{pct(b.rate)}</span>
            </button>
          </li>
        ))}
      </ul>
    )
  }
  const ranges = midRanges(curve.observed.map((o) => o.x))
  return (
    <RateChart
      log={curve.log} x_format={curve.x_format} baseline={baseline} height={220}
      line={curve.x.map((x, i) => ({ x, y: curve.rate[i] }))}
      dots={curve.observed.map((o, i) => {
        const r = ranges[i]
        const label = r.lo == null ? `< ${fmtX(r.hi ?? o.x, curve.x_format)}` : r.hi == null ? `≥ ${fmtX(r.lo, curve.x_format)}` : `${fmtX(r.lo, curve.x_format)}–${fmtX(r.hi, curve.x_format)}`
        return { x: o.x, y: o.rate, low: o.low, high: o.high, n: o.n, label, onClick: () => show(`${curve.label} ${label} · ${pct(o.rate)} ${rate}`, [{ feature: curve.feature, lo: r.lo, hi: r.hi }]) }
      })}
    />
  )
}

/** Worst slices as plain rules: how bad each is against the average, and how much of all the errors it holds. */
function Rules({ data, rate, population, cls }: { data: DriversData; rate: string; population: string; cls: string }) {
  const show = useShow()
  const leaves = (data.rules.leaves ?? []).map((l, i) => ({ ...l, i })).sort((a, b) => b.rate - a.rate)
  const max = Math.max(...leaves.map((l) => l.high), data.baseline * 1.5)
  return (
    <div className="rounded-md border border-graphite-800 bg-graphite-900">
      <div className="grid grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_7rem_6rem_4.5rem] gap-3 border-b border-graphite-800 px-4 py-2 text-[11.5px] text-muted-foreground">
        <span>rule</span><span>{rate} · <span className="text-tape">tick</span> = average</span><span>share of all errors</span><span className="text-right">rows · lift</span><span />
      </div>
      <ul>
        {leaves.map((l) => (
          <li key={l.i}>
            <button onClick={() => show(l.conditions.join(" and "), null, { rule: String(l.i), population, class: cls })}
              className="grid w-full grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_7rem_6rem_4.5rem] items-center gap-3 border-b border-graphite-850 px-4 py-2.5 text-left last:border-0 hover:bg-graphite-850">
              <span className="flex flex-wrap gap-1">
                {l.conditions.map((c) => <span key={c} className="num rounded-[3px] bg-graphite-800 px-1.5 py-0.5 text-[11.5px]"><TermText text={c} focusable={false} /></span>)}
              </span>
              <span className="flex items-center gap-2">
                <span className="relative h-5 flex-1">
                  <span className="absolute inset-y-1 left-0 rounded-r-[3px]" style={{ width: `${(l.rate / max) * 100}%`, background: heat(l.rate, max) }} />
                  <span aria-hidden className="absolute top-1/2 h-px bg-foreground/70" style={{ left: `${(l.low / max) * 100}%`, width: `${((l.high - l.low) / max) * 100}%` }} />
                  <span aria-hidden className="absolute -inset-y-0.5 w-0.5 bg-tape" style={{ left: `${(data.baseline / max) * 100}%` }} />
                </span>
                <span className="num w-9 shrink-0 text-right text-[12px]">{pct(l.rate)}</span>
              </span>
              <span className="flex items-center gap-2">
                <span aria-hidden className="h-2 flex-1 rounded-full bg-graphite-800"><span className="block h-full rounded-full bg-state-err" style={{ width: pct(l.share_events, 1) }} /></span>
                <span className="num w-9 text-right text-[11.5px]">{pct(l.share_events)}</span>
              </span>
              <span className="num text-right text-[11.5px] text-muted-foreground">{l.n} · <span className={l.lift > 1 ? "text-state-err" : "text-state-ok"}>{l.lift.toFixed(1)}×</span></span>
              <span className="flex items-center justify-end gap-1 text-[12px] text-graphite-200"><Images className="size-3.5" /> boxes</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}

function PairMap({ data, query, population, cls, rate, pick }: { data: DriversData; query: string; population: string; cls: string; rate: string; pick: [string, string] | null }) {
  const hover = useHover()
  const show = useShow()
  const numeric = data.model.numeric ?? []
  const [a, setA] = useState(data.model.default_pair?.[0] ?? numeric[0]?.key)
  const [b, setB] = useState(data.model.default_pair?.[1] ?? numeric[1]?.key)
  useEffect(() => {
    if (!pick) return
    const keys = new Set(numeric.map((n) => n.key))
    if (keys.has(pick[0])) setA(pick[0])
    if (keys.has(pick[1])) setB(pick[1])
  }, [pick]) // eslint-disable-line react-hooks/exhaustive-deps
  const [view, setView] = useState<"model" | "observed">("model")
  const isDefault = data.pair && data.pair.x.key === a && data.pair.y.key === b
  const pair = useQuery({
    queryKey: ["drivers-pair", query, population, cls, a, b],
    queryFn: () => driversData<Pair>(query, { mode: "pair", a, b, population, class: cls }),
    enabled: !!a && !!b && a !== b && !isDefault,
    initialData: isDefault ? data.pair : undefined,
  })
  const p = pair.data
  const sel = "h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]"
  const grid = p ? (view === "model" ? p.model.map((r) => r.map((v) => ({ rate: v, n: null as number | null }))) : p.observed.cells.map((r) => r.map((c) => ({ rate: c.rate, n: c.n })))) : []
  const max = Math.max(0.01, ...grid.flat().map((c) => c.rate ?? 0))
  const xRanges = p ? (view === "model" ? midRanges(p.x.values) : p.observed.x_labels.map(parseRange)) : []
  const yRanges = p ? (view === "model" ? midRanges(p.y.values) : p.observed.y_labels.map(parseRange)) : []
  const yl = p ? (view === "model" ? p.y.values.map((v) => fmtX(v, p.y.x_format)) : p.observed.y_labels) : []
  const xl = p ? (view === "model" ? p.x.values.map((v) => fmtX(v, p.x.x_format)) : p.observed.x_labels) : []
  return (
    <div id="dr-pair" className="scroll-mt-28">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h3 className="label text-[14px] font-bold uppercase tracking-[0.04em]">Two measures together</h3>
        <span className="ml-auto flex flex-wrap items-center gap-2 text-[12.5px]">
          <span className="text-muted-foreground">across</span>
          <select className={sel} value={a} onChange={(e) => setA(e.target.value)}>{numeric.map((n) => <option key={n.key} value={n.key}>{n.label}</option>)}</select>
          <span className="text-muted-foreground">down</span>
          <select className={sel} value={b} onChange={(e) => setB(e.target.value)}>{numeric.map((n) => <option key={n.key} value={n.key}>{n.label}</option>)}</select>
          <span className="flex rounded-[3px] bg-graphite-850 p-0.5">
            {(["model", "observed"] as const).map((k) => (
              <button key={k} onClick={() => setView(k)} aria-pressed={view === k} className={cn("rounded-[2px] px-2 py-0.5", view === k ? "bg-graphite-700" : "text-muted-foreground")}>{k === "model" ? "Model (others fixed)" : "Raw counts"}</button>
            ))}
          </span>
        </span>
      </div>
      <div className="rounded-md border border-graphite-800 bg-graphite-900 p-3" onMouseLeave={hover.hide}>
        {a === b ? <p className="text-[12.5px] text-muted-foreground">Pick two different measures.</p> : !p ? <Skeleton className="h-64" /> : (
          <ScrollFade>
            <table className="w-full border-separate border-spacing-[2px] text-[11px]">
              <tbody>
                {[...grid].reverse().map((row, ri) => {
                  const yi = grid.length - 1 - ri
                  return (
                    <tr key={yi}>
                      <th scope="row" className="num whitespace-nowrap pr-2 text-right font-normal text-muted-foreground">{yl[yi]}</th>
                      {row.map((c, xi) => (
                        <td key={xi} className="p-0">
                          <button
                            onClick={() => show(`${p.x.label} ${xl[xi]} × ${p.y.label} ${yl[yi]}`, [
                              { feature: p.x.key, lo: xRanges[xi]?.lo, hi: xRanges[xi]?.hi, closed: xi === row.length - 1 },
                              { feature: p.y.key, lo: yRanges[yi]?.lo, hi: yRanges[yi]?.hi, closed: yi === grid.length - 1 },
                            ])}
                            onMouseMove={(e) => hover.show(e, <div><div className="num">{p.x.label} {xl[xi]}</div><div className="num">{p.y.label} {yl[yi]}</div><div className="num">{pct(c.rate, 1)}{c.n != null && <span className="text-muted-foreground"> · n={c.n}</span>}</div><div className="mt-1 text-fluoro">click for the boxes</div></div>)}
                            className={cn("block h-7 w-full min-w-10 rounded-[3px] hover:outline-2 hover:outline-fluoro focus-visible:outline-2 focus-visible:outline-fluoro", view === "observed" && c.n != null && c.n < 30 && "opacity-50")}
                            style={{ background: heat(c.rate, max) }}
                            aria-label={`${p.x.label} ${xl[xi]}, ${p.y.label} ${yl[yi]}: ${pct(c.rate)}`} />
                        </td>
                      ))}
                    </tr>
                  )
                })}
                <tr><th />{xl.map((l, i) => <th key={i} className="num px-0.5 pt-1 text-center font-normal text-muted-foreground">{view === "observed" || i % Math.ceil(xl.length / 8) === 0 ? l : ""}</th>)}</tr>
              </tbody>
            </table>
            <p className="mt-2 text-[11.5px] text-muted-foreground">Across: <Term term={p.x.label} />. Down: <Term term={p.y.label} /> (low at the bottom). Hotter = higher {rate}; the average is {pct(data.baseline)}.{view === "observed" && " Faded cells hold fewer than 30 rows."} Click any cell for its boxes.</p>
          </ScrollFade>
        )}
      </div>
    </div>
  )
}

function Correlation({ data, onPair }: { data: DriversData; onPair: (a: string, b: string) => void }) {
  const hover = useHover()
  const show = useShow()
  const c = data.correlation
  if (!c.labels.length) return null
  const keyOf = new Map(c.labels.map((l, i) => [l, c.keys[i]]))
  const numericKeys = new Set((data.model.numeric ?? []).map((n) => n.key))
  const open = (i: number, j: number) => {
    const ka = c.keys[i], kb = c.keys[j]
    if (ka === "__outcome__" || kb === "__outcome__") {
      const k = ka === "__outcome__" ? kb : ka, lbl = ka === "__outcome__" ? c.labels[j] : c.labels[i]
      if (k !== "__outcome__") show(`${lbl} in its top quarter`, [{ feature: k, q_lo: 0.75 }])
      return
    }
    if (i === j) return
    show(`High on both: ${c.labels[i]} and ${c.labels[j]} (top quarter of each)`, [{ feature: ka, q_lo: 0.75 }, { feature: kb, q_lo: 0.75 }])
  }
  return (
    <div className="grid grid-cols-1 gap-3 xl:grid-cols-[minmax(0,1fr)_22rem]">
      <div className="rounded-md border border-graphite-800 bg-graphite-900 p-3" onMouseLeave={hover.hide}>
        <ScrollFade>
          <div className="grid gap-px" style={{ gridTemplateColumns: `10rem repeat(${c.labels.length}, minmax(10px, 1fr))` }}>
            {c.rho.map((row, i) => (
              <div key={i} className="contents">
                <span className={cn("truncate pr-2 text-right text-[10.5px] leading-[12px]", c.keys[i] === "__outcome__" ? "font-semibold text-state-err" : "text-muted-foreground")}>{c.keys[i] === "__outcome__" ? c.labels[i] : <Term term={c.labels[i]} />}</span>
                {row.map((r, j) => (
                  <button key={j} onClick={() => open(i, j)} aria-label={`${c.labels[i]} × ${c.labels[j]}: ${r?.toFixed(2)}`}
                    className="aspect-square min-h-[10px] hover:outline-2 hover:outline-fluoro" style={{ background: i === j ? "var(--graphite-700)" : div(r) }}
                    onMouseMove={(e) => hover.show(e, <div><div>{c.labels[i]} × {c.labels[j]}</div><div className="num">ρ {r == null ? "—" : r.toFixed(2)} <span className="text-muted-foreground">n={c.n[i]?.[j]}</span></div>{i !== j && <div className="mt-1 text-fluoro">click for the boxes high on both</div>}</div>)} />
                ))}
              </div>
            ))}
          </div>
        </ScrollFade>
        <div className="mt-2 flex items-center gap-2 text-[11px] text-muted-foreground">
          <span className="num">−1</span>
          <span aria-hidden className="h-2 w-32 rounded-full" style={{ background: `linear-gradient(90deg, ${div(-1)}, ${div(0)}, ${div(1)})` }} />
          <span className="num">+1</span>
          <span className="ml-2">the last row and column are the error itself</span>
        </div>
      </div>
      <div className="rounded-md border border-graphite-800 bg-graphite-900 p-3">
        <h3 className="label mb-2 text-[12.5px] font-bold uppercase tracking-[0.05em]">Most tangled</h3>
        <ul className="flex flex-col gap-1">
          {c.tangled.slice(0, 12).map((t) => {
            const ka = keyOf.get(t.a), kb = keyOf.get(t.b)
            return (
              <li key={t.a + t.b} className="grid grid-cols-[minmax(0,1fr)_3rem_auto] items-center gap-2 text-[12px]">
                <button onClick={() => ka && kb && show(`High on both: ${t.a} and ${t.b} (top quarter of each)`, [{ feature: ka, q_lo: 0.75 }, { feature: kb, q_lo: 0.75 }])}
                  className="truncate rounded-sm px-1 py-0.5 text-left hover:bg-graphite-850" title={`${t.a} × ${t.b}: boxes high on both`}>
                  <Term term={t.a} focusable={false} /> <span className="text-muted-foreground">×</span> <Term term={t.b} focusable={false} />
                </button>
                <span className="num rounded-[3px] px-1 text-center" style={{ background: div(t.rho) }}>{t.rho.toFixed(2)}</span>
                {ka && kb && numericKeys.has(ka) && numericKeys.has(kb)
                  ? <button onClick={() => onPair(ka, kb)} className="text-[11px] text-graphite-200 underline underline-offset-2 hover:text-foreground">heatmap</button>
                  : <span />}
              </li>
            )
          })}
        </ul>
      </div>
    </div>
  )
}

function LeftOut({ data }: { data: DriversData }) {
  const items = [...data.notes.map((n) => ({ label: "", why: n })), ...data.skipped, ...(data.regression.left_out ?? []), ...(data.model.left_out ?? [])]
  if (!items.length) return null
  return (
    <details className="rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3 text-[12.5px]">
      <summary className="cursor-pointer text-graphite-200">Left out ({items.length})</summary>
      <ul className="mt-2 flex flex-col gap-1 text-muted-foreground">
        {items.map((x, i) => <li key={i}>{x.label && <span className="text-graphite-200">{x.label}: </span>}{x.why}</li>)}
      </ul>
    </details>
  )
}
