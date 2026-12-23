import { useEffect, useMemo, useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, ChevronLeft, ChevronRight, Crosshair, DatabaseZap, RefreshCw, RotateCcw, X } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { toastMessages } from "../reports/rpApi"
import { Dash, Note, PANEL, Pill, Section, ShareBar, Strip } from "../reports/rpUi"
import type { Bucket, Frame, Job, Migration, RunReport, RunSummary, Scoring, Slice } from "./synthApi"
import { BUCKET_LABEL, exportPreview, imageUrl } from "./synthApi"

const RUNS = "/synthetic/synthgen.synthrun"
const POLL_MS = 4000
const PAGE = 60

type View = "all" | Bucket | "rejected" | "not_migrated"
type SliceFilter = { slice: string; row: string; label: string } | null

const pct = (v: number | null | undefined, d = 0) => (v == null ? <Dash /> : <>{v.toFixed(d)}<span className="text-muted-foreground">%</span></>)
const date = (iso: string | null) => (iso ? new Date(iso).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "")
const minutes = (s: unknown) => (typeof s === "number" ? `${(s / 60).toFixed(1)} min` : null)

const BUCKET_TONE: Record<Bucket, string> = {
  missed: "text-state-err border-state-err/50",
  low: "text-state-warn border-state-warn/60",
  known: "text-graphite-400 border-graphite-700",
  failed: "text-graphite-400 border-graphite-700",
  unscored: "text-graphite-200 border-graphite-600",
}

/**
 * One synthetic run from the generation box: how the detector did on it (missed,
 * found below the "known" score, already known), where the misses sit (every
 * attribute, gun size and metric of the manifest as a slice), how it compares
 * with earlier runs, every frame, and moving the frames into a dataset here.
 */
export function SynthRun() {
  const { pk = "" } = useParams()
  const qc = useQueryClient()
  const key = ["synth-run", pk]
  const q = useQuery({ queryKey: key, queryFn: () => api.get<RunReport>(`/api/synth/runs/${pk}`) })
  const r = q.data
  const running = r?.migrations.some((m) => m.status === "queued" || m.status === "running")
    || r?.jobs.some((j) => j.status === "queued" || j.status === "running")
  useEffect(() => {
    if (!running) return
    const t = setInterval(() => qc.invalidateQueries({ queryKey: key }), POLL_MS)
    return () => clearInterval(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, pk])

  const act = useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<RunReport>(`/api/synth/runs/${pk}`, body),
    onSuccess: (res) => { toastMessages(res.messages); qc.setQueryData(key, res) },
    onError: (e: Error) => toast.error(e.message),
  })

  const [params, setParams] = useSearchParams()
  const view = (params.get("view") as View) || "all"
  const setView = (v: View) => setParams((p) => { v === "all" ? p.delete("view") : p.set("view", v); return p }, { replace: true })
  const [slice, setSlice] = useState<SliceFilter>(null)
  const [selected, setSelected] = useState<Set<number>>(new Set())
  const [open, setOpen] = useState<number | null>(null)
  const [migrating, setMigrating] = useState(false)

  const frames = useMemo(() => {
    if (!r) return []
    return r.frames.filter((f) => {
      if (slice && f.slices[slice.slice] !== slice.row) return false
      if (view === "all") return true
      if (view === "rejected") return f.rejected
      if (view === "not_migrated") return !f.migrated_dataset && f.bucket !== "failed"
      return f.bucket === view
    })
  }, [r, view, slice])

  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!r) return <TableSkeleton />

  const gen = r.meta.generator ?? {}
  const scored = r.missed + r.low + r.known
  const others = r.history.filter((h) => h.pk !== r.pk && h.signal_pct != null)
  const priorSignal = others.length ? others.reduce((a, h) => a + (h.signal_pct ?? 0), 0) / others.length : null
  const pickSlice = (s: Slice, row: string) => {
    setSlice((cur) => (cur && cur.slice === s.key && cur.row === row ? null : { slice: s.key, row, label: `${s.label}: ${row}` }))
    document.getElementById("frames")?.scrollIntoView({ behavior: "smooth", block: "start" })
  }

  return (
    <>
      <PageHeader
        title={r.title}
        crumbs={[{ label: "Synthetic", to: "/synthetic" }, { label: "Runs", to: RUNS }, { label: r.folder }]}
        meta={
          <>
            <StatusBadge status={r.status} />
            {r.created_on && <span>{date(r.created_on)}</span>}
            <span><span className="num text-foreground">{r.frame_count}</span> frames</span>
            {gen.label != null && <span>{String(gen.label)}{gen.lora ? ` + ${gen.lora}` : ", no LoRA"}</span>}
            {minutes(r.meta.timing?.duration_s) && <span>{minutes(r.meta.timing?.duration_s)}</span>}
            <span>{r.failed ? <span className="text-state-warn">{r.failed} failed</span> : "no failures"}</span>
            <span>on <Link to={`/bundles/training.buildnode/${r.node.pk}`} className="underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{r.node.name}</Link></span>
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" disabled={act.isPending} onClick={() => act.mutate({ action: "sync" })}>
              <RefreshCw className={cn("size-3.5", act.isPending && "animate-spin")} /> Re-sync
            </Button>
            {r.made_by && (
              <Button variant="ghost" size="sm" asChild>
                <Link to={`/synth/generate?from_job=${r.made_by.pk}`}><RotateCcw className="size-3.5" /> Generate again</Link>
              </Button>
            )}
            {r.can_launch && (
              <Button variant={r.scored ? "ghost" : "default"} size="sm" asChild>
                <Link to={`/synth/score?run=${r.pk}`}><Crosshair className="size-3.5" /> {r.scored ? "Re-score…" : "Score this set…"}</Link>
              </Button>
            )}
            <Button size="sm" variant={r.scored ? "default" : "ghost"} onClick={() => setMigrating(true)}>
              <DatabaseZap className="size-3.5" /> Migrate to dataset…
            </Button>
          </>
        }
      />

      <div className="flex flex-col gap-8">
        {r.problems.length > 0 && (
          <div role="alert" className="rounded-md border border-state-warn/50 bg-state-warn/5 px-3.5 py-2.5 text-[13px]">
            <p className="label mb-1 font-bold uppercase tracking-[0.04em] text-state-warn">The manifest has {r.problems.length} problem{r.problems.length > 1 && "s"}</p>
            <ul className="list-disc pl-5 text-graphite-200">{r.problems.slice(0, 8).map((p) => <li key={p}>{p}</li>)}</ul>
          </div>
        )}

        {(r.summary || r.meta.tags?.length) && (
          <div className="max-w-[90ch]">
            {r.summary && <p className="text-[14px] leading-relaxed text-graphite-200">{r.summary}</p>}
            {!!r.meta.tags?.length && <div className="mt-2 flex flex-wrap gap-1.5">{r.meta.tags.map((t) => <Pill key={t}>{t}</Pill>)}</div>}
          </div>
        )}

        {r.jobs.some((j) => j.status === "queued" || j.status === "running") && <ActiveJobs jobs={r.jobs.filter((j) => j.status === "queued" || j.status === "running")} />}

        {!r.scored && (
          <div className={cn(PANEL, "flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3")}>
            <p className="text-[13.5px] text-graphite-200">
              <span className="num text-foreground">{r.unscored}</span> frames, <strong>not scored yet</strong>. No detector has looked at them, so there are no misses to slice.
            </p>
            {r.can_launch && <Button size="sm" asChild className="ml-auto"><Link to={`/synth/score?run=${r.pk}`}><Crosshair className="size-3.5" /> Score this set…</Link></Button>}
          </div>
        )}

        {r.scored && <Section title="What the detector did with them" note={`${r.meta.detector?.name ? `${String(r.meta.detector.name)}, ` : ""}threshold ${r.threshold}, "already known" at ${r.known_at} and above`}>
          <Strip cols="sm:grid-cols-3 xl:grid-cols-5" cells={[
            { v: r.missed, l: "missed completely", tone: "err", info: "No detection at or above the detector threshold. The most valuable frames for training." },
            { v: r.low, l: `found below ${r.known_at}`, tone: "warn", info: "Found, but not confidently. Still worth training on." },
            { v: r.known, l: `found at ${r.known_at}+`, tone: "dim", info: "Frames the model already scores high carry almost nothing for training." },
            { v: pct(r.signal_pct), l: "of the batch carries signal",
              info: priorSignal != null ? `Missed or low. Earlier runs average ${priorSignal.toFixed(0)}%.` : "Missed or low." },
            r.band
              ? { v: <>{r.band.outside}<span className="text-muted-foreground"> / {r.band.n}</span></>, l: `outside the ${r.band.label} band`,
                  tone: r.band.outside > r.band.n / 2 ? "warn" : undefined,
                  info: `${r.band.label} ${r.band.lo}–${r.band.hi}${r.band.unit}, median ${r.band.median}${r.band.unit}; the band is ${r.band.min}–${r.band.max}${r.band.unit}.` }
              : { v: r.counts.migrated, l: "migrated" },
          ]} />
          <ScoreHistogram r={r} scored={scored} />
          {r.notes && <Note className="whitespace-pre-line text-[13px] text-graphite-200">{r.notes}</Note>}
        </Section>}

        {r.scored && <Section title="Where the misses sit" note="every cut of the run, the ones that split the misses most first. Click a row to see its frames.">
          <div className="grid gap-4 lg:grid-cols-2 2xl:grid-cols-3">
            {r.slices.map((s) => <SliceTable key={s.key} s={s} active={slice} onPick={(row) => pickSlice(s, row)} frames={r.frames} />)}
          </div>
          {r.slices.some((s) => s.kind === "size") && (
            <Note>
              Gun size is measured from the frame's box: known labels first, then dataset labels once a migrated frame is labelled, then the detector's own box.
              A frame the detector missed has no box until someone labels it, so it sits in "size unknown".
            </Note>
          )}
        </Section>}

        {r.history.length > 1 && <History runs={r.history} current={r.pk} />}

        <Section title="Frames" id="frames" note={`${frames.length} of ${r.frames.length}`}
          aside={selected.size > 0 && (
            <span className="flex items-center gap-2 text-[12.5px]">
              <span className="text-muted-foreground"><span className="num text-foreground">{selected.size}</span> selected</span>
              <Button variant="ghost" size="sm" onClick={() => { act.mutate({ action: "reject", frames: [...selected], value: true }); setSelected(new Set()) }}>Reject</Button>
              <Button variant="ghost" size="sm" onClick={() => { act.mutate({ action: "reject", frames: [...selected], value: false }); setSelected(new Set()) }}>Restore</Button>
              <Button variant="ghost" size="sm" onClick={() => setMigrating(true)}>Migrate selected…</Button>
              <Button variant="ghost" size="sm" aria-label="Clear selection" onClick={() => setSelected(new Set())}><X className="size-3.5" /></Button>
            </span>
          )}>
          <div className="mb-3 flex flex-wrap items-center gap-1.5">
            {([
              ["all", "all", r.frames.length],
              ["missed", "missed", r.missed],
              ["low", `below ${r.known_at}`, r.low],
              ["known", "already known", r.known],
              ...(r.failed ? [["failed", "failed", r.failed]] : []),
              ...(r.unscored ? [["unscored", "not scored", r.unscored]] : []),
              ["rejected", "rejected", r.counts.rejected],
              ["not_migrated", "not migrated", r.frames.filter((f) => !f.migrated_dataset && f.bucket !== "failed").length],
            ] as [View, string, number][]).map(([v, label, n]) => (
              <button key={v} onClick={() => setView(v)} aria-pressed={view === v}
                className={cn("rounded-[3px] border px-2 py-1 text-[12.5px]",
                  view === v ? "border-fluoro bg-fluoro/10 text-foreground" : "border-graphite-700 text-graphite-400 hover:border-graphite-600 hover:text-foreground")}>
                {label} <span className="num text-muted-foreground">{n}</span>
              </button>
            ))}
            {slice && (
              <button onClick={() => setSlice(null)} className="flex items-center gap-1 rounded-[3px] border border-chart-2/60 px-2 py-1 text-[12.5px] text-foreground">
                {slice.label} <X className="size-3" aria-label="Clear slice" />
              </button>
            )}
            {frames.length > 0 && (
              <button className="ml-auto text-[12.5px] text-muted-foreground hover:text-foreground"
                onClick={() => setSelected((cur) => cur.size === frames.length ? new Set() : new Set(frames.map((f) => f.pk)))}>
                {selected.size === frames.length ? "Select none" : `Select these ${frames.length}`}
              </button>
            )}
          </div>
          <FrameGrid frames={frames} r={r} selected={selected} onToggle={(pk) => setSelected((cur) => { const n = new Set(cur); n.has(pk) ? n.delete(pk) : n.add(pk); return n })} onOpen={setOpen} />
        </Section>

        {r.migrations.length > 0 && <Migrations items={r.migrations} />}
        {(r.meta.scorings?.length || r.jobs.length > 0) && <Scorings scorings={r.meta.scorings ?? []} jobs={r.jobs} />}
        <RunMeta r={r} />
      </div>

      {open != null && (
        <FrameDialog frames={frames} pk={open} r={r} onClose={() => setOpen(null)} onMove={setOpen}
          onReject={(f) => act.mutate({ action: "reject", frames: [f.pk], value: !f.rejected })} />
      )}
      {migrating && (
        <MigrateDialog r={r} selected={[...selected]} onClose={() => setMigrating(false)}
          onSubmit={(body) => act.mutate({ action: "migrate", ...body }, { onSuccess: () => { setMigrating(false); setSelected(new Set()) } })}
          pending={act.isPending} />
      )}
    </>
  )
}

function ScoreHistogram({ r, scored }: { r: RunReport; scored: number }) {
  const max = Math.max(1, r.missed, ...r.histogram.map((b) => b.n))
  if (!scored) return null
  return (
    <figure className="mt-3" aria-label="Score distribution">
      <div className="flex h-16 items-end gap-[3px]">
        <div className="flex h-full w-7 flex-col items-center justify-end" title={`${r.missed} missed (score 0)`}>
          <div className="w-full rounded-t-[2px] bg-state-err" style={{ height: `${(r.missed / max) * 100}%` }} />
        </div>
        <div className="mx-1 h-full w-px bg-graphite-800" />
        <div className="relative flex h-full flex-1 items-end gap-[3px]">
          {r.histogram.map((b) => (
            <div key={b.lo} className="flex h-full flex-1 flex-col justify-end" title={`${b.lo.toFixed(2)}–${b.hi.toFixed(2)}: ${b.n}`}>
              <div className={cn("w-full rounded-t-[2px]", b.lo >= r.known_at ? "bg-graphite-600" : b.lo < r.threshold ? "bg-graphite-800" : "bg-state-warn")}
                style={{ height: `${(b.n / max) * 100}%` }} />
            </div>
          ))}
          <div aria-hidden className="absolute inset-y-0 w-px border-l border-dashed border-graphite-400" style={{ left: `${r.known_at * 100}%` }} />
        </div>
      </div>
      <figcaption className="mt-1 flex text-[11.5px] text-muted-foreground">
        <span className="w-7 text-center">miss</span>
        <span className="relative ml-[9px] flex-1">
          <span className="absolute left-0">0</span>
          <span className="absolute -translate-x-1/2" style={{ left: `${r.known_at * 100}%` }}>known {r.known_at}</span>
          <span className="absolute right-0">1.0</span>
          &nbsp;
        </span>
      </figcaption>
    </figure>
  )
}

function SliceTable({ s, active, onPick, frames }: { s: Slice; active: SliceFilter; onPick: (row: string) => void; frames: Frame[] }) {
  const sources = s.kind === "size" ? countSources(frames) : null
  return (
    <div className={cn(PANEL, "overflow-hidden")}>
      <div className="flex items-baseline gap-2 border-b border-graphite-800 px-3 py-2">
        <h3 className="label text-[13px] font-bold uppercase tracking-[0.04em]">{s.label}</h3>
        {s.spread > 0 && <span className="ml-auto text-[11.5px] text-muted-foreground" title="How far apart the miss rates of its rows are (rows of 5+ frames)">spread {s.spread.toFixed(0)} pts</span>}
      </div>
      <table className="w-full text-[12.5px]">
        <thead>
          <tr className="text-left text-[11px] uppercase tracking-[0.06em] text-muted-foreground">
            <th className="px-3 py-1.5 font-semibold">cut</th>
            <th className="px-2 py-1.5 text-right font-semibold">missed</th>
            <th className="px-2 py-1.5 text-right font-semibold">of</th>
            <th className="w-28 px-3 py-1.5 font-semibold">rate</th>
            <th className="px-3 py-1.5 text-right font-semibold" title="Mean detector score, misses counted as 0">score</th>
          </tr>
        </thead>
        <tbody>
          {s.rows.map((row) => {
            const on = active?.slice === s.key && active.row === row.key
            return (
              <tr key={row.key} onClick={() => onPick(row.key)} tabIndex={0}
                onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(row.key) } }}
                aria-pressed={on}
                className={cn("cursor-pointer border-t border-graphite-800/70 outline-none hover:bg-graphite-850 focus-visible:bg-graphite-850", on && "bg-fluoro/10")}>
                <td className="max-w-0 truncate px-3 py-1.5 text-graphite-200" title={row.key}>{row.key}</td>
                <td className={cn("num px-2 py-1.5 text-right", row.missed ? "text-state-err" : "text-muted-foreground")}>{row.missed}</td>
                <td className="num px-2 py-1.5 text-right text-muted-foreground">{row.n}</td>
                <td className="px-3 py-1.5"><span className="num">{row.miss_pct.toFixed(0)}%</span><ShareBar pct={row.miss_pct} muted={row.n < 5} /></td>
                <td className="num px-3 py-1.5 text-right text-muted-foreground">{row.mean_score.toFixed(2)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {sources && (
        <p className="border-t border-graphite-800 px-3 py-1.5 text-[11.5px] text-muted-foreground">
          sizes from {[sources.label && `${sources.label} known labels`, sources.dataset && `${sources.dataset} dataset labels`, sources.detection && `${sources.detection} detector boxes`].filter(Boolean).join(", ")}
        </p>
      )}
    </div>
  )
}

function countSources(frames: Frame[]) {
  const c = { label: 0, dataset: 0, detection: 0 }
  for (const f of frames) if (f.size) c[f.size.source]++
  return c
}

function History({ runs, current }: { runs: RunSummary[]; current: number }) {
  const max = Math.max(...runs.map((h) => h.signal_pct ?? 0), 1)
  return (
    <Section title="Against the other runs" note="oldest first">
      <div className={cn(PANEL, "overflow-x-auto")}>
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="text-left text-[11px] uppercase tracking-[0.06em] text-muted-foreground">
              <th className="px-3 py-1.5 font-semibold">run</th><th className="px-2 py-1.5 font-semibold">made</th>
              <th className="px-2 py-1.5 text-right font-semibold">frames</th><th className="px-2 py-1.5 text-right font-semibold">missed</th>
              <th className="px-2 py-1.5 text-right font-semibold">low</th><th className="px-2 py-1.5 text-right font-semibold">known</th>
              <th className="w-48 px-3 py-1.5 font-semibold">signal</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((h) => (
              <tr key={h.pk} className={cn("border-t border-graphite-800/70", h.pk === current && "bg-fluoro/10")}>
                <td className="px-3 py-1.5">
                  {h.pk === current ? <span className="text-foreground">{h.title}</span>
                    : <Link to={`/synth/runs/${h.pk}`} className="text-graphite-200 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{h.title}</Link>}
                  {h.scenario && <span className="ml-2 text-muted-foreground">{h.scenario}{h.round != null && ` · round ${h.round}`}</span>}
                </td>
                <td className="whitespace-nowrap px-2 py-1.5 text-muted-foreground">{date(h.created_on)}</td>
                <td className="num px-2 py-1.5 text-right">{h.frame_count}</td>
                <td className="num px-2 py-1.5 text-right text-state-err">{h.missed}</td>
                <td className="num px-2 py-1.5 text-right text-state-warn">{h.low}</td>
                <td className="num px-2 py-1.5 text-right text-muted-foreground">{h.known}</td>
                <td className="px-3 py-1.5">
                  <span className="num">{h.signal_pct == null ? "—" : `${h.signal_pct.toFixed(0)}%`}</span>
                  <span className="text-muted-foreground"> · {h.miss_pct == null ? "—" : `${h.miss_pct.toFixed(0)}% missed`}</span>
                  <ShareBar pct={((h.signal_pct ?? 0) / max) * 100} muted={h.pk !== current} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}

function frameLine(f: Frame) {
  const a = f.attrs
  return [a.scene, a.people != null ? `${a.people} ppl` : null].filter(Boolean).join(" · ")
}
function frameLine2(f: Frame) {
  const a = f.attrs
  return [a.weapon, a.pose].filter(Boolean).join(" · ")
}

function FrameGrid({ frames, r, selected, onToggle, onOpen }: {
  frames: Frame[]; r: RunReport; selected: Set<number>; onToggle: (pk: number) => void; onOpen: (pk: number) => void
}) {
  const [shown, setShown] = useState(PAGE)
  useEffect(() => setShown(PAGE), [frames])
  const band = r.meta.band
  if (!frames.length) return <p className="text-[13px] text-muted-foreground">No frames match.</p>
  return (
    <>
      <ul className="grid grid-cols-[repeat(auto-fill,minmax(220px,1fr))] gap-3">
        {frames.slice(0, shown).map((f) => {
          const metric = band?.metric ? f.metrics[band.metric] : undefined
          const outside = metric != null && ((band?.min != null && metric < band.min) || (band?.max != null && metric > band.max))
          return (
            <li key={f.pk} className={cn(PANEL, "group relative overflow-hidden", selected.has(f.pk) && "ring-1 ring-fluoro", f.rejected && "opacity-50")}>
              <button onClick={() => onOpen(f.pk)} className="block w-full text-left outline-none focus-visible:ring-1 focus-visible:ring-fluoro">
                <div className="relative aspect-[16/9] bg-graphite-950">
                  {f.bucket !== "failed" && <img src={imageUrl(f.pk, true)} alt={`${f.key}: ${frameLine(f)}, ${frameLine2(f)}`} loading="lazy" className="size-full object-cover" />}
                  {f.size && f.width && <BoxOverlay f={f} />}
                  <span className="num absolute left-1.5 top-1.5 rounded-[2px] bg-graphite-950/80 px-1 text-[11px] text-graphite-200">{f.key}</span>
                </div>
                <div className="px-2.5 py-2 text-[12px]">
                  <div className="flex items-baseline gap-2">
                    <span className="truncate text-graphite-200">{frameLine(f)}</span>
                    <span className={cn("num ml-auto", f.bucket === "missed" ? "text-state-err" : f.bucket === "low" ? "text-state-warn" : "text-muted-foreground")}>
                      {f.score == null ? "—" : f.score.toFixed(3)}
                    </span>
                  </div>
                  <div className="truncate text-muted-foreground">{frameLine2(f)}</div>
                  <div className="mt-1.5 flex flex-wrap items-center gap-1">
                    <span className={cn("label rounded-[3px] border px-1.5 text-[11px] font-semibold uppercase tracking-[0.04em]", BUCKET_TONE[f.bucket])}>{BUCKET_LABEL[f.bucket]}</span>
                    {f.attrs.aim === "lowered" && <Pill>lowered</Pill>}
                    {metric != null && <span className={cn("num text-[11.5px]", outside ? "text-state-warn" : "text-muted-foreground")} title={band?.label}>{metric}{band?.unit}</span>}
                    {f.size && <span className="num text-[11.5px] text-muted-foreground" title={`gun width, from ${f.size.source}`}>⟷{f.size.width_pct.toFixed(1)}%</span>}
                    {f.migrated_dataset && <span className="ml-auto text-[11px] text-state-ok" title={`In ${f.migrated_dataset}`}>migrated</span>}
                    {f.rejected && <span className="ml-auto text-[11px] text-state-err">rejected</span>}
                  </div>
                </div>
              </button>
              <div className="absolute right-1.5 top-1.5 opacity-0 transition-opacity group-hover:opacity-100 has-[:focus-visible]:opacity-100 [&:has([data-state=checked])]:opacity-100">
                <Checkbox checked={selected.has(f.pk)} onCheckedChange={() => onToggle(f.pk)} aria-label={`Select ${f.key}`} className="bg-graphite-950/80" />
              </div>
            </li>
          )
        })}
      </ul>
      {shown < frames.length && (
        <div className="mt-3 flex justify-center">
          <Button variant="ghost" size="sm" onClick={() => setShown((n) => n + PAGE)}>Show {Math.min(PAGE, frames.length - shown)} more of {frames.length - shown}</Button>
        </div>
      )}
    </>
  )
}

/** The box the size is measured from, drawn over the thumbnail. */
function BoxOverlay({ f }: { f: Frame }) {
  if (!f.size) return null
  const [x1, y1, x2, y2] = f.size.box
  return (
    <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="pointer-events-none absolute inset-0 size-full" aria-hidden>
      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" vectorEffect="non-scaling-stroke"
        strokeWidth={1.5} className={f.size.source === "detection" ? "stroke-fluoro" : "stroke-chart-2"} />
    </svg>
  )
}

function FrameDialog({ frames, pk, r, onClose, onMove, onReject }: {
  frames: Frame[]; pk: number; r: RunReport; onClose: () => void; onMove: (pk: number) => void; onReject: (f: Frame) => void
}) {
  const i = frames.findIndex((f) => f.pk === pk)
  const f = frames[i] ?? r.frames.find((x) => x.pk === pk)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight" && i >= 0 && i < frames.length - 1) onMove(frames[i + 1].pk)
      if (e.key === "ArrowLeft" && i > 0) onMove(frames[i - 1].pk)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [i, frames, onMove])
  if (!f) return null
  const w = f.width || 1, h = f.height || 1
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="max-w-[min(1400px,96vw)] sm:max-w-[min(1400px,96vw)]">
        <DialogHeader>
          <DialogTitle className="flex items-baseline gap-3">
            <span className="num">{f.key}</span>
            <span className={cn("label rounded-[3px] border px-1.5 text-[11px] font-semibold uppercase tracking-[0.04em]", BUCKET_TONE[f.bucket])}>{BUCKET_LABEL[f.bucket]}</span>
            <span className="num text-[14px] text-muted-foreground">{f.score == null ? "" : f.score.toFixed(3)}</span>
          </DialogTitle>
          <DialogDescription>{frameLine(f)} · {frameLine2(f)}</DialogDescription>
        </DialogHeader>
        <div className="grid gap-4 lg:grid-cols-[1fr_300px]">
          <div className="relative bg-graphite-950">
            <img src={imageUrl(f.pk)} alt={`${f.key}: ${frameLine(f)}, ${frameLine2(f)}`} className="block w-full" />
            <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 size-full" aria-hidden>
              {f.detections.map((d, k) => (
                <g key={`d${k}`}>
                  <rect x={d.box[0]} y={d.box[1]} width={d.box[2] - d.box[0]} height={d.box[3] - d.box[1]} fill="none" className="stroke-fluoro" strokeWidth={2} vectorEffect="non-scaling-stroke" />
                </g>
              ))}
              {f.labels.map((d, k) => (
                <rect key={`l${k}`} x={d.box[0]} y={d.box[1]} width={d.box[2] - d.box[0]} height={d.box[3] - d.box[1]} fill="none" className="stroke-chart-2" strokeDasharray="6 4" strokeWidth={2} vectorEffect="non-scaling-stroke" />
              ))}
            </svg>
          </div>
          <dl className="grid grid-cols-[auto_1fr] content-start gap-x-3 gap-y-1 text-[12.5px]">
            {Object.entries(f.attrs).map(([k, v]) => <Row key={k} k={k} v={String(v)} />)}
            {Object.entries(f.metrics).map(([k, v]) => <Row key={k} k={k} v={String(v)} />)}
            {f.size && <Row k="gun width" v={`${f.size.width_pct.toFixed(2)}% of frame (${f.size.source})`} />}
            {f.detections.length > 0 && <Row k="detections" v={f.detections.map((d) => `${d.cls} ${d.conf?.toFixed(3)}`).join(", ")} />}
            {f.seed != null && <Row k="seed" v={String(f.seed)} />}
            <Row k="file" v={f.file} />
            {f.migrated_dataset && <Row k="dataset" v={f.migrated_dataset} />}
            {f.prompt && <><dt className="col-span-2 mt-2 text-[11px] uppercase tracking-[0.06em] text-muted-foreground">prompt</dt><dd className="col-span-2 whitespace-pre-wrap text-graphite-200">{f.prompt}</dd></>}
            <dd className="col-span-2 mt-2 text-[11.5px] text-muted-foreground">
              <span className="text-fluoro">━</span> detector · <span className="text-chart-2">┅</span> known label · ← → to step
            </dd>
          </dl>
        </div>
        <DialogFooter className="items-center">
          <span className="mr-auto text-[12px] text-muted-foreground">{i >= 0 && `${i + 1} of ${frames.length}`}</span>
          <Button variant="ghost" size="sm" disabled={i <= 0} onClick={() => onMove(frames[i - 1].pk)} aria-label="Previous frame"><ChevronLeft className="size-4" /></Button>
          <Button variant="ghost" size="sm" disabled={i < 0 || i >= frames.length - 1} onClick={() => onMove(frames[i + 1].pk)} aria-label="Next frame"><ChevronRight className="size-4" /></Button>
          <Button variant="ghost" size="sm" asChild><a href={imageUrl(f.pk)} target="_blank" rel="noreferrer">Full size <ArrowUpRight className="size-3.5" /></a></Button>
          <Button variant={f.rejected ? "default" : "ghost"} size="sm" onClick={() => onReject(f)}>{f.rejected ? "Restore" : "Reject"}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

const Row = ({ k, v }: { k: string; v: string }) => (
  <><dt className="text-muted-foreground">{k.replace(/_/g, " ")}</dt><dd className="break-words text-graphite-200">{v}</dd></>
)

function MigrateDialog({ r, selected, onClose, onSubmit, pending }: {
  r: RunReport; selected: number[]; onClose: () => void; onSubmit: (body: Record<string, unknown>) => void; pending: boolean
}) {
  const [mode, setMode] = useState<"new" | "existing">("new")
  const [name, setName] = useState(r.default_dataset_name)
  const [existing, setExisting] = useState(r.datasets[0]?.name ?? "")
  const [cls, setCls] = useState(r.default_class)
  const [buckets, setBuckets] = useState<Set<string>>(new Set(["missed", "low"]))
  const [prelabel, setPrelabel] = useState(true)
  // Training data goes through the camera codec by default: clean renders once made the detector worse.
  const [exportPreset, setExportPreset] = useState<string>(r.default_export ?? "cctv_720p")
  const [preview, setPreview] = useState<{ url: string; settings: Record<string, unknown> } | null>(null)
  const [previewing, setPreviewing] = useState(false)
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview.url) }, [preview])
  const bySel = selected.length > 0
  const pool = r.frames.filter((f) => !f.rejected && f.bucket !== "failed")
  const chosen = bySel ? pool.filter((f) => selected.includes(f.pk)) : pool.filter((f) => buckets.has(f.bucket))
  const missed = chosen.filter((f) => f.bucket === "missed" && !f.labels.length).length
  const already = chosen.filter((f) => f.migrated_dataset === (mode === "new" ? name : existing)).length
  const target = mode === "new" ? name : existing
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Migrate to a dataset</DialogTitle>
          <DialogDescription>
            Copies the frames from {r.node.name} into a dataset on this box, in the current project. Rejected frames stay behind.
          </DialogDescription>
        </DialogHeader>
        <div className="flex flex-col gap-4 text-[13px]">
          <fieldset className="flex flex-col gap-2">
            <legend className="label mb-1 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Into</legend>
            <label className="flex items-center gap-2"><input type="radio" checked={mode === "new"} onChange={() => setMode("new")} /> a new dataset</label>
            {mode === "new" && <Input value={name} onChange={(e) => setName(e.target.value)} aria-label="New dataset name" className="ml-6 w-auto" />}
            <label className="flex items-center gap-2"><input type="radio" checked={mode === "existing"} onChange={() => setMode("existing")} disabled={!r.datasets.length} /> an existing dataset</label>
            {mode === "existing" && (
              <select value={existing} onChange={(e) => setExisting(e.target.value)} aria-label="Existing dataset"
                className="ml-6 h-9 rounded-md border border-graphite-700 bg-graphite-900 px-2 text-[13px]">
                {r.datasets.map((d) => <option key={d.pk} value={d.name}>{d.name}</option>)}
              </select>
            )}
          </fieldset>
          {bySel ? (
            <p>Only the <span className="num text-foreground">{chosen.length}</span> selected frame{chosen.length !== 1 && "s"}{selected.length !== chosen.length && ` (${selected.length - chosen.length} rejected or failed are skipped)`}.</p>
          ) : (
            <fieldset className="flex flex-col gap-1.5">
              <legend className="label mb-1 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Which frames</legend>
              {([["missed", `missed (${r.missed})`], ["low", `found below ${r.known_at} (${r.low})`], ["known", `already known (${r.known})`]] as const).map(([b, label]) => (
                <label key={b} className="flex items-center gap-2">
                  <Checkbox checked={buckets.has(b)} onCheckedChange={(c) => setBuckets((cur) => { const n = new Set(cur); c ? n.add(b) : n.delete(b); return n })} />
                  {label}
                </label>
              ))}
            </fieldset>
          )}
          <label className="flex items-center gap-2">
            Class
            <Input value={cls} onChange={(e) => setCls(e.target.value)} className="h-8 w-32" aria-label="Class name" />
          </label>
          <label className="flex items-start gap-2">
            <Checkbox checked={prelabel} onCheckedChange={(c) => setPrelabel(!!c)} className="mt-0.5" />
            <span>Start the labels from the detector's boxes{r.counts.with_labels ? " (or the run's known labels)" : ""}</span>
          </label>
          <fieldset className="flex flex-col gap-1.5">
            <legend className="label mb-1 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Export</legend>
            <div className="flex items-center gap-2">
              <select value={exportPreset} onChange={(e) => { setExportPreset(e.target.value); setPreview(null) }} aria-label="Export profile"
                className="h-9 rounded-md border border-graphite-700 bg-graphite-900 px-2 text-[13px]">
                {Object.entries(r.export_presets ?? {}).map(([k, p]) => (
                  <option key={k} value={k}>{k.replace(/_/g, " ")} · {Array.isArray(p.height) ? p.height.join("/") : p.height}p HEVC {Array.isArray(p.bitrate_kbps) ? p.bitrate_kbps.map((b) => b / 1000).join("–") : Number(p.bitrate_kbps) / 1000} Mbit/s</option>
                ))}
                <option value="none">none: copy the clean render</option>
              </select>
              {exportPreset !== "none" && chosen.length > 0 && (
                <Button variant="ghost" size="sm" disabled={previewing} onClick={async () => {
                  setPreviewing(true)
                  try { setPreview(await exportPreview(chosen[0].pk, exportPreset)) } catch (e) { toast.error(String((e as Error).message)) } finally { setPreviewing(false) }
                }}>{previewing ? "Rendering…" : "Preview"}</Button>
              )}
            </div>
            {exportPreset === "none"
              ? <p className="text-[12px] text-state-err">Clean renders teach the detector that a clean image means a weapon. Only skip the export for non-training use.</p>
              : <p className="text-[12px] text-muted-foreground">Each image is downscaled, encoded as low-bitrate video, and one frame is kept, like real camera footage.</p>}
            {preview && (
              <figure className="flex flex-col gap-1">
                <img src={preview.url} alt="Export preview" className="max-h-56 w-full rounded-md border border-graphite-800 object-contain" />
                <figcaption className="num text-[11.5px] text-muted-foreground">
                  {String(preview.settings.width)}×{String(preview.settings.height)} · {String(preview.settings.bitrate_kbps)} kbit/s {String(preview.settings.codec)}
                </figcaption>
              </figure>
            )}
          </fieldset>
          <p className="rounded-md border border-graphite-800 bg-graphite-900 px-3 py-2 text-[12.5px] text-graphite-200">
            <span className="num text-foreground">{chosen.length}</span> frame{chosen.length !== 1 && "s"} into <span className="text-foreground">{target || "…"}</span>
            {already > 0 && <> ({already} already there, skipped)</>}.
            {missed > 0 && prelabel && <> The <span className="num text-state-err">{missed}</span> missed ones have no box, so they arrive <strong>unlabelled</strong>, not empty: label them before training.</>}
          </p>
        </div>
        <DialogFooter>
          <Button variant="ghost" onClick={onClose}>Cancel</Button>
          <Button disabled={pending || !chosen.length || !target || !cls}
            onClick={() => onSubmit({
              dataset_name: target, new_dataset: mode === "new", class_name: cls, prelabel,
              export: exportPreset === "none" ? null : exportPreset,
              ...(bySel ? { frames: chosen.map((f) => f.pk) } : { buckets: [...buckets] }),
            })}>
            Migrate {chosen.length}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

function Migrations({ items }: { items: Migration[] }) {
  return (
    <Section title="Migrations">
      <ul className={cn(PANEL, "divide-y divide-graphite-800 text-[12.5px]")}>
        {items.map((m) => (
          <li key={m.pk} className="flex flex-wrap items-baseline gap-x-4 gap-y-1 px-3 py-2">
            <StatusBadge status={m.status} />
            <span>
              {m.dataset_pk ? <Link to={`/datasets/fleet.dataset/${m.dataset_pk}`} className="text-graphite-200 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{m.dataset_name}</Link> : m.dataset_name}
              {m.new_dataset && <span className="text-muted-foreground"> (new)</span>}
            </span>
            <span className="text-muted-foreground">{m.frames ? `${m.frames} chosen` : m.buckets.join(" + ")}</span>
            <span className={m.export ? "text-muted-foreground" : "text-state-warn"}>{m.export ? `${m.export.preset ?? "custom"} export` : "clean renders"}</span>
            {m.status === "done" && <span><span className="num">{m.copied}</span> copied · <span className="num">{m.labelled}</span> pre-labelled · <span className="num">{m.unlabelled}</span> to label</span>}
            {m.dataset_pk && m.status === "done" && <Link to={`/datasets/labels/${m.dataset_pk}`} className="text-muted-foreground hover:text-foreground">preview labels ›</Link>}
            <span className="ml-auto text-muted-foreground">{new Date(m.created_at).toLocaleString()}</span>
            {m.error && <p className="w-full text-state-err">{m.error}</p>}
          </li>
        ))}
      </ul>
    </Section>
  )
}

function ActiveJobs({ jobs }: { jobs: Job[] }) {
  return (
    <ul className="flex flex-col gap-2">
      {jobs.map((j) => {
        const pct = j.progress.total ? (j.progress.done ?? 0) / j.progress.total : null
        return (
          <li key={j.pk} className={cn(PANEL, "px-4 py-2.5")}>
            <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 text-[13px]">
              <StatusBadge status={j.status} />
              <span className="text-graphite-200">{j.kind === "generate" ? "Generating" : `Scoring with ${j.detector ?? "?"}`}</span>
              {j.progress.total != null && <span className="num text-muted-foreground">{j.progress.done ?? 0} / {j.progress.total}</span>}
              <Link to={`/synth/jobs/${j.pk}`} className="ml-auto text-muted-foreground hover:text-foreground">log and progress ›</Link>
            </div>
            {pct != null && <div className="mt-2 h-[3px] overflow-hidden rounded-full bg-graphite-800"><div className="h-full bg-fluoro" style={{ width: `${pct * 100}%` }} /></div>}
          </li>
        )
      })}
    </ul>
  )
}

function Scorings({ scorings, jobs }: { scorings: Scoring[]; jobs: Job[] }) {
  const byJob = new Map(jobs.map((j) => [j.job_id, j]))
  const failed = jobs.filter((j) => j.kind === "score" && (j.status === "failed" || j.status === "cancelled" || j.status === "lost"))
  if (!scorings.length && !failed.length) return null
  return (
    <Section title="Scorings" note="newest last; the run shows the newest">
      <ul className={cn(PANEL, "divide-y divide-graphite-800 text-[12.5px]")}>
        {scorings.map((s, i) => {
          const job = s.job ? byJob.get(s.job) : undefined
          return (
            <li key={`${s.at}-${i}`} className={cn("flex flex-wrap items-baseline gap-x-4 gap-y-1 px-3 py-2", i === scorings.length - 1 && "bg-fluoro/5")}>
              <span className="text-graphite-200">{String(s.detector?.name ?? "detector")}</span>
              <span className="num text-muted-foreground">threshold {String(s.detector?.threshold ?? "?")} · known {s.known_at}</span>
              <span className="num text-muted-foreground">{s.scored} of {s.frames} frames</span>
              <span className="font-mono text-[11.5px] text-muted-foreground">{s.folder}</span>
              <span className="ml-auto text-muted-foreground">{new Date(s.at).toLocaleString()}</span>
              {job && <Link to={`/synth/jobs/${job.pk}`} className="text-muted-foreground hover:text-foreground">job ›</Link>}
            </li>
          )
        })}
        {failed.map((j) => (
          <li key={j.pk} className="flex flex-wrap items-baseline gap-x-4 gap-y-1 px-3 py-2">
            <StatusBadge status={j.status} />
            <span className="text-graphite-200">{j.detector}</span>
            <span className="truncate text-muted-foreground">{j.error}</span>
            <span className="ml-auto text-muted-foreground">{new Date(j.created_at).toLocaleString()}</span>
            <Link to={`/synth/jobs/${j.pk}`} className="text-muted-foreground hover:text-foreground">job ›</Link>
          </li>
        ))}
      </ul>
    </Section>
  )
}

function RunMeta({ r }: { r: RunReport }) {
  const groups: [string, Record<string, unknown> | undefined][] = [
    ["Generator", r.meta.generator], ["Detector", r.meta.detector], ["Cast", r.meta.cast], ["Source", r.meta.source],
  ]
  return (
    <Section title="How it was made">
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        {groups.filter(([, g]) => g && Object.keys(g).length).map(([title, g]) => (
          <div key={title} className={cn(PANEL, "px-3 py-2.5")}>
            <h3 className="label mb-1.5 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{title}</h3>
            <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[12.5px]">
              {Object.entries(g!).map(([k, v]) => <Row key={k} k={k} v={v == null ? "none" : typeof v === "object" ? JSON.stringify(v) : String(v)} />)}
            </dl>
          </div>
        ))}
      </div>
      {!!r.meta.links?.length && (
        <ul className="mt-3 flex flex-wrap gap-x-4 text-[12.5px]">
          {r.meta.links.map((l) => (
            <li key={l.url}><a href={l.url} target="_blank" rel="noreferrer" className="text-graphite-200 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{l.label} <ArrowUpRight className="inline size-3" /></a></li>
          ))}
        </ul>
      )}
      <Note>Folder <span className="text-graphite-200">{r.folder}</span> on {r.node.name} · {r.image_count} images on disk · synced {r.synced_at ? new Date(r.synced_at).toLocaleString() : "never"}</Note>
    </Section>
  )
}
