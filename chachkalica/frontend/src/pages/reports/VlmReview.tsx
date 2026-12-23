import { useCallback, useEffect, useRef, useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { Flag, Square } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import type { ApplyResult, Msg, Pick, Proposal, ReviewData, ReviewFrame, ReviewShell, TagSpec } from "./rpApi"
import { toastMessages } from "./rpApi"
import { ClassicLink, PANEL, ProgressLine } from "./rpUi"

const REVIEWS = "/more/vlm.vlmcorrectionrun"
const POLL_MS = 4000
// Same palette, same order, as vlm/services/label_render.py, so a class keeps its colour.
const PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
  "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9a6324",
  "#800000", "#aaffc3", "#808000", "#000075", "#ff8c00", "#00c853"]
const CLASS_KINDS = ["relabel", "remove", "new_box"]
const SHOWS = [["open", "to review"], ["applied", "applied"], ["flagged", "flagged for review"], ["errors", "errors / stale"], ["all", "all frames"]] as const
const SORTS = [["confidence", "VLM confidence"], ["image", "file name"]] as const

type Picks = Record<string, Pick>

const isCustom = (p: Pick | undefined): p is { custom: unknown } => !!p && typeof p === "object" && "custom" in p
const taken = (p: Pick | undefined) => !!p && p !== "keep"

function fmtValue(v: unknown): string {
  if (v === null || v === undefined || v === "") return "—"
  if (Array.isArray(v)) return v.length ? v.join(", ") : "—"
  return String(v)
}
const pct = (c: number | null | undefined) => (c === null || c === undefined ? "?" : `${Math.round(c * 100)}%`)

/** What the Custom editor starts from: the VLM's value (a removal starts from the box's own class). */
function customDefault(item: Proposal): unknown {
  if (item.kind === "remove") return item.from
  if (item.kind === "new_box") return item.class
  return item.to === undefined ? null : item.to
}

/** An applied frame shows what was accepted; an open one, the picks saved so far. */
function initialPicks(frame: ReviewFrame): Picks {
  const out: Picks = {}
  for (const item of frame.proposals.items ?? []) {
    out[item.id] = frame.status === "applied"
      ? ((frame.applied ?? []).includes(item.id) ? "vlm" : "keep")
      : (frame.choices?.[item.id] ?? "keep")
  }
  return out
}

/**
 * VLM label review: one card per frame, the VLM's proposals listed by
 * confidence. Each proposal is a choice between the annotator's value, the
 * VLM's, or the reviewer's own (an editor that fits the proposal). Every pick
 * and flag is saved on the server as it is clicked, through the classic
 * ``review-save/`` endpoint, so a review survives a reload and anyone can pick
 * it up. Applying writes the run's own output label set (``review-apply/``);
 * the reviewed labels are never changed.
 */
export function VlmReview() {
  const { pk = "" } = useParams()
  const qc = useQueryClient()
  const shell = useQuery({
    queryKey: ["vlm-review", pk],
    queryFn: () => api.get<ReviewShell>(`/api/vlm/reviews/${pk}`),
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  })
  const cancel = useMutation({
    mutationFn: () => api.post<ReviewShell & { messages: Msg[] }>(`/api/vlm/reviews/${pk}`, { action: "cancel" }),
    onSuccess: (res) => { toastMessages(res.messages); qc.setQueryData(["vlm-review", pk], res) },
    onError: (e: Error) => toast.error(e.message),
  })
  if (shell.error) return <ErrorPanel message={(shell.error as Error).message} />
  if (!shell.data) return <TableSkeleton />
  return <Review s={shell.data} onCancel={() => cancel.mutate()} cancelling={cancel.isPending} />
}

function Review({ s, onCancel, cancelling }: { s: ReviewShell; onCancel: () => void; cancelling: boolean }) {
  const [params, setParams] = useSearchParams()
  const show = params.get("show") ?? "open"
  const sort = params.get("sort") ?? "confidence"
  const setParam = (k: string, v: string, d: string) => setParams((p) => { const n = new URLSearchParams(p); if (v === d) n.delete(k); else n.set(k, v); return n }, { replace: true })
  const [minPct, setMinPct] = useState(0)
  const min = minPct / 100

  const [frames, setFrames] = useState<ReviewFrame[]>([])
  const [picks, setPicks] = useState<Record<number, Picks>>({})
  const [run, setRun] = useState<ReviewData["run"] | null>(null)
  const [total, setTotal] = useState(0)
  const [loaded, setLoaded] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [newFrames, setNewFrames] = useState(false)
  const [saved, setSaved] = useState<{ text: string; failed?: boolean } | null>(null)
  const [msgs, setMsgs] = useState<Record<number, { text: string; err?: boolean }>>({})
  const [confirmAll, setConfirmAll] = useState(false)
  const [applyingAll, setApplyingAll] = useState(false)
  const saving = useRef<Record<number, Promise<unknown>>>({})
  const lastTotal = useRef<number | null>(null)
  const framesRef = useRef<ReviewFrame[]>([])
  framesRef.current = frames

  const query = useCallback((offset: number) => {
    const q = new URLSearchParams({ run: String(s.pk), show, sort, offset: String(offset) })
    return `${classicUrl(s.urls.data)}?${q}`
  }, [s.pk, s.urls.data, show, sort])

  const load = useCallback(async (offset: number) => {
    try {
      const data = await api.get<ReviewData>(query(offset))
      setRun(data.run)
      setLoadError(null)
      setNewFrames(false)
      // The server's saved picks are the truth on a fresh load: someone else may have carried on meanwhile.
      const fresh = offset === 0
      setFrames((cur) => (fresh ? data.frames : [...cur, ...data.frames]))
      setPicks((cur) => {
        const next = fresh ? {} : { ...cur }
        for (const f of data.frames) next[f.pk] = initialPicks(f)
        return next
      })
      if (fresh) setMsgs({})
      setTotal(data.total)
      lastTotal.current = data.total
      setLoaded(true)
    } catch (e) {
      setLoadError((e as Error).message)
      setLoaded(true)
    }
  }, [query])

  useEffect(() => { load(0) }, [load])

  // While the run is going, new frames are announced rather than spliced in, so the list does not shift mid-review.
  const terminal = run?.terminal ?? s.is_terminal
  useEffect(() => {
    if (!loaded || terminal) return
    let stop = false
    const timer = setTimeout(async () => {
      try {
        const data = await api.get<ReviewData>(query(0))
        if (stop) return
        setRun(data.run)
        if (!framesRef.current.length || (data.run.terminal && data.total !== lastTotal.current)) { load(0); return }
        if (data.total !== lastTotal.current) setNewFrames(true)
      } catch { /* try again next tick */ }
    }, POLL_MS)
    return () => { stop = true; clearTimeout(timer) }
  }, [loaded, terminal, run, query, load])

  // Each save sends the frame's whole state, chained per frame so a slow earlier save never lands after a later one.
  const save = useCallback((frame: ReviewFrame, body: Record<string, unknown>) => {
    setSaved({ text: "saving…" })
    const prev = saving.current[frame.pk] ?? Promise.resolve()
    const next = prev.catch(() => {}).then(() =>
      api.post<{ choices: Picks; flagged: boolean }>(`${classicUrl(s.urls.save)}?run=${s.pk}`, { frame: frame.pk, ...body }),
    ).then((data) => {
      setFrames((cur) => cur.map((f) => (f.pk === frame.pk ? { ...f, choices: data.choices, flagged: data.flagged } : f)))
      setSaved({ text: "all choices saved" })
      return data
    }).catch((err: Error) => {
      setSaved({ text: `NOT saved: ${err.message} — reload before continuing`, failed: true })
      throw err
    })
    saving.current[frame.pk] = next
    return next
  }, [s.pk, s.urls.save])

  const setFramePicks = (frame: ReviewFrame, next: Picks) => {
    setPicks((cur) => ({ ...cur, [frame.pk]: next }))
    save(frame, { choices: next }).catch(() => {})
  }

  const applyFrames = async (list: ReviewFrame[]) => {
    const payload: Record<string, Picks> = {}
    for (const f of list) payload[f.pk] = { ...(picks[f.pk] ?? {}) }
    setMsgs((cur) => ({ ...cur, ...Object.fromEntries(list.map((f) => [f.pk, { text: "Writing…" }])) }))
    try {
      const data = await api.post<ApplyResult>(`${classicUrl(s.urls.apply)}?run=${s.pk}`, { frames: payload })
      const failed: string[] = []
      const nextMsgs: Record<number, { text: string; err?: boolean }> = {}
      setFrames((cur) => cur.map((f) => {
        if (!list.some((x) => x.pk === f.pk)) return f
        const r = data.results[f.pk] ?? { status: "error" }
        if (r.status === "applied") {
          nextMsgs[f.pk] = { text: `written${data.output ? ` into ${data.output}` : ""}` }
          return { ...f, status: "applied", applied: r.applied ?? [] }
        }
        failed.push(`${f.image}: ${r.error || r.status}`)
        nextMsgs[f.pk] = { text: r.error || r.status, err: true }
        return f
      }))
      setPicks((cur) => {
        const next = { ...cur }
        for (const f of list) {
          const r = data.results[f.pk]
          if (r?.status === "applied") next[f.pk] = initialPicks({ ...f, status: "applied", applied: r.applied ?? [] })
        }
        return next
      })
      setMsgs((cur) => ({ ...cur, ...nextMsgs }))
      return `${data.written} frame(s) written${data.output ? ` into ${data.output}` : ""}${failed.length ? ` · ${failed.length} failed` : ""}`
    } catch (e) {
      const text = `Failed: ${(e as Error).message}`
      setMsgs((cur) => ({ ...cur, ...Object.fromEntries(list.map((f) => [f.pk, { text, err: true }])) }))
      throw e
    }
  }

  const openFrames = frames.filter((f) => f.status === "ok" && (f.proposals.items ?? []).length)
  const setAll = (value: "vlm" | "keep") => {
    for (const f of openFrames) {
      const next = { ...(picks[f.pk] ?? initialPicks(f)) }
      for (const item of f.proposals.items ?? []) if (value === "keep" || (item.confidence ?? 0) >= min) next[item.id] = value
      setFramePicks(f, next)
    }
  }
  const accepted = openFrames.reduce((n, f) => n + Object.values(picks[f.pk] ?? {}).filter(taken).length, 0)
  const applyAll = async () => {
    setConfirmAll(false)
    setApplyingAll(true)
    try {
      toast.success(await applyFrames(openFrames))
      await load(0)
    } catch (e) {
      toast.error(`Failed: ${(e as Error).message}`)
    } finally {
      setApplyingAll(false)
    }
  }

  const status = run?.status ?? s.status
  const select = "h-8 rounded-md border border-graphite-700 bg-graphite-950 px-2 text-[13px] outline-none focus-visible:border-fluoro"

  return (
    <>
      <PageHeader
        title={<>Label review <span className="text-graphite-400">·</span> {s.dataset} <span className="text-graphite-400">/</span> {s.label_source === "source" ? "source labels" : s.annotator}</>}
        crumbs={[{ label: "More", to: "/more" }, { label: "VLM corrections", to: REVIEWS }, { label: `#${s.pk}`, to: `${REVIEWS}/${s.pk}` }, { label: "Review" }]}
        meta={
          <>
            <StatusBadge status={status} />
            <span>{s.label_source === "source" ? <b className="font-medium text-graphite-200">source labels</b> : <>annotator <b className="font-medium text-graphite-200">{s.annotator}</b> (Label Studio)</>}</span>
            <span className="text-graphite-200">{s.model_label}</span>
            <span>{s.propose_new_boxes ? "proposes new boxes" : "no new boxes"}</span>
            {s.dataset_pk && <Link to={`/datasets/fleet.dataset/${s.dataset_pk}`} className="underline decoration-graphite-600 underline-offset-4 hover:text-foreground">dataset</Link>}
          </>
        }
        actions={
          <>
            <ClassicLink href={s.urls.classic} />
            {!terminal && (
              <Button size="sm" variant="outline" className="border-state-err/50 text-state-err hover:text-state-err" disabled={cancelling || status === "cancel_requested"} onClick={onCancel}>
                <Square className="size-3.5" /> Stop
              </Button>
            )}
          </>
        }
      />

      <div className={cn(PANEL, "mb-4 px-4 py-3 text-[13px]")}>
        <p className="text-graphite-200">
          Accepted corrections go into{" "}
          {s.output_annotator ? <b className="font-medium text-graphite-50">{s.output_annotator}</b> : "this run's own label set"}
          {s.output_dir && <> (<span className="num text-[12.5px]">{s.output_dir}</span>)</>} — the reviewed labels are never changed. Pick it as annotator
          output for training, preview or eval.
        </p>
        {run && (
          <>
            <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-muted-foreground">
              <span><span className="num text-graphite-50">{run.frames_done}/{run.frames_total ?? "?"}</span> frames reviewed</span>
              <span><span className="num text-graphite-50">{run.open}</span> with proposals to review</span>
              {run.flagged > 0 && <span><span className="num text-state-warn">{run.flagged}</span> flagged</span>}
              {run.errors_count > 0 && <span><span className="num text-state-err">{run.errors_count}</span> error(s)</span>}
              {newFrames && <button type="button" className="text-fluoro underline-offset-4 hover:underline" onClick={() => load(0)}>new frames — refresh</button>}
            </p>
            {run.frames_total ? <ProgressLine value={run.frames_done / run.frames_total} className="mt-2" /> : null}
            {run.last_error && <p className="mt-2 whitespace-pre-wrap text-state-err">{run.last_error}</p>}
          </>
        )}
      </div>

      <div className="sticky top-[88px] z-10 -mx-1 mb-4 flex flex-wrap items-center gap-x-4 gap-y-2 rounded-md border border-graphite-800 bg-graphite-900/95 px-3 py-2 backdrop-blur-sm">
        <label className="flex items-center gap-2 text-[13px]">
          <span className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Show</span>
          <select className={select} value={show} onChange={(e) => setParam("show", e.target.value, "open")}>
            {SHOWS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
        </label>
        <label className="flex items-center gap-2 text-[13px]">
          <span className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Sort</span>
          <select className={select} value={sort} onChange={(e) => setParam("sort", e.target.value, "confidence")}>
            {SORTS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
        </label>
        <label className="flex items-center gap-2 text-[13px]">
          <span className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Min confidence</span>
          <input type="range" min={0} max={100} step={5} value={minPct} onChange={(e) => setMinPct(Number(e.target.value))}
            className="h-1.5 w-32 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" />
          <span className="num w-10 text-graphite-50">{minPct}%</span>
        </label>
        <Button size="sm" variant="outline" onClick={() => setAll("vlm")} title="Pick the VLM's answer on every shown proposal at or above the min confidence">Use VLM for all shown</Button>
        <Button size="sm" variant="outline" onClick={() => setAll("keep")}>Keep annotator for all</Button>
        <span className="flex-1" />
        {saved && <span className={cn("text-[12.5px]", saved.failed ? "text-state-err" : "text-muted-foreground")} role="status">{saved.text}</span>}
        <Button size="sm" disabled={!openFrames.length || applyingAll} onClick={() => setConfirmAll(true)} title="Write every shown frame's choices back to its labels">
          Apply all shown frames
        </Button>
      </div>

      {loadError && <ErrorPanel message={loadError} />}
      {!loaded ? <TableSkeleton /> : frames.length === 0 ? (
        <div className="rounded-md border border-dashed border-graphite-700 px-4 py-10 text-center text-[13.5px] text-muted-foreground">
          {terminal ? "Nothing to show here." : "Waiting for the VLM's first answers…"}
        </div>
      ) : (
        <div className="flex flex-col gap-3">
          {frames.map((f) => (
            <FrameCard
              key={f.pk} frame={f} picks={picks[f.pk] ?? {}} min={min} s={s} msg={msgs[f.pk]}
              onPicks={(next) => setFramePicks(f, next)}
              onApply={() => { applyFrames([f]).catch(() => {}) }}
              onFlag={(flagged) => save(f, { flagged }).catch(() => {})}
            />
          ))}
          {frames.length < total && (
            <Button variant="outline" className="self-start" onClick={() => load(frames.length)}>
              Load more <span className="num text-muted-foreground">({frames.length} of {total})</span>
            </Button>
          )}
        </div>
      )}

      <Dialog open={confirmAll} onOpenChange={setConfirmAll}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Apply {openFrames.length} shown frame(s)?</DialogTitle>
            <DialogDescription>
              Writes {accepted} accepted proposal(s) across {openFrames.length} frame(s) into {s.output_annotator ?? "this run's own label set"}.
              Frames with nothing picked are just marked reviewed.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirmAll(false)}>Cancel</Button>
            <Button onClick={applyAll}>Apply</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}

// ── one frame ───────────────────────────────────────────────────────────────

function FrameCard({ frame, picks, min, s, msg, onPicks, onApply, onFlag }: {
  frame: ReviewFrame; picks: Picks; min: number; s: ReviewShell; msg?: { text: string; err?: boolean }
  onPicks: (next: Picks) => void; onApply: () => void; onFlag: (flagged: boolean) => void
}) {
  const [hl, setHl] = useState<number | null>(null)
  const [flagPending, setFlagPending] = useState<boolean | null>(null)
  const items = frame.proposals.items ?? []
  const done = frame.status !== "ok"
  const applied = frame.status === "applied"
  const flagged = flagPending ?? frame.flagged
  useEffect(() => { setFlagPending(null) }, [frame.flagged])
  const pick = (id: string, v: Pick) => onPicks({ ...picks, [id]: v })

  return (
    <article
      className={cn("grid gap-4 rounded-md border bg-graphite-900 p-3 lg:grid-cols-[minmax(0,3fr)_minmax(320px,2fr)]",
        flagged ? "border-state-warn/60 shadow-[inset_4px_0_0_var(--state-warn)]" : "border-graphite-800",
        applied && !flagged && "opacity-60")}
    >
      <Stage frame={frame} picks={picks} classes={s.classes} hl={hl} imageUrl={`${classicUrl(s.urls.image)}?frame=${frame.pk}`} />
      <div className="min-w-0">
        <div className="mb-1.5 flex items-baseline justify-between gap-2">
          <span className="min-w-0 break-all font-medium">
            {flagged && <span className="label mr-1.5 inline-flex items-center gap-1 rounded-[3px] bg-state-warn/15 px-1.5 text-[11.5px] font-bold uppercase tracking-[0.04em] text-state-warn"><Flag className="size-3" /> review again</span>}
            {frame.image}
          </span>
          <span className="num shrink-0 whitespace-nowrap text-[12px] text-muted-foreground">top {pct(frame.top_confidence)} · {items.length} proposal(s) · {frame.status}</span>
        </div>
        {frame.error && <p className="mb-1.5 whitespace-pre-wrap text-[12px] text-state-err">{frame.error}</p>}
        {!items.length && frame.status === "ok" && <p className="text-[13px] text-muted-foreground">The VLM agrees with every label here.</p>}
        <ul className="divide-y divide-graphite-850">
          {items.map((item) => (item.confidence ?? 0) < min ? null : (
            <li key={item.id} className="py-1.5 hover:bg-graphite-850/60"
              onMouseEnter={() => item.box && setHl(item.box)} onMouseLeave={() => setHl(null)}>
              <div className="grid grid-cols-[46px_1fr_auto] items-center gap-2 text-[13px]">
                <ConfChip c={item.confidence} />
                <Describe item={item} />
                <Segmented item={item} value={picks[item.id]} disabled={done} onPick={(v) => pick(item.id, v)} />
              </div>
              {isCustom(picks[item.id]) && (
                <CustomEditor item={item} value={(picks[item.id] as { custom: unknown }).custom} disabled={done}
                  classes={s.classes} tags={s.tag_specs} onChange={(v) => pick(item.id, { custom: v })} />
              )}
            </li>
          ))}
        </ul>
        <div className="mt-2.5 flex flex-wrap items-center gap-3">
          {frame.status === "ok" && items.length > 0 && <Button size="sm" onClick={onApply}>Apply frame</Button>}
          {/* Flagging is independent of applying: an applied frame can still need fixing by hand. */}
          <label className="flex cursor-pointer items-center gap-2 text-[12.5px]" title="Flag this image: neither the annotator nor the VLM has it fully right">
            <Checkbox checked={flagged} onCheckedChange={(v) => { const want = v === true; setFlagPending(want); onFlag(want) }} />
            Review additionally
          </label>
          {msg && <span className={cn("text-[12.5px]", msg.err ? "text-state-err" : "text-muted-foreground")}>{msg.text}</span>}
        </div>
      </div>
    </article>
  )
}

function ConfChip({ c }: { c: number | null }) {
  const tone = c == null ? "bg-graphite-700 text-graphite-200" : c >= 0.75 ? "bg-state-ok/20 text-state-ok" : c >= 0.5 ? "bg-state-warn/20 text-state-warn" : "bg-graphite-800 text-graphite-400"
  return <span className={cn("num rounded-[3px] py-0.5 text-center text-[12px] font-medium", tone)}>{pct(c)}</span>
}

function Describe({ item }: { item: Proposal }) {
  const k = (t: string) => <span className="text-muted-foreground">{t}</span>
  const change = (from: unknown, to: unknown) => (
    <><span className="text-state-err line-through decoration-state-err/70">{fmtValue(from)}</span>{" → "}<span className="font-medium text-state-ok">{fmtValue(to)}</span></>
  )
  switch (item.kind) {
    case "relabel": return <span>{k(`Box ${item.box} · class: `)}{change(item.from, item.to)}</span>
    case "remove": return <span>{k(`Box ${item.box} (${fmtValue(item.from)}) · `)}<span className="font-medium text-state-ok">remove box</span></span>
    case "box_tag": return <span>{k(`Box ${item.box} · ${item.tag}: `)}{change(item.from, item.to)}</span>
    case "frame_tag": return <span>{k(`Frame · ${item.tag}: `)}{change(item.from, item.to)}</span>
    case "new_box": {
      const tags = Object.entries(item.tags ?? {})
      return <span>{k(`New box ${item.box} · `)}<span className="font-medium text-state-ok">{item.class}</span>{tags.length > 0 && k(` · ${tags.map(([t, v]) => `${t}: ${fmtValue(v)}`).join("; ")}`)}</span>
    }
    default: return <span>{item.id}</span>
  }
}

function Segmented({ item, value, disabled, onPick }: { item: Proposal; value: Pick | undefined; disabled: boolean; onPick: (v: Pick) => void }) {
  const nb = item.kind === "new_box"
  const opts: { key: string; label: string; on: boolean; tone: string; pick: () => void }[] = [
    { key: "keep", label: nb ? "Skip" : "Annotator", on: !taken(value), tone: "bg-graphite-600 text-graphite-50", pick: () => onPick("keep") },
    { key: "vlm", label: nb ? "Add" : "VLM", on: value === "vlm", tone: "bg-state-ok text-graphite-950", pick: () => onPick("vlm") },
    { key: "custom", label: "Custom", on: isCustom(value), tone: "bg-chart-4 text-graphite-950", pick: () => { if (!isCustom(value)) onPick({ custom: customDefault(item) }) } },
  ]
  return (
    <span role="group" aria-label="Pick" className="inline-flex overflow-hidden rounded-md border border-graphite-700">
      {opts.map((o) => (
        <button key={o.key} type="button" disabled={disabled} aria-pressed={o.on} onClick={o.pick}
          className={cn("px-2 py-0.5 text-[12px] disabled:cursor-default", o.on ? o.tone : "text-graphite-200 hover:bg-graphite-800 disabled:hover:bg-transparent")}>
          {o.label}
        </button>
      ))}
    </span>
  )
}

/**
 * The reviewer's own value, in the proposal's shape: a class for box
 * proposals; for a tag, the same kind of answer its Label Studio widget gives.
 * Empty means "no answer" (clears the tag).
 */
function CustomEditor({ item, value, disabled, classes, tags, onChange }: {
  item: Proposal; value: unknown; disabled: boolean; classes: string[]; tags: TagSpec[]; onChange: (v: unknown) => void
}) {
  const control = "h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12.5px] outline-none focus-visible:border-fluoro disabled:opacity-60"
  let body: React.ReactNode
  if (CLASS_KINDS.includes(item.kind)) {
    body = (
      <select className={control} disabled={disabled} value={value == null ? "" : String(value)} onChange={(e) => onChange(e.target.value)}>
        {classes.map((c) => <option key={c} value={c}>{c}</option>)}
      </select>
    )
  } else {
    const spec = tags.find((t) => t.name === item.tag) ?? { name: item.tag ?? "", widget: "text" }
    const choices = spec.choices ?? []
    if (spec.widget === "checkbox" || spec.widget === "multiselect") {
      const picked = new Set(Array.isArray(value) ? (value as string[]) : [])
      body = choices.map((c) => (
        <label key={c} className="flex items-center gap-1.5 whitespace-nowrap text-[12.5px]">
          <Checkbox disabled={disabled} checked={picked.has(c)} onCheckedChange={(v) => {
            const next = new Set(picked)
            if (v === true) next.add(c); else next.delete(c)
            onChange(choices.filter((x) => next.has(x)))
          }} />
          {c}
        </label>
      ))
    } else if (spec.widget === "radio" || spec.widget === "dropdown") {
      const cur = Array.isArray(value) ? value[0] : value
      body = (
        <select className={control} disabled={disabled} value={cur == null ? "" : String(cur)} onChange={(e) => onChange(e.target.value ? [e.target.value] : [])}>
          <option value="">— no answer —</option>
          {choices.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
      )
    } else if (spec.widget === "rating") {
      body = (
        <input type="number" min={1} max={spec.max_rating || 5} step={1} disabled={disabled} className={cn(control, "num w-16")}
          defaultValue={value == null ? "" : String(value)} onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} />
      )
    } else {
      body = (
        <input type="text" disabled={disabled} className={cn(control, "min-w-[16em]")} defaultValue={value == null ? "" : String(value)}
          onBlur={(e) => onChange(e.target.value.trim() || null)} />
      )
    }
  }
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pb-0.5 pl-[54px] pt-1.5">
      <span className="text-[12.5px] text-muted-foreground">Your value:</span>
      {body}
    </div>
  )
}

/** Boxes drawn over the plain image so the drawing follows the picks. */
function Stage({ frame, picks, classes, hl, imageUrl }: { frame: ReviewFrame; picks: Picks; classes: string[]; hl: number | null; imageUrl: string }) {
  const p = frame.proposals
  const W = p.width || 1, H = p.height || 1
  const items = p.items ?? []
  const color = (cls: string) => { const i = classes.indexOf(cls); return PALETTE[(i < 0 ? 0 : i) % PALETTE.length] }
  const fontSize = Math.max(13, Math.round(H / 45))
  const shape = (key: string, bbox: [number, number, number, number], polygon: number[] | null | undefined, cls: string, caption: string, o: { dashed?: boolean; hl?: boolean }) => {
    const common = {
      fill: "none", stroke: color(cls), strokeWidth: o.hl ? 5 : 2, vectorEffect: "non-scaling-stroke" as const,
      strokeDasharray: o.dashed ? "6 4" : undefined, strokeOpacity: o.dashed ? 0.45 : undefined,
    }
    const pts: string[] = []
    if (polygon && polygon.length >= 6) for (let i = 0; i + 1 < polygon.length; i += 2) pts.push(`${polygon[i] * W},${polygon[i + 1] * H}`)
    return (
      <g key={key}>
        {pts.length ? <polygon points={pts.join(" ")} {...common} /> : <rect x={bbox[0] * W} y={bbox[1] * H} width={bbox[2] * W} height={bbox[3] * H} {...common} />}
        <text x={bbox[0] * W + 3} y={Math.max(14, bbox[1] * H - 4)} fontSize={fontSize} fontWeight={600}
          style={{ paintOrder: "stroke", stroke: "#000", strokeWidth: 3, fill: "#fff" }}>{caption}</text>
      </g>
    )
  }
  return (
    <div className="relative self-start leading-[0]">
      <img src={imageUrl} alt={frame.image} loading="lazy" className="h-auto w-full rounded-[3px] bg-graphite-950" />
      {p.width ? (
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 size-full" aria-hidden>
          {(p.boxes ?? []).map((b, i) => {
            const n = i + 1
            const removed = items.some((it) => it.kind === "remove" && it.box === n && picks[it.id] === "vlm")
            // A relabel taken (VLM or custom), or a removal answered with a custom class.
            const re = items.find((it) => it.box === n && taken(picks[it.id]) && (it.kind === "relabel" || (it.kind === "remove" && isCustom(picks[it.id]))))
            const cls = re ? (isCustom(picks[re.id]) ? String((picks[re.id] as { custom: unknown }).custom) : String(re.to)) : b.class
            const caption = `${n} ${cls}${re ? ` (was ${b.class})` : ""}${removed ? " ✕" : ""}`
            return shape(`b${n}`, b.bbox, b.polygon, cls, caption, { dashed: removed, hl: hl === n })
          })}
          {items.filter((it) => it.kind === "new_box" && it.bbox).map((it) => {
            const on = taken(picks[it.id])
            const cls = isCustom(picks[it.id]) ? String((picks[it.id] as { custom: unknown }).custom) : String(it.class)
            return shape(`n${it.id}`, it.bbox!, null, cls, `${it.box} new ${cls}`, { dashed: !on, hl: hl === it.box })
          })}
        </svg>
      ) : null}
    </div>
  )
}

