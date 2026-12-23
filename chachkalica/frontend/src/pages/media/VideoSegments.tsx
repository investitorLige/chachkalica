import { useCallback, useEffect, useRef, useState } from "react"
import { useBlocker, useParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, Play, Trash2, CornerDownLeft } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { useNav } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { HoverLayer, useHover } from "@/components/visual/Hover"
import { clock, seriesColor } from "@/pages/videos/veaApi"
import { Kbd, Missing, typing, VideoStage, type StageHandle } from "./Player"
import { PANEL, resourceRoute, type Segment, type SegmentsCtx } from "./mediaApi"

const OTHER = "__other"
const round = (t: number) => Math.round(t * 1000) / 1000
const sortSegs = (s: Segment[]) => [...s].sort((a, b) => a.start - b.start || a.end - b.end)

/**
 * "Mark incidents" for one clip (classic `videos/video/<pk>/segments/`): a
 * timeline editor for its VideoSegment rows. Everything is edited locally and
 * saved in one POST that replaces the clip's whole set through the classic
 * view, so a half-finished edit never reaches the database and the rules
 * live in one place. Leaving with unsaved changes asks first.
 */
export function VideoSegments() {
  const { pk = "" } = useParams()
  const q = useQuery({
    queryKey: ["media-segments", pk],
    queryFn: () => api.get<SegmentsCtx>(`/api/media/videos/${pk}/segments`),
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return <HoverLayer><Editor key={q.data.pk} ctx={q.data} /></HoverLayer>
}

function Editor({ ctx }: { ctx: SegmentsCtx }) {
  const { data: areas } = useNav()
  const qc = useQueryClient()
  const stage = useRef<StageHandle>(null)
  const [segments, setSegments] = useState<Segment[]>(ctx.segments)
  const [complete, setComplete] = useState(ctx.incidents_marked)
  const [dirty, setDirty] = useState(false)
  const [status, setStatus] = useState<{ text: string; error?: boolean } | null>(null)
  const [cls, setCls] = useState(ctx.classes[0] ?? OTHER)
  const [other, setOther] = useState("")
  const [pendingIn, setPendingIn] = useState<number | null>(null)
  const [pendingOut, setPendingOut] = useState<number | null>(null)
  const [t, setT] = useState(0)
  const [duration, setDuration] = useState(0)
  const classes = ctx.classes

  const colorFor = (label: string) => { const i = classes.indexOf(label); return i >= 0 && i < 8 ? seriesColor(i) : "var(--graphite-400)" }
  const video = () => stage.current?.video ?? null
  const now = () => video()?.currentTime ?? 0
  const change = (next: Segment[]) => { setSegments(sortSegs(next)); setDirty(true); setStatus({ text: "unsaved changes" }) }
  const currentClass = () => (cls === OTHER ? other.trim() : cls)

  const setIn = useCallback(() => {
    const at = now()
    setPendingIn(at)
    setPendingOut((o) => (o != null && o <= at ? null : o))
  }, [])
  const setOut = useCallback(() => setPendingOut(now()), [])
  const add = () => {
    const label = currentClass()
    if (!label) return setStatus({ text: "Choose a class first.", error: true })
    if (pendingIn == null) return setStatus({ text: "Press I where the incident starts.", error: true })
    const end = pendingOut ?? now()
    if (end <= pendingIn) return setStatus({ text: "The end must be after the start.", error: true })
    change([...segments, { label, start: round(pendingIn), end: round(end), note: "" }])
    setPendingIn(null)
    setPendingOut(null)
  }
  const addRef = useRef(add)
  addRef.current = add

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return
      const v = video()
      if (!v) return
      const k = e.key
      if (k === "i" || k === "I") setIn()
      else if (k === "o" || k === "O") setOut()
      else if (k === "Enter") addRef.current()
      else if (k === ",") v.currentTime = Math.max(0, v.currentTime - 0.1)
      else if (k === ".") v.currentTime = Math.min(v.duration || 0, v.currentTime + 0.1)
      else if (k === " " && e.target !== v) { if (v.paused) v.play().catch(() => {}); else v.pause() }
      else return
      e.preventDefault()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [setIn, setOut])

  // Leaving with unsaved changes asks first, in the app and out of it.
  useEffect(() => {
    if (!dirty) return
    const h = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = "" }
    window.addEventListener("beforeunload", h)
    return () => window.removeEventListener("beforeunload", h)
  }, [dirty])
  const blocker = useBlocker(({ currentLocation, nextLocation }) => dirty && currentLocation.pathname !== nextLocation.pathname)
  useEffect(() => {
    if (blocker.state !== "blocked") return
    if (window.confirm("Leave without saving the incidents you changed?")) blocker.proceed()
    else blocker.reset()
  }, [blocker])

  const save = useMutation({
    mutationFn: () => api.post<{ segments: Segment[]; complete: boolean }>(`/api/media/videos/${ctx.pk}/segments`, { segments, complete }),
    onMutate: () => setStatus({ text: "saving…" }),
    onSuccess: (res) => {
      setSegments(res.segments)
      setComplete(res.complete)
      setDirty(false)
      const n = res.segments.length
      const text = `saved: ${n} incident${n === 1 ? "" : "s"}${res.complete ? ", clip complete" : ", clip not marked complete yet"}`
      setStatus({ text })
      toast.success(text)
      qc.setQueryData(["media-segments", String(ctx.pk)], { ...ctx, segments: res.segments, incidents_marked: res.complete })
      qc.invalidateQueries({ queryKey: ["resource", "videos.video"] })
    },
    onError: (e: Error) => setStatus({ text: e.message, error: true }),
  })

  const seek = (s: number, play = false) => { const v = video(); if (!v) return; v.currentTime = Math.max(0, s); if (play) v.play().catch(() => {}) }
  const span = duration || Math.max(1, ...segments.map((s) => s.end))

  return (
    <>
      <PageHeader
        title="Mark incidents"
        crumbs={[{ label: "Video", to: "/video" }, { label: "Videos", to: resourceRoute(areas, "videos.video", "video") }, { label: ctx.name, to: resourceRoute(areas, "videos.video", "video", ctx.pk) }, { label: "Mark incidents" }]}
        meta={
          <>
            <span className="text-graphite-200">{ctx.name}</span>
            <span className="num">{segments.length} incident{segments.length === 1 ? "" : "s"}</span>
            {ctx.incidents_marked && <span className="text-state-ok">all marked</span>}
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={classicUrl(ctx.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button size="sm" disabled={!ctx.can_change || save.isPending} onClick={() => save.mutate()}>Save</Button>
          </>
        }
      />

      <div className="flex max-w-[1100px] flex-col gap-3">
        {ctx.negative && (
          <div role="note" className="rounded-md border border-state-warn/40 bg-state-warn/5 px-4 py-2.5 text-[13px] text-graphite-200">
            <strong className="text-state-warn">This clip is marked negative.</strong> It already counts as "nothing happens"; segments on it are ignored by video evals.
          </div>
        )}
        <p className="max-w-[90ch] text-[12.5px] leading-relaxed text-muted-foreground">
          Mark every stretch where something a model should alert on is happening. Play or scrub to where it starts and press <Kbd>I</Kbd>, to where it ends and press <Kbd>O</Kbd>,
          then <Kbd>Enter</Kbd> to add it with the selected class. <Kbd>,</Kbd> / <Kbd>.</Kbd> step 0.1 s, <Kbd>Space</Kbd> plays and pauses.
          Video evals score alerts against these once <em>all incidents marked</em> is ticked: until then an unmarked incident would count as a false alarm.
        </p>
        {!ctx.can_change && <Missing>You may not edit this video. You can play it and look at its incidents.</Missing>}
        {!ctx.exists && <Missing>The file for this video is not on disk.</Missing>}

        <VideoStage ref={stage} src={classicUrl(ctx.urls.stream)} label={`Video ${ctx.name}`} videoClassName="max-h-[60vh]"
          onTime={(time) => {
            const r = Math.round(time * 10) / 10
            setT((p) => (p === r ? p : r))
            const d = video()?.duration
            if (d && Number.isFinite(d)) setDuration((p) => (p === d ? p : d))
          }} />

        <Timeline segments={segments} span={span} t={t} pendingIn={pendingIn} pendingEnd={pendingIn != null ? (pendingOut ?? t) : null}
          colorFor={colorFor} onSeek={(s) => seek(s)} duration={duration} />

        <div className={cn(PANEL, "flex flex-wrap items-center gap-x-3 gap-y-2 px-3.5 py-2.5 text-[12.5px]")}>
          <span className="num min-w-[130px] text-[13.5px] text-foreground">{clock(t)} <span className="text-muted-foreground">/ {clock(duration)}</span></span>
          <label className="flex items-center gap-2">
            <span className="text-muted-foreground">Class</span>
            <select value={cls} onChange={(e) => setCls(e.target.value)} className="h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]">
              {classes.map((c) => <option key={c} value={c}>{c}</option>)}
              <option value={OTHER}>other…</option>
            </select>
          </label>
          {cls === OTHER && (
            <input autoFocus={classes.length > 0} value={other} onChange={(e) => setOther(e.target.value)} placeholder="class name" aria-label="Class name"
              className="h-8 w-36 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]" />
          )}
          <Button variant="outline" size="sm" onClick={setIn}>In <Kbd>I</Kbd></Button>
          <Button variant="outline" size="sm" onClick={setOut}>Out <Kbd>O</Kbd></Button>
          <span className="num min-w-[110px] text-graphite-200">{pendingIn == null && pendingOut == null ? "—" : `${clock(pendingIn)} → ${clock(pendingOut)}`}</span>
          <Button variant="outline" size="sm" onClick={add}><CornerDownLeft className="size-3.5" />Add <Kbd>Enter</Kbd></Button>
        </div>

        <div className={cn(PANEL, "overflow-x-auto")}>
          <table className="w-full min-w-[720px] border-collapse text-[12.5px]" aria-label="Incidents">
            <thead>
              <tr className="label text-left text-[12px] font-semibold uppercase tracking-[0.04em] text-muted-foreground">
                <th className="border-b border-graphite-800 px-3 py-2">Class</th>
                <th className="border-b border-graphite-800 px-3 py-2">Start (s)</th>
                <th className="border-b border-graphite-800 px-3 py-2">End (s)</th>
                <th className="border-b border-graphite-800 px-3 py-2 text-right">Length</th>
                <th className="w-full border-b border-graphite-800 px-3 py-2">Note</th>
                <th className="border-b border-graphite-800 px-3 py-2"><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {!segments.length ? (
                <tr><td colSpan={6} className="px-3 py-6 text-center text-muted-foreground">No incidents marked yet.</td></tr>
              ) : segments.map((s, i) => {
                const set = (patch: Partial<Segment>) => change(segments.map((x, j) => (j === i ? { ...x, ...patch } : x)))
                const names = classes.includes(s.label) || !s.label ? classes : [...classes, s.label]
                return (
                  <tr key={`${i}-${s.start}-${s.end}`} className="border-b border-graphite-850 last:border-0">
                    <td className="px-3 py-1.5">
                      <span className="flex items-center gap-2">
                        <span aria-hidden className="size-2.5 shrink-0 rounded-[2px]" style={{ background: colorFor(s.label) }} />
                        <select value={s.label} onChange={(e) => set({ label: e.target.value })} aria-label={`Class of incident ${i + 1}`}
                          className="h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12.5px]">
                          {names.map((n) => <option key={n} value={n}>{n}</option>)}
                        </select>
                      </span>
                    </td>
                    {(["start", "end"] as const).map((f) => (
                      <td key={f} className="px-3 py-1.5">
                        <span className="flex items-center gap-1">
                          <TimeInput value={s[f]} label={`${f} of incident ${i + 1}`} onCommit={(v) => set({ [f]: round(v) })} />
                          <Button variant="ghost" size="sm" className="h-7 px-1.5 text-[11.5px]" title="set to now" onClick={() => set({ [f]: round(now()) })}>now</Button>
                        </span>
                      </td>
                    ))}
                    <td className="num px-3 py-1.5 text-right">{(s.end - s.start).toFixed(1)} s</td>
                    <td className="px-3 py-1.5">
                      <NoteInput value={s.note} label={`Note on incident ${i + 1}`} onCommit={(note) => set({ note })} />
                    </td>
                    <td className="whitespace-nowrap px-3 py-1.5">
                      <Button variant="ghost" size="icon" className="size-7" aria-label={`Play incident ${i + 1}`} onClick={() => seek(s.start, true)}><Play className="size-3.5" /></Button>
                      <Button variant="ghost" size="icon" className="size-7 hover:text-state-err" aria-label={`Delete incident ${i + 1}`} onClick={() => change(segments.filter((_, j) => j !== i))}><Trash2 className="size-3.5" /></Button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[13px]">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={complete} onChange={(e) => { setComplete(e.target.checked); setDirty(true); setStatus({ text: "unsaved changes" }) }} className="accent-[var(--fluoro)]" />
            All incidents in this clip are marked
          </label>
          <Button size="sm" disabled={!ctx.can_change || save.isPending} onClick={() => save.mutate()}>Save</Button>
          {status && <span role="status" className={cn("text-[12.5px]", status.error ? "text-state-err" : dirty ? "text-state-warn" : "text-muted-foreground")}>{status.text}</span>}
        </div>
      </div>
    </>
  )
}

/** A number field that commits on change like the classic one (blur or Enter), not every keystroke. */
function TimeInput({ value, label, onCommit }: { value: number; label: string; onCommit: (v: number) => void }) {
  const [v, setV] = useState(String(value))
  useEffect(() => setV(String(value)), [value])
  const commit = () => { const n = parseFloat(v); const next = Number.isFinite(n) ? Math.max(0, n) : 0; if (next !== value) onCommit(next); else setV(String(value)) }
  return (
    <input type="number" step={0.1} min={0} value={v} aria-label={label} onChange={(e) => setV(e.target.value)} onBlur={commit}
      onKeyDown={(e) => { if (e.key === "Enter") commit() }}
      className="num h-7 w-[84px] rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12.5px]" />
  )
}

function NoteInput({ value, label, onCommit }: { value: string; label: string; onCommit: (v: string) => void }) {
  const [v, setV] = useState(value)
  useEffect(() => setV(value), [value])
  return (
    <input value={v} aria-label={label} onChange={(e) => setV(e.target.value)} onBlur={() => { if (v !== value) onCommit(v) }}
      onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur() }}
      className="h-7 w-full min-w-[160px] rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12.5px]" />
  )
}

function Timeline({ segments, span, t, pendingIn, pendingEnd, colorFor, onSeek, duration }: {
  segments: Segment[]; span: number; t: number; pendingIn: number | null; pendingEnd: number | null
  colorFor: (label: string) => string; onSeek: (s: number) => void; duration: number
}) {
  const hover = useHover()
  const x = (s: number) => (1000 * s) / span
  const w = (a: number, b: number) => Math.max(1.5, (1000 * (b - a)) / span)
  const at = (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (duration || span)
  }
  return (
    <div>
      <div role="slider" tabIndex={0} aria-label="Clip timeline" aria-valuemin={0} aria-valuemax={span} aria-valuenow={t}
        className="relative h-[46px] cursor-pointer rounded-[3px] border border-graphite-800 bg-graphite-950 outline-none focus-visible:ring-2 focus-visible:ring-fluoro"
        onClick={(e) => onSeek(at(e))}
        onKeyDown={(e) => { if (e.key === "ArrowRight") { onSeek(t + 1); e.preventDefault() } if (e.key === "ArrowLeft") { onSeek(Math.max(0, t - 1)); e.preventDefault() } }}
        onMouseMove={(e) => {
          const s = at(e)
          const hit = segments.find((g) => s >= g.start && s <= g.end)
          hover.show(e, <><div className="num">{clock(s)}</div>{hit && <div>{hit.label} <span className="num text-muted-foreground">{clock(hit.start)}–{clock(hit.end)}</span></div>}</>)
        }}
        onMouseLeave={hover.hide}>
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" className="absolute inset-0 size-full">
          {segments.map((s, i) => <rect key={i} x={x(s.start)} y={10} height={80} width={w(s.start, s.end)} fill={colorFor(s.label)} opacity={0.8} />)}
          {pendingIn != null && pendingEnd != null && pendingEnd > pendingIn && (
            <rect x={x(pendingIn)} y={0} height={100} width={w(pendingIn, pendingEnd)} fill="var(--tape)" opacity={0.3} />
          )}
          <line x1={x(t)} x2={x(t)} y1={0} y2={100} stroke="var(--foreground)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
        </svg>
      </div>
      <div className="num mt-1 flex justify-between text-[10.5px] text-muted-foreground"><span>0:00</span><span>{duration ? clock(duration) : ""}</span></div>
    </div>
  )
}
