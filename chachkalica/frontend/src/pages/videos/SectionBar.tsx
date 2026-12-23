import { useEffect, useMemo, useState } from "react"
import { useSearchParams } from "react-router"
import { X } from "lucide-react"
import { cn } from "@/lib/utils"
import type { ClipRef } from "./veaApi"

const field = "h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12px] text-foreground"
const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a)
const lcm = (xs: number[]) => xs.reduce((a, b) => (a * b) / gcd(a, b), 1)
/** A clip's group: its name up to " · " (``pistol · PAH1_…`` → ``pistol``). */
const groupOf = (name: string) => (name.includes(" · ") ? name.split(" · ")[0] : "")

/** The same narrowing ``video_analytics.clip_filter`` does, to say how many clips are in. */
function matches(c: ClipRef, ids: Set<number> | null, q: string, kind: string) {
  if (ids && !ids.has(c.video_id)) return false
  if (q) { const parts = q.toLowerCase().split("|").map((s) => s.trim()).filter(Boolean); if (parts.length && !parts.some((p) => c.name.toLowerCase().includes(p))) return false }
  if (kind === "positive" && c.negative) return false
  if (kind === "negative" && !c.negative) return false
  return true
}

/**
 * Which part of a video eval the page scores: some of its clips (by group,
 * name, id, or one side of the negative mark) and at what frame stride. Lives
 * in the URL (``clips``, ``clip_q``, ``clip_kind``, ``stride``) and rides on
 * every data, sweep and search request, so the summary, the charts and the
 * rule search all describe the section alone. ``strides`` are the runs' own:
 * a stride must be a multiple of each, because thinning can only drop frames.
 */
export function SectionBar({ clips, strides }: { clips: ClipRef[]; strides: number[] }) {
  const [params, setParams] = useSearchParams()
  const q = params.get("clip_q") ?? ""
  const kind = params.get("clip_kind") ?? ""
  const stride = params.get("stride") ?? ""
  const ids = useMemo(() => {
    const raw = params.get("clips"); if (!raw) return null
    return new Set(raw.split(",").map(Number).filter(Number.isFinite))
  }, [params])
  const [text, setText] = useState(q)
  useEffect(() => setText(q), [q])

  const set = (k: string, v: string | null) => setParams((cur) => {
    const n = new URLSearchParams(cur)
    if (v) n.set(k, v); else n.delete(k)
    n.delete("clip") // an open clip may have left the section
    return n
  }, { replace: true })

  const groups = useMemo(() => {
    const m = new Map<string, number>()
    for (const c of clips) { const g = groupOf(c.name); if (g) m.set(g, (m.get(g) ?? 0) + 1) }
    return [...m.entries()]
  }, [clips])
  const base = lcm(strides.filter((s) => s > 0))
  const fps = clips.find((c) => c.fps)?.fps ?? null
  const strideChoices = [1, 2, 3, 4, 5, 10, 25].map((m) => base * m).filter((s, i, a) => s <= 250 && a.indexOf(s) === i)
  const mixed = new Set(strides).size > 1
  const inSection = clips.filter((c) => matches(c, ids, q, kind))
  const narrowed = ids || q || kind
  const groupToken = (g: string) => `${g} ·`
  const activeGroups = new Set(q.split("|").map((s) => s.trim()).filter((s) => s.endsWith(" ·")).map((s) => s.slice(0, -2)))
  const toggleGroup = (g: string) => {
    const tokens = q.split("|").map((s) => s.trim()).filter(Boolean)
    const t = groupToken(g)
    const next = tokens.includes(t) ? tokens.filter((x) => x !== t) : [...tokens, t]
    set("clip_q", next.join("|") || null)
  }
  const secs = (s: number) => (fps ? ` · ${(s / fps).toFixed(s / fps < 1 ? 2 : 1)} s` : "")

  return (
    <section aria-label="Section of the eval" className="mb-4 flex flex-col gap-2 rounded-md border border-graphite-800 bg-graphite-900/60 px-3 py-2.5 text-[12.5px]">
      <div className="flex flex-wrap items-center gap-2">
        <span className="label mr-1 text-[13px] font-bold uppercase tracking-[0.05em] text-foreground">Section</span>
        <div role="radiogroup" aria-label="Clips by negative mark" className="flex rounded-[3px] bg-graphite-950 p-0.5">
          {([["", "all clips"], ["positive", "not negative"], ["negative", "negative only"]] as const).map(([k, l]) => (
            <button key={k} role="radio" aria-checked={kind === k} onClick={() => set("clip_kind", k || null)}
              className={cn("rounded-[2px] px-2 py-0.5", kind === k ? "bg-graphite-700 text-foreground" : "text-graphite-200 hover:text-foreground")}>{l}</button>
          ))}
        </div>
        {groups.length > 1 && groups.map(([g, n]) => (
          <button key={g} aria-pressed={activeGroups.has(g)} onClick={() => toggleGroup(g)}
            className={cn("rounded-[3px] px-2 py-0.5", activeGroups.has(g) ? "band-v bg-graphite-800 pl-3 text-foreground" : "text-graphite-200 hover:bg-graphite-800")}>
            {g} <span className="num text-muted-foreground">{n}</span>
          </button>
        ))}
        <form onSubmit={(e) => { e.preventDefault(); set("clip_q", text.trim() || null) }} className="flex items-center gap-1">
          <input aria-label="Clip name contains" value={text} onChange={(e) => setText(e.target.value)} onBlur={() => text !== q && set("clip_q", text.trim() || null)}
            placeholder="name contains… (a|b)" className={cn(field, "w-48")} />
        </form>
        <select aria-label="Add one clip" value="" onChange={(e) => { const v = Number(e.target.value); if (!v) return; const next = new Set(ids ?? []); next.add(v); set("clips", [...next].join(",")) }} className={cn(field, "max-w-56")}>
          <option value="">only clip…</option>
          {clips.map((c) => <option key={c.video_id} value={c.video_id}>{c.name}{c.negative ? " (negative)" : ""}</option>)}
        </select>
        {ids && [...ids].map((id) => {
          const c = clips.find((x) => x.video_id === id)
          return (
            <span key={id} className="band-v inline-flex items-center gap-1 rounded-[3px] bg-graphite-800 py-0.5 pl-3 pr-1 text-foreground">
              {c?.name ?? `clip ${id}`}
              <button aria-label={`Remove ${c?.name ?? id}`} onClick={() => { const next = [...ids].filter((x) => x !== id); set("clips", next.join(",") || null) }} className="rounded-[2px] p-0.5 text-graphite-400 hover:bg-graphite-700 hover:text-foreground"><X className="size-3.5" /></button>
            </span>
          )
        })}
        {(narrowed || stride) && (
          <button onClick={() => setParams((cur) => { const n = new URLSearchParams(cur); for (const k of ["clips", "clip_q", "clip_kind", "stride", "clip"]) n.delete(k); return n }, { replace: true })}
            className="ml-auto text-graphite-200 underline underline-offset-4">Whole eval</button>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-2 text-muted-foreground">
        <label className="flex items-center gap-2">
          <span>Score every</span>
          <select aria-label="Frame stride" value={stride} onChange={(e) => set("stride", e.target.value || null)} className={cn(field, stride && "text-fluoro")}>
            <option value="">{mixed ? "as each run ran" : `${strides[0]} (as run)`}</option>
            {strideChoices.filter((s) => !(strides.length === 1 && s === strides[0])).map((s) => <option key={s} value={s}>{s}{secs(s)}</option>)}
          </select>
          <span>frames</span>
        </label>
        <span>
          <span className="num text-graphite-200">{inSection.length}</span> of <span className="num">{clips.length}</span> clips
          {" "}(<span className="num">{inSection.filter((c) => c.negative).length}</span> negative)
        </span>
        {stride && <span>· thinned from the stored frames, so nothing re-runs; a k-of-n window now spans {stride}-frame steps</span>}
        {!stride && mixed && <span className="text-state-warn">· the runs scored different strides ({strides.join(" vs ")}); pick a common one to compare them fairly</span>}
      </div>
    </section>
  )
}
