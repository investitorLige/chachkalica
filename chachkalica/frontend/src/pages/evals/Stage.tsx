import { useEffect, useRef, useState } from "react"
import { ChevronLeft, ChevronRight, Eye, EyeOff } from "lucide-react"
import { cn } from "@/lib/utils"
import type { Box } from "./evApi"

export type DrawnBox = { box: Box; color: string; label?: string; dashed?: boolean }

/**
 * One image with boxes drawn over it, fitted to the stage so the overlay
 * shares the image's exact pixels. Boxes are normalised centre-xywh, the way
 * the classic preview and hard-images endpoints send them.
 */
export function BoxStage({ src, alt, boxes, names, loading, onPrev, onNext, canPrev = true, canNext = true, note }: {
  src: string | null; alt: string; boxes: DrawnBox[]; names: boolean; loading?: boolean
  onPrev?: () => void; onNext?: () => void; canPrev?: boolean; canNext?: boolean; note?: React.ReactNode
}) {
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null)
  const [broken, setBroken] = useState(false)
  useEffect(() => { setBroken(false) }, [src])
  const stage = useRef<HTMLDivElement>(null)
  const [fit, setFit] = useState({ w: 0, h: 0 })
  useEffect(() => {
    const el = stage.current
    if (!el) return
    const ro = new ResizeObserver(() => setFit({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const W = natural?.w ?? 1000, H = natural?.h ?? 750
  const scale = fit.w && fit.h ? Math.min(fit.w / W, fit.h / H) : 0
  return (
    <div ref={stage} className="relative grid min-h-[320px] place-items-center overflow-hidden rounded-md border border-graphite-800 bg-black" style={{ height: "min(68vh, 760px, 75vw)" }}>
      {broken ? (
        <p className="text-[13px] text-state-err">This image could not be loaded.</p>
      ) : src ? (
        <div className="relative" style={{ width: W * scale, height: H * scale }}>
          <img key={src} src={src} alt={alt} draggable={false}
            onLoad={(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
            onError={() => setBroken(true)}
            className="absolute inset-0 h-full w-full object-contain" />
          {natural && (
            <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
              {boxes.map(({ box: b, color, dashed }, i) => {
                const r = { x: (b.cx - b.w / 2) * W, y: (b.cy - b.h / 2) * H, width: Math.max(b.w * W, 1), height: Math.max(b.h * H, 1) }
                return (
                  <g key={i}>
                    <rect {...r} fill="none" stroke="black" strokeOpacity={0.55} strokeWidth={4} vectorEffect="non-scaling-stroke" />
                    <rect {...r} fill="none" stroke={color} strokeWidth={2} strokeDasharray={dashed ? "6 4" : undefined} vectorEffect="non-scaling-stroke" />
                  </g>
                )
              })}
            </svg>
          )}
          {natural && names && boxes.map(({ box: b, color, label }, i) => label ? (
            <span key={i} className="num pointer-events-none absolute -translate-y-full whitespace-nowrap rounded-t-[2px] px-1 text-[10.5px] font-medium leading-[15px] text-black"
              style={{ left: `${Math.max(b.cx - b.w / 2, 0) * 100}%`, top: `${Math.max(b.cy - b.h / 2, 0.025) * 100}%`, background: color }}>
              {label}
            </span>
          ) : null)}
        </div>
      ) : null}
      {loading && <div className="pulse-run absolute left-3 top-3 h-1 w-16 rounded-full bg-fluoro" aria-label="Loading" />}
      {note && <div className="absolute bottom-2 left-2 rounded-[3px] bg-graphite-900/85 px-2 py-1 text-[12px] text-graphite-200">{note}</div>}
      {onPrev && (
        <button onClick={onPrev} disabled={!canPrev} aria-label="Previous image"
          className="absolute left-2 top-1/2 grid size-10 -translate-y-1/2 place-items-center rounded-full bg-graphite-850/75 text-foreground hover:bg-graphite-800 disabled:opacity-20">
          <ChevronLeft className="size-5" />
        </button>
      )}
      {onNext && (
        <button onClick={onNext} disabled={!canNext} aria-label="Next image"
          className="absolute right-2 top-1/2 grid size-10 -translate-y-1/2 place-items-center rounded-full bg-graphite-850/75 text-foreground hover:bg-graphite-800 disabled:opacity-20">
          <ChevronRight className="size-5" />
        </button>
      )}
    </div>
  )
}

export function Toggle({ on, onClick, k, disabled, children, title }: { on: boolean; onClick: () => void; k: string; disabled?: boolean; children: React.ReactNode; title?: string }) {
  return (
    <button onClick={onClick} disabled={disabled} aria-pressed={on} title={title ?? `${children} (${k})`}
      className={cn("flex items-center gap-1.5 rounded-[3px] px-2 py-1 disabled:opacity-40",
        on ? "bg-graphite-800 text-foreground" : "text-graphite-400 hover:text-graphite-200")}>
      {on ? <Eye className="size-3.5" /> : <EyeOff className="size-3.5" />}{children}
      <kbd className="num rounded-[2px] border border-graphite-700 px-1 text-[10px] text-muted-foreground">{k}</kbd>
    </button>
  )
}

/** The confidence slider the viewers share. */
export function ConfidenceSlider({ value, onChange, step = 0.01 }: { value: number; onChange: (v: number) => void; step?: number }) {
  const digits = step < 0.01 ? 3 : 2
  return (
    <label className="flex min-w-56 items-center gap-3 text-[12.5px] text-muted-foreground">
      <span className="label font-bold uppercase tracking-[0.05em]">Confidence ≥</span>
      <input type="range" min={0} max={1} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))}
        className="h-1.5 flex-1 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" aria-label="Confidence threshold" />
      <span className="num w-12 text-right text-[14px] text-foreground">{value.toFixed(digits)}</span>
    </label>
  )
}

/**
 * Every prediction's confidence as a tick on a 0–1 axis, with the cut: what
 * the slider hides is left of the tape.
 */
export function ConfidenceTicks({ scores, cut }: { scores: number[]; cut: number }) {
  return (
    <div className="relative h-7 rounded-[3px] bg-graphite-950" role="img" aria-label={`${scores.length} predictions by confidence; ${scores.filter((s) => s >= cut).length} at or above ${cut.toFixed(2)}`}>
      {scores.map((s, i) => (
        <span key={i} className={cn("absolute top-1.5 h-4 w-px", s >= cut ? "bg-chart-2" : "bg-graphite-600")} style={{ left: `${Math.min(Math.max(s, 0), 1) * 100}%` }} />
      ))}
      <span className="absolute inset-y-0 w-[5px] -translate-x-1/2" style={{ left: `${cut * 100}%`, background: "linear-gradient(90deg, var(--fluoro) 0 1px, var(--tape) 1px 4px, var(--fluoro) 4px 5px)" }} />
      <span className="num absolute -bottom-4 left-0 text-[10px] text-muted-foreground">0</span>
      <span className="num absolute -bottom-4 right-0 text-[10px] text-muted-foreground">1</span>
    </div>
  )
}

export function Legend({ items }: { items: [string, string, boolean?][] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] text-graphite-200">
      {items.map(([color, label, dashed]) => (
        <li key={label} className="flex items-center gap-2">
          <span className={cn("size-3 rounded-[2px] border-2", dashed && "border-dashed")} style={{ borderColor: color }} />{label}
        </li>
      ))}
    </ul>
  )
}

/** Index arrows, Home/End, ⇧ for 10; ignores typing in inputs and open dialogs. */
export function useStepKeys(step: (d: number) => void, jump: (where: "first" | "last") => void, extra?: Record<string, () => void>) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t.closest("input, textarea, select, [role=dialog]") || e.metaKey || e.ctrlKey || e.altKey) return
      const k = e.key
      if (k === "ArrowRight" || k === "j") { e.preventDefault(); step(e.shiftKey ? 10 : 1) }
      else if (k === "ArrowLeft" || k === "k") { e.preventDefault(); step(e.shiftKey ? -10 : -1) }
      else if (k === "Home") { e.preventDefault(); jump("first") }
      else if (k === "End") { e.preventDefault(); jump("last") }
      else if (extra && extra[k.toLowerCase()]) extra[k.toLowerCase()]()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [step, jump, extra])
}

/** Go-to-image box: 1-based in the input, 0-based out. */
export function JumpBox({ index, count, go }: { index: number; count: number; go: (i: number) => void }) {
  const [v, setV] = useState(String(index + 1))
  useEffect(() => setV(String(index + 1)), [index])
  return (
    <form className="flex items-center gap-2" onSubmit={(e) => { e.preventDefault(); const n = Number.parseInt(v, 10); if (n >= 1) go(Math.min(n, count) - 1) }}>
      <span className="label text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">Image</span>
      <input value={v} onChange={(e) => setV(e.target.value)} inputMode="numeric" aria-label="Go to image number"
        className="num h-7 w-20 rounded-md border border-input bg-transparent px-2 text-[12.5px] outline-none focus-visible:border-fluoro focus-visible:ring-[3px] focus-visible:ring-fluoro/50" />
      <span className="num text-[12.5px] text-muted-foreground">of {count.toLocaleString()}</span>
    </form>
  )
}

export function SideHeading({ children }: { children: React.ReactNode }) {
  return <h2 className="label mb-1.5 text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">{children}</h2>
}
