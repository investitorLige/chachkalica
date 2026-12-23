import { useRef, useState } from "react"
import { ZoomOut } from "lucide-react"
import { cn } from "@/lib/utils"

/**
 * Drag-to-zoom for the console's charts: drag across the plot to zoom into
 * that x range, the y axis refits to what is left, double-click (or the
 * button) goes back. A press without a drag stays a click.
 */

export type Span = [number, number]

export const MIN_DRAG_PX = 6

/** A round step (1, 2, 2.5 or 5 × 10ⁿ) at least `raw`. */
export function niceStep(raw: number): number {
  if (!(raw > 0)) return 1
  const p = 10 ** Math.floor(Math.log10(raw))
  for (const m of [1, 2, 2.5, 5]) if (m * p >= raw * (1 - 1e-9)) return m * p
  return 10 * p
}

/** Decimals needed to print multiples of `step` exactly. */
export function stepDecimals(step: number): number {
  for (let d = 0; d < 8; d++) if (Math.abs(Math.round(step * 10 ** d) - step * 10 ** d) < 1e-6) return d
  return 8
}

/** Round ticks inside [lo, hi], about `n` intervals apart. */
export function niceTicks(lo: number, hi: number, n = 4): { ticks: number[]; step: number } {
  const step = niceStep((hi - lo) / n)
  const ticks: number[] = []
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) ticks.push(+v.toFixed(10))
  return { ticks, step }
}

/** The y range that fits `values`, padded and snapped to round ticks, kept inside `bounds` when given. */
export function fitY(values: number[], bounds?: Span): Span | undefined {
  const vs = values.filter(Number.isFinite)
  if (!vs.length) return undefined
  let lo = Math.min(...vs), hi = Math.max(...vs)
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.05
  lo -= pad; hi += pad
  const step = niceStep((hi - lo) / 4)
  lo = Math.floor(lo / step + 1e-9) * step
  hi = Math.ceil(hi / step - 1e-9) * step
  if (bounds) { lo = Math.max(bounds[0], lo); hi = Math.min(bounds[1], hi) }
  return [+lo.toFixed(10), +hi.toFixed(10)]
}

/** Tick text with as many decimals as round ticks over `span` need (never fewer than `base`). */
export function tickFmt(span: number, base = 2): (v: number) => string {
  const d = Math.max(base, stepDecimals(niceStep(span / 4)))
  return (v: number) => v.toFixed(d)
}

/**
 * Zoom state for a hand-drawn SVG chart. Feed it pointer positions in data
 * units (`at` maps an event to one); `px` is the same event's screen x, used
 * to tell a drag from a click.
 */
export function useSpanZoom() {
  const [span, setSpan] = useState<Span | null>(null)
  const [drag, setDrag] = useState<{ a: number; b: number; pa: number; pb: number } | null>(null)
  const dragged = useRef(false)
  return {
    span,
    drag: drag && Math.abs(drag.pb - drag.pa) >= MIN_DRAG_PX ? ([Math.min(drag.a, drag.b), Math.max(drag.a, drag.b)] as Span) : null,
    dragging: drag != null,
    reset: () => setSpan(null),
    down(v: number, px: number) { dragged.current = false; setDrag({ a: v, b: v, pa: px, pb: px }) },
    move(v: number, px: number) { setDrag((d) => (d ? { ...d, b: v, pb: px } : d)) },
    up() {
      if (drag && Math.abs(drag.pb - drag.pa) >= MIN_DRAG_PX && drag.a !== drag.b) {
        dragged.current = true
        setSpan([Math.min(drag.a, drag.b), Math.max(drag.a, drag.b)])
      }
      setDrag(null)
    },
    cancel() { setDrag(null) },
    /** True once after a drag finished, so the click that follows it is ignored. */
    consumeDrag() { const d = dragged.current; dragged.current = false; return d },
  }
}

/** Pointer position in an SVG's own user units (works with viewBox scaling). */
export function svgPoint(e: React.MouseEvent<SVGSVGElement | SVGElement>): { x: number; y: number } {
  const svg = (e.currentTarget as SVGElement).ownerSVGElement ?? (e.currentTarget as SVGSVGElement)
  const m = svg.getScreenCTM()
  if (!m) return { x: 0, y: 0 }
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse())
  return { x: p.x, y: p.y }
}

/**
 * Wraps a zoomable chart: blocks text selection while dragging, resets on
 * double-click, and shows a "Reset zoom" button once zoomed (a hint before).
 */
export function ZoomFrame({ zoomed, onReset, className, children }: { zoomed: boolean; onReset: () => void; className?: string; children: React.ReactNode }) {
  return (
    <div className={cn("group/zoom relative select-none", className)} onDoubleClick={zoomed ? onReset : undefined}>
      {children}
      {zoomed ? (
        <button type="button" onClick={onReset} onDoubleClick={(e) => e.stopPropagation()}
          className="absolute right-1 top-0 z-10 flex items-center gap-1 rounded-[3px] border border-graphite-700 bg-graphite-850/90 px-1.5 py-0.5 text-[11px] text-graphite-200 hover:text-foreground">
          <ZoomOut className="size-3" /> Reset zoom
        </button>
      ) : (
        <span aria-hidden className="pointer-events-none absolute right-1 top-0 z-10 text-[10.5px] text-muted-foreground opacity-0 transition-opacity group-hover/zoom:opacity-100">
          drag to zoom
        </span>
      )}
    </div>
  )
}

/** A rect over the dragged x range of a hand-drawn chart. */
export function DragBand({ x1, x2, top, bottom }: { x1: number; x2: number; top: number; bottom: number }) {
  return <rect x={Math.min(x1, x2)} y={top} width={Math.abs(x2 - x1)} height={bottom - top} fill="var(--fluoro)" fillOpacity={0.12} stroke="var(--fluoro)" strokeOpacity={0.6} pointerEvents="none" />
}
