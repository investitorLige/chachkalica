import { useEffect, useId, useRef, useState } from "react"
import { useHover } from "@/components/visual/Hover"
import { DragBand, fitY, niceTicks, stepDecimals, useSpanZoom, ZoomFrame } from "@/components/visual/zoom"

export type Series = {
  key: string
  label: string
  color: string
  width?: number
  /** SVG stroke-dasharray, e.g. "5 3"; solid when left out. */
  dash?: string
  dots?: boolean
  /** null y = a gap in the line. */
  points: { x: number; y: number | null }[]
}

type Props = {
  series: Series[]
  x: [number, number]
  /** Upper y bound; auto from the data when left out. */
  yMax?: number
  xFmt?: (v: number) => string
  yFmt?: (v: number) => string
  xLabel: string
  yLabel: string
  height?: number
  /** Highlighted points, drawn over the lines (the current rule). */
  marks?: { x: number; y: number; color: string }[]
  tip: (s: number, i: number) => React.ReactNode
  onPick?: (s: number, i: number) => void
  ariaLabel: string
}

export function niceMax(v: number): number {
  if (v <= 0) return 1
  const p = 10 ** Math.floor(Math.log10(v))
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p
  return 10 * p
}

/**
 * A plain SVG line chart: pointer finds the nearest point across every series,
 * a click picks it. Sized to its container so text keeps its size.
 */
export function Plot({ series, x, yMax, xFmt = (v) => v.toFixed(2), yFmt = (v) => String(+v.toFixed(2)), xLabel, yLabel, height = 220, marks = [], tip, onPick, ariaLabel }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(600)
  const [hot, setHot] = useState<[number, number] | null>(null)
  const hover = useHover()
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setW(Math.max(240, e.contentRect.width)))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const L = 46, R = 20, T = 8, B = 38
  const zoom = useSpanZoom()
  const clip = `plot-clip-${useId().replace(/:/g, "")}`
  const xr: [number, number] = zoom.span ?? x
  const inX = (v: number) => v >= xr[0] && v <= xr[1]
  const ys = series.flatMap((s) => s.points.filter((p) => !zoom.span || inX(p.x)).map((p) => p.y).filter((v): v is number => v != null))
  const full = yMax ?? niceMax(Math.max(0, ...ys) * 1.05)
  const [bot, top] = (zoom.span && fitY(ys, [0, yMax ?? Infinity])) || [0, full]
  const sx = (v: number) => L + ((v - xr[0]) / (xr[1] - xr[0] || 1)) * (w - L - R)
  const sy = (v: number) => T + (1 - (v - bot) / (top - bot || 1)) * (height - T - B)
  const inv = (px: number) => Math.min(xr[1], Math.max(xr[0], xr[0] + ((px - L) / (w - L - R)) * (xr[1] - xr[0])))
  const yT = zoom.span ? niceTicks(bot, top, 4) : null
  const xT = zoom.span ? niceTicks(xr[0], xr[1], 5) : null
  const yTicks = yT?.ticks ?? [0, 0.25, 0.5, 0.75, 1].map((f) => bot + f * (top - bot))
  const xTicks = xT?.ticks ?? Array.from({ length: 6 }, (_, i) => xr[0] + (i / 5) * (xr[1] - xr[0]))
  // Zoomed in, the given format can print neighbouring ticks the same; fall back to plain numbers then.
  const distinct = (ticks: number[], f: (v: number) => string, t: { step: number } | null) =>
    !t || new Set(ticks.map(f)).size === ticks.length ? f : (v: number) => v.toFixed(stepDecimals(t.step))
  const xF = distinct(xTicks, xFmt, xT)
  const yF = distinct(yTicks, yFmt, yT)

  function nearest(e: React.MouseEvent<SVGSVGElement>): [number, number] | null {
    const r = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - r.left, py = e.clientY - r.top
    let best: [number, number] | null = null
    let bd = Infinity
    series.forEach((s, si) => s.points.forEach((p, pi) => {
      if (p.y == null || !inX(p.x)) return
      const d = (sx(p.x) - px) ** 2 + ((sy(p.y) - py) ** 2) * 0.35
      if (d < bd) { bd = d; best = [si, pi] }
    }))
    return bd < 60 ** 2 ? best : null
  }

  const hp = hot ? series[hot[0]]?.points[hot[1]] : null
  return (
    <div ref={ref} className="w-full">
      <div className="mb-0.5 pl-1 text-[11px] text-muted-foreground">↑ {yLabel}</div>
      <ZoomFrame zoomed={zoom.span != null} onReset={zoom.reset}>
      <svg width={w} height={height} role="img" aria-label={ariaLabel} className="cursor-crosshair"
        onMouseDown={(e) => zoom.down(inv(e.clientX - e.currentTarget.getBoundingClientRect().left), e.clientX)}
        onMouseUp={zoom.up}
        onMouseMove={(e) => {
          if (zoom.dragging) { zoom.move(inv(e.clientX - e.currentTarget.getBoundingClientRect().left), e.clientX); hover.hide(); return }
          const n = nearest(e)
          setHot(n)
          if (n) hover.show(e, tip(n[0], n[1]))
          else hover.hide()
        }}
        onMouseLeave={() => { setHot(null); hover.hide(); zoom.cancel() }}
        onClick={(e) => { if (zoom.consumeDrag()) return; const n = nearest(e); if (n && onPick) onPick(n[0], n[1]) }}>
        <defs><clipPath id={clip}><rect x={L - 7} y={T - 7} width={w - L - R + 14} height={height - T - B + 14} /></clipPath></defs>
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={L} x2={w - R} y1={sy(t)} y2={sy(t)} stroke="var(--graphite-800)" />
            <text x={L - 6} y={sy(t) + 3.5} textAnchor="end" fontSize="10.5" fill="var(--graphite-400)" fontFamily="JetBrains Mono">{yF(t)}</text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} x={sx(t)} y={height - B + 19} textAnchor="middle" fontSize="10.5" fill="var(--graphite-400)" fontFamily="JetBrains Mono">{xF(t)}</text>
        ))}
        <text x={w - R} y={height - 3} textAnchor="end" fontSize="11" fill="var(--graphite-400)">{xLabel} →</text>
        <g clipPath={`url(#${clip})`}>
        {series.map((s) => {
          // Split at gaps so a missing value is not bridged.
          const runs: string[] = []
          let cur: string[] = []
          for (const p of s.points) {
            if (p.y == null) { if (cur.length) runs.push(cur.join(" ")); cur = []; continue }
            cur.push(`${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
          }
          if (cur.length) runs.push(cur.join(" "))
          return (
            <g key={s.key}>
              {runs.map((pts, i) => <polyline key={i} points={pts} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeDasharray={s.dash} strokeLinejoin="round" />)}
              {s.dots && s.points.map((p, i) => p.y != null && <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={2.5} fill={s.color} />)}
            </g>
          )
        })}
        {marks.map((m, i) => <circle key={i} cx={sx(m.x)} cy={sy(m.y)} r={6} fill={m.color} stroke="var(--graphite-950)" strokeWidth={2.5} />)}
        {hp && hp.y != null && <circle cx={sx(hp.x)} cy={sy(hp.y)} r={4.5} fill="none" stroke="var(--foreground)" strokeWidth={1.5} />}
        </g>
        {zoom.drag && <DragBand x1={sx(zoom.drag[0])} x2={sx(zoom.drag[1])} top={T} bottom={height - B} />}
      </svg>
      </ZoomFrame>
    </div>
  )
}
