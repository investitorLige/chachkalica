import { useId, useMemo, useState } from "react"
import { DragBand, fitY, niceTicks, svgPoint, tickFmt, useSpanZoom, ZoomFrame } from "@/components/visual/zoom"

export type Series = {
  label: string
  color: string
  pts: { x: number; y: number | null; n?: number }[]
  /** 95% band around the line, same x as pts. */
  band?: { x: number; lo: number | null; hi: number | null }[]
  /** One marked point (e.g. where the eval was actually scored). */
  marker?: { x: number; y: number | null }
  dashed?: boolean
}

const W = 520, H = 230, PL = 40, PR = 10, PT = 8, PB = 24

/**
 * Several series on one 0–1 metric axis, hand-drawn so each keeps its own x
 * grid. Drag across to zoom into an x range (y refits), double-click to go
 * back; hover shows every series' value at the nearest x.
 */
export function LineSvg({ series, xDomain, xLog, xFmt, xLabel, ariaLabel, refX }: {
  series: Series[]; xDomain: [number, number]; xLog?: boolean; xFmt?: (v: number) => string; xLabel: string; ariaLabel: string; refX?: number
}) {
  const zoom = useSpanZoom()
  const [hx, setHx] = useState<number | null>(null)
  const clip = `ln-clip-${useId().replace(/:/g, "")}`
  const t = (v: number) => (xLog ? Math.log10(Math.max(v, 1e-9)) : v)
  const ut = (v: number) => (xLog ? 10 ** v : v)
  const full: [number, number] = [t(xDomain[0]), t(xDomain[1])]
  const [x0, x1] = zoom.span ?? full
  const yRange = useMemo(() => {
    if (!zoom.span) return [0, 1] as [number, number]
    const vs: number[] = []
    for (const s of series) for (const p of s.pts) if (p.y != null && t(p.x) >= x0 && t(p.x) <= x1) vs.push(p.y)
    return fitY(vs, [0, 1]) ?? [0, 1]
  }, [series, zoom.span, x0, x1]) // eslint-disable-line react-hooks/exhaustive-deps
  const [y0, y1] = yRange
  const sx = (v: number) => PL + ((t(v) - x0) / (x1 - x0 || 1)) * (W - PL - PR)
  const sy = (v: number) => PT + (1 - (v - y0) / (y1 - y0 || 1)) * (H - PT - PB)
  const inv = (px: number) => Math.min(x1, Math.max(x0, x0 + ((px - PL) / (W - PL - PR)) * (x1 - x0)))
  const yf = tickFmt(y1 - y0)
  const yTicks = zoom.span ? niceTicks(y0, y1, 4).ticks : [0, 0.25, 0.5, 0.75, 1]
  const xTicks = xLog
    ? Array.from({ length: Math.floor(x1) - Math.ceil(x0) + 1 }, (_, k) => Math.ceil(x0) + k)
    : niceTicks(x0, x1, 5).ticks
  const fmt = xFmt ?? tickFmt(x1 - x0, 1)
  const path = (pts: { x: number; y: number | null }[]) => {
    let d = "", pen = false
    for (const p of pts) {
      if (p.y == null || !Number.isFinite(p.y)) { pen = false; continue }
      d += `${pen ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`
      pen = true
    }
    return d
  }
  const area = (band: NonNullable<Series["band"]>) => {
    const ok = band.filter((b) => b.lo != null && b.hi != null)
    if (ok.length < 2) return ""
    return `M${ok.map((b) => `${sx(b.x).toFixed(1)},${sy(b.hi!).toFixed(1)}`).join("L")}L${[...ok].reverse().map((b) => `${sx(b.x).toFixed(1)},${sy(b.lo!).toFixed(1)}`).join("L")}Z`
  }
  const near = hx == null ? [] : series.map((s) => {
    let best: Series["pts"][number] | null = null
    for (const p of s.pts) if (p.y != null && (!best || Math.abs(t(p.x) - hx) < Math.abs(t(best.x) - hx))) best = p
    return { s, p: best }
  })
  const hpx = hx == null ? 0 : PL + ((hx - x0) / (x1 - x0 || 1)) * (W - PL - PR)

  return (
    <ZoomFrame zoomed={zoom.span != null} onReset={zoom.reset}>
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-56 w-full cursor-crosshair" role="img" aria-label={ariaLabel}
          onMouseDown={(e) => zoom.down(inv(svgPoint(e).x), e.clientX)}
          onMouseMove={(e) => { const v = inv(svgPoint(e).x); setHx(v); if (zoom.dragging) zoom.move(v, e.clientX) }}
          onMouseUp={zoom.up} onMouseLeave={() => { zoom.cancel(); setHx(null) }}>
          <defs><clipPath id={clip}><rect x={PL} y={PT - 4} width={W - PL - PR} height={H - PT - PB + 6} /></clipPath></defs>
          {yTicks.map((ty) => (
            <g key={`y${ty}`}>
              <line x1={PL} x2={W - PR} y1={sy(ty)} y2={sy(ty)} stroke="var(--graphite-800)" />
              <text x={PL - 5} y={sy(ty) + 3} textAnchor="end" fontSize="10" fill="var(--graphite-400)" fontFamily="JetBrains Mono">{yf(ty)}</text>
            </g>
          ))}
          {xTicks.map((tx) => (
            <text key={`x${tx}`} x={PL + ((tx - x0) / (x1 - x0 || 1)) * (W - PL - PR)} y={H - 8} textAnchor="middle" fontSize="10" fill="var(--graphite-400)" fontFamily="JetBrains Mono">
              {fmt(ut(tx))}
            </text>
          ))}
          <text x={W - PR} y={H - 0.5} textAnchor="end" fontSize="9.5" fill="var(--graphite-400)">{xLabel} →</text>
          <g clipPath={`url(#${clip})`}>
            {refX != null && <line x1={sx(refX)} x2={sx(refX)} y1={PT} y2={H - PB} stroke="var(--tape)" strokeWidth={2} />}
            {series.map((s, i) => s.band && <path key={`b${i}`} d={area(s.band)} fill={s.color} fillOpacity={0.12} />)}
            {series.map((s, i) => (
              <path key={i} d={path(s.pts)} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeDasharray={s.dashed ? "5 4" : undefined} />
            ))}
            {series.map((s, i) => s.marker && s.marker.y != null && (
              <circle key={`m${i}`} cx={sx(s.marker.x)} cy={sy(s.marker.y)} r={5} fill={s.color} stroke="var(--graphite-900)" strokeWidth={2} />
            ))}
            {hx != null && !zoom.dragging && <line x1={hpx} x2={hpx} y1={PT} y2={H - PB} stroke="var(--graphite-600)" />}
          </g>
          {zoom.drag && <DragBand x1={PL + ((zoom.drag[0] - x0) / (x1 - x0 || 1)) * (W - PL - PR)} x2={PL + ((zoom.drag[1] - x0) / (x1 - x0 || 1)) * (W - PL - PR)} top={PT} bottom={H - PB} />}
        </svg>
        {hx != null && !zoom.dragging && near.some((r) => r.p) && (
          <div className="pointer-events-none absolute top-1 z-10 min-w-36 rounded-[3px] border border-graphite-700 bg-graphite-850 px-2 py-1.5 text-[11.5px] shadow-lg"
            style={{ left: `${(hpx / W) * 100}%`, transform: hpx > W / 2 ? "translateX(calc(-100% - 8px))" : "translateX(8px)" }}>
            <div className="num mb-0.5 text-muted-foreground">{xLabel} {fmt(ut(hx))}</div>
            {near.map(({ s, p }, i) => p && (
              <div key={i} className="flex items-center gap-2">
                <span className="h-0.5 w-3 shrink-0 rounded-full" style={{ background: s.color }} />
                <span className="max-w-48 truncate text-graphite-200">{s.label}</span>
                <span className="num ml-auto pl-2 text-foreground">{p.y == null ? "—" : p.y.toFixed(3)}</span>
                {p.n != null && <span className="num text-muted-foreground">n={p.n}</span>}
              </div>
            ))}
          </div>
        )}
      </div>
    </ZoomFrame>
  )
}

export function SeriesLegend({ series }: { series: { label: string; color: string }[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 px-1 text-[12px] text-muted-foreground">
      {series.map((s, i) => (
        <li key={i} className="flex items-center gap-1.5"><span aria-hidden className="h-0.5 w-3 rounded-full" style={{ background: s.color }} />{s.label}</li>
      ))}
    </ul>
  )
}
