import { useMemo, useRef, useState } from "react"
import { ReferenceArea } from "recharts"
import { fitY, MIN_DRAG_PX, type Span } from "./zoom"

type RechartsState = { activeTooltipIndex?: unknown; activeIndex?: unknown } | null | undefined
type RechartsEvent = { clientX?: number } | undefined

/**
 * Drag-to-zoom for a recharts chart, by data index, so it works for numeric
 * and category axes alike. Render `view` instead of `data`, spread
 * `chartProps` on the chart, put `area` inside it, and use `xDomain` /
 * `yDomain` when they are set.
 */
export function useRechartsZoom<T extends object>(data: T[], opts: { x: keyof T & string; y: (keyof T & string)[]; yBounds?: Span }) {
  const [span, setSpan] = useState<Span | null>(null)
  const [drag, setDrag] = useState<{ a: number; b: number; pa: number; pb: number } | null>(null)
  const dragged = useRef(false)
  const valid = span && span[1] < data.length && span[1] - span[0] >= 1 ? span : null
  const offset = valid ? valid[0] : 0
  const view = useMemo(() => (valid ? data.slice(valid[0], valid[1] + 1) : data), [data, valid?.[0], valid?.[1]]) // eslint-disable-line react-hooks/exhaustive-deps
  const yDomain = useMemo(() => {
    if (!valid) return undefined
    const vs: number[] = []
    for (const row of view) for (const k of opts.y) {
      const v = (row as Record<string, unknown>)[k]
      if (typeof v === "number") vs.push(v)
      else if (Array.isArray(v)) for (const u of v) if (typeof u === "number") vs.push(u)
    }
    return fitY(vs, opts.yBounds)
  }, [view, valid, opts.y.join(","), opts.yBounds?.[0], opts.yBounds?.[1]]) // eslint-disable-line react-hooks/exhaustive-deps

  const idx = (s: RechartsState) => {
    const raw = s?.activeTooltipIndex ?? s?.activeIndex
    const n = Number(raw)
    return raw == null || !Number.isFinite(n) ? null : n
  }
  const xOf = (i: number) => (view[i] as Record<string, unknown> | undefined)?.[opts.x] as number | string | undefined
  const real = drag && drag.a !== drag.b && Math.abs(drag.pb - drag.pa) >= MIN_DRAG_PX

  return {
    view,
    zoomed: valid != null,
    /** Index into `data` of a row of `view`. */
    toDataIndex: (i: number) => i + offset,
    xDomain: valid && view.length ? ([xOf(0), xOf(view.length - 1)] as [number, number]) : undefined,
    yDomain,
    reset: () => setSpan(null),
    consumeDrag() { const d = dragged.current; dragged.current = false; return d },
    chartProps: {
      onMouseDown: (s: RechartsState, e?: RechartsEvent) => {
        const i = idx(s)
        dragged.current = false
        if (i != null) setDrag({ a: i, b: i, pa: e?.clientX ?? 0, pb: e?.clientX ?? 0 })
      },
      onMouseMove: (s: RechartsState, e?: RechartsEvent) => {
        if (!drag) return
        const i = idx(s)
        if (i != null) setDrag({ ...drag, b: i, pb: e?.clientX ?? drag.pb })
      },
      onMouseUp: () => {
        if (real) {
          dragged.current = true
          const a = Math.min(drag.a, drag.b) + offset, b = Math.max(drag.a, drag.b) + offset
          setSpan([a, b])
        }
        setDrag(null)
      },
      onMouseLeave: () => setDrag(null),
    },
    area: real ? (
      <ReferenceArea x1={xOf(Math.min(drag.a, drag.b))} x2={xOf(Math.max(drag.a, drag.b))} ifOverflow="hidden"
        fill="var(--fluoro)" fillOpacity={0.12} stroke="var(--fluoro)" strokeOpacity={0.6} />
    ) : null,
  }
}
