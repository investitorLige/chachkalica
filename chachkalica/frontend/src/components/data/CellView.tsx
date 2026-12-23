import { Link } from "react-router"
import { Check, Minus, ArrowUpRight } from "lucide-react"
import { StatusBadge } from "@/components/StatusBadge"
import { ago, num, stamp } from "@/lib/format"
import { areaFor, consoleRouteForClassic, routes, useNav } from "@/lib/nav"
import { classicUrl } from "@/lib/api"
import type { Cell, ColumnKind } from "@/lib/types"
import { cn } from "@/lib/utils"

const METRIC = /(^|_)(map|ap|precision|recall|f1|accuracy)/i

/** Identifiers break only after _ - / . so names never split mid-token. */
export function soft(text: string): React.ReactNode {
  const parts = text.split(/(?<=[_\-/.])/)
  if (parts.length === 1) return text
  return parts.map((p, i) => (
    <span key={i}>
      {p}
      {i < parts.length - 1 && <wbr />}
    </span>
  ))
}

export function CellView({ cell, kind, name, clamp, inline }: { cell: Cell | undefined; kind: ColumnKind; name?: string; clamp?: boolean; inline?: boolean }) {
  const { data: areas } = useNav()
  if (!cell) return <span className="text-muted-foreground">—</span>

  if (kind === "status" || cell.status !== undefined) {
    const badge = <StatusBadge status={cell.status ?? null} detail={cell.text ?? undefined} />
    if (!cell.href) return badge
    // A badge that links somewhere (e.g. "has duplicates" -> resolve page) stays clickable.
    const inApp = consoleRouteForClassic(cell.href, areas)
    const cls = "rounded-sm underline decoration-transparent underline-offset-4 hover:decoration-current focus-visible:decoration-current"
    return inApp
      ? <Link to={inApp} className={cls}>{badge}</Link>
      : <a href={classicUrl(cell.href)} className={cls}>{badge}</a>
  }
  if (cell.ref) {
    const area = areaFor(areas, cell.ref.ref)
    const label = cell.text ?? cell.ref.label
    return area ? (
      <Link to={routes.detail(area, cell.ref.ref, cell.ref.pk)} className="text-foreground underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">
        {soft(label)}
      </Link>
    ) : (
      <span>{label}</span>
    )
  }
  const v = cell.value
  if (typeof v === "boolean") {
    return v ? <Check className="size-4 text-state-ok" aria-label="yes" /> : <Minus className="size-4 text-graphite-600" aria-label="no" />
  }
  if (kind === "datetime" && typeof v === "string") {
    return (
      <time dateTime={v} title={stamp(v)} className="num text-[12.5px] text-graphite-200 whitespace-nowrap">
        {ago(v)}
      </time>
    )
  }
  if (typeof v === "number") {
    if (name && METRIC.test(name) && v >= 0 && v <= 1) {
      return (
        <span className="inline-flex items-center justify-end gap-2">
          <span aria-hidden className="hidden h-1.5 w-10 rounded-full bg-graphite-800 2xl:block">
            <span className="block h-full rounded-full bg-fluoro" style={{ width: `${v * 100}%` }} />
          </span>
          <span className="num">{v.toFixed(3)}</span>
        </span>
      )
    }
    if (name && /(^|_)(port|id|pk|year|seed)$/i.test(name)) return <span className="num">{v}</span>
    return <span className="num">{num(v)}</span>
  }
  if (v !== undefined && v !== null && typeof v === "object") {
    return <span className="num text-[12px] text-muted-foreground line-clamp-1">{JSON.stringify(v)}</span>
  }
  const text = cell.text ?? (v === undefined || v === null || v === "" ? null : String(v))
  if (cell.href) {
    const inApp = consoleRouteForClassic(cell.href, areas)
    if (inApp) return <Link to={inApp} className={cn("underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro", clamp && "line-clamp-2")}>{soft(text || "Open")}</Link>
    const external = /^https?:/.test(cell.href)
    return (
      <a href={external ? cell.href : classicUrl(cell.href)} target={external ? "_blank" : undefined} rel="noreferrer"
        className="inline-flex items-start gap-0.5 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">
        <span className={clamp ? "line-clamp-2" : undefined}>{soft(text || "Open")}</span>
        <ArrowUpRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
      </a>
    )
  }
  if (text === null || text === "—") return <span className="text-graphite-600">—</span>
  const looksNumeric = /^[-+]?[\d.,]+(%|\s?(ms|fps|s|MB|GB))?$/.test(text) || /^\d+\s*\/\s*\d+/.test(text)
  const looksPath = text.startsWith("/") && !text.includes(" ")
  if (/^https?:\/\//.test(text)) return <span className="num block max-w-[14rem] truncate text-[12px] text-graphite-200" title={text}>{text}</span>
  // Capped in table cells so a path never sets a column's width; fills the column on detail pages.
  if (looksPath) return <span className={cn("num block truncate text-[12px] text-graphite-200", (clamp || inline) && "max-w-[20rem]")} title={text}>{text}</span>
  if (!clamp && text.length > 140) return <span className="block max-h-64 overflow-y-auto whitespace-pre-line text-graphite-200">{text}</span>
  return <span className={cn(looksNumeric ? "num whitespace-nowrap" : "whitespace-pre-line", clamp && "line-clamp-2")}>{looksNumeric ? text : soft(text)}</span>
}

export function areaRouteFor(areas: ReturnType<typeof useNav>["data"], key: string, pk: string | number) {
  const area = areaFor(areas, key)
  return area ? routes.detail(area, key, pk) : null
}
