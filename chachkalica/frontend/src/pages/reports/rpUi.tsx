// Small pieces the report pages share: section heads, notes, the metric strip, the classic link.

import { ArrowUpRight } from "lucide-react"
import { classicUrl } from "@/lib/api"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"

export const PANEL = "rounded-md border border-graphite-800 bg-graphite-900"

export function Section({ title, note, aside, children, id, className }: {
  title: string; note?: React.ReactNode; aside?: React.ReactNode; children: React.ReactNode; id?: string; className?: string
}) {
  return (
    <section aria-label={title} id={id} className={cn("scroll-mt-28", className)}>
      <div className="mb-2.5 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="label text-[15px] font-bold uppercase tracking-[0.04em]">{title}</h2>
        {note && <span className="text-[12.5px] text-muted-foreground">{note}</span>}
        {aside && <span className="ml-auto">{aside}</span>}
      </div>
      {children}
    </section>
  )
}

export const Note = ({ children, className }: { children: React.ReactNode; className?: string }) => (
  <p className={cn("mt-2 max-w-[90ch] text-[12.5px] text-muted-foreground", className)}>{children}</p>
)

export function ClassicLink({ href, label = "Classic page" }: { href: string; label?: string }) {
  return (
    <Button variant="ghost" size="sm" asChild>
      <a href={classicUrl(href)}>{label} <ArrowUpRight className="size-3.5" /></a>
    </Button>
  )
}

export type StripCell = { v: React.ReactNode; l: string; info?: string; tone?: "ok" | "warn" | "err" | "dim" }

/** The metric strip: instrument readouts divided by seams. */
export function Strip({ cells, cols = "sm:grid-cols-3 xl:grid-cols-5" }: { cells: StripCell[]; cols?: string }) {
  return (
    <div className={cn("grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800", cols)}>
      {cells.map((c) => {
        const body = (
          <div tabIndex={c.info ? 0 : undefined} className={cn("bg-graphite-900 px-3.5 py-3 outline-none", c.info && "cursor-help hover:bg-graphite-850 focus-visible:bg-graphite-850")}>
            <div className={cn("num text-[20px] leading-none",
              c.tone === "ok" && "text-state-ok", c.tone === "warn" && "text-state-warn",
              c.tone === "err" && "text-state-err", c.tone === "dim" && "text-graphite-400")}>{c.v}</div>
            <div className="label mt-1.5 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{c.l}</div>
          </div>
        )
        return c.info ? (
          <Tooltip key={c.l}>
            <TooltipTrigger asChild>{body}</TooltipTrigger>
            <TooltipContent className="max-w-64">{c.info}</TooltipContent>
          </Tooltip>
        ) : <div key={c.l} className="contents">{body}</div>
      })}
    </div>
  )
}

/** A 3px progress line, fluoro while running. */
export function ProgressLine({ value, className }: { value: number | null; className?: string }) {
  return (
    <div className={cn("h-[3px] w-full overflow-hidden rounded-full bg-graphite-800", className)} role="progressbar"
      aria-valuemin={0} aria-valuemax={100} aria-valuenow={value == null ? undefined : Math.round(value * 100)}>
      <div className="h-full bg-fluoro transition-[width]" style={{ width: `${Math.round((value ?? 0) * 100)}%` }} />
    </div>
  )
}

/** A thin share bar under a table figure. */
export function ShareBar({ pct, muted }: { pct: number | null | undefined; muted?: boolean }) {
  const w = Math.max(0, Math.min(100, pct ?? 0))
  return (
    <span aria-hidden className="mt-1 block h-1 w-full overflow-hidden rounded-full bg-graphite-800">
      <span className={cn("block h-full rounded-full", muted ? "bg-graphite-600" : "bg-chart-2")} style={{ width: `${w}%` }} />
    </span>
  )
}

export const Dash = () => <span className="text-graphite-600">—</span>

/** Fixed digits with a unit, or a dash. */
export function fx(v: number | null | undefined, digits: number, unit = ""): React.ReactNode {
  if (v == null || Number.isNaN(v)) return <Dash />
  return <>{Number(v).toFixed(digits)}{unit && <span className="text-muted-foreground"> {unit}</span>}</>
}

export function mem(mb: number | null | undefined): React.ReactNode {
  if (mb == null) return <Dash />
  return mb >= 1000 ? fx(mb / 1024, 2, "GB") : fx(mb, 1, "MB")
}

export function Pill({ children, tone, title }: { children: React.ReactNode; tone?: "ok" | "warn" | "err"; title?: string }) {
  return (
    <span title={title} className={cn("label inline-block rounded-[3px] border px-1.5 text-[11.5px] font-semibold uppercase tracking-[0.04em]",
      tone === "ok" ? "border-state-ok/50 text-state-ok" : tone === "warn" ? "border-state-warn/60 text-state-warn" : tone === "err" ? "border-state-err/50 text-state-err" : "border-graphite-700 text-graphite-400")}>
      {children}
    </span>
  )
}
