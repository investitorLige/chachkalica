import { Link, useLocation } from "react-router"
import { useEffect, useRef, useState } from "react"
import { useOverview } from "@/lib/overview"
import { routes } from "@/lib/nav"
import { ago, pct } from "@/lib/format"
import { toneOf } from "@/components/StatusBadge"
import { cn } from "@/lib/utils"
import type { Job } from "@/lib/types"

/**
 * Live jobs from every app, always in view. The job whose page you are on
 * wears the reflective band; when any job changes state, light catches its
 * chip once.
 */
export function ActiveStrip() {
  const { data } = useOverview()
  const { pathname } = useLocation()
  const live = data?.live ?? []
  const prev = useRef<Map<string, string | null>>(new Map())
  const [caught, setCaught] = useState<Set<string>>(new Set())

  useEffect(() => {
    const changed = new Set<string>()
    for (const j of live) {
      const id = `${j.key}:${j.pk}`
      const before = prev.current.get(id)
      if (before !== undefined && before !== j.status) changed.add(id)
    }
    prev.current = new Map(live.map((j) => [`${j.key}:${j.pk}`, j.status]))
    if (changed.size) {
      setCaught(changed)
      const t = setTimeout(() => setCaught(new Set()), 1000)
      return () => clearTimeout(t)
    }
  }, [live])

  const lastFinished = data?.finished[0]
  return (
    <div className="sticky top-12 z-30 border-b border-graphite-800 bg-graphite-900/95 backdrop-blur-sm">
      <div className="flex h-10 items-center gap-3 px-4">
        <span className="label shrink-0 text-[12px] font-bold uppercase tracking-[0.08em] text-graphite-400">
          Active <span className="num ml-1 text-fluoro">{live.length}</span>
        </span>
        <div className="flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto py-1 [scrollbar-width:thin]">
          {live.length === 0 && (
            <span className="text-[13px] text-graphite-400">
              Nothing running.{lastFinished && <> Last job finished {ago(lastFinished.finished_at)}: <span className="text-graphite-200">{lastFinished.label}</span></>}
            </span>
          )}
          {live.map((j) => {
            const href = routes.detail(j.area, j.route_key, j.route_pk)
            const focused = pathname === href
            return <Chip key={`${j.key}:${j.pk}`} job={j} href={href} focused={focused} caught={caught.has(`${j.key}:${j.pk}`)} />
          })}
        </div>
      </div>
    </div>
  )
}

function Chip({ job, href, focused, caught }: { job: Job; href: string; focused: boolean; caught: boolean }) {
  const p = pct(job.done, job.total)
  const tone = toneOf(job.status)
  return (
    <Link
      to={href}
      className={cn(
        "relative flex h-7 shrink-0 items-center gap-2 overflow-hidden rounded-[3px] px-2.5 text-[12.5px] transition-colors focus-visible:outline-2 focus-visible:outline-fluoro",
        focused ? "band font-medium" : "bg-graphite-850 text-graphite-200 hover:bg-graphite-800",
        caught && "band-catch",
      )}
      title={`${job.kind}: ${job.label} (${job.status})`}
    >
      <span aria-hidden className={cn("size-1.5 rounded-full", tone === "run" ? "bg-state-run pulse-run" : tone === "warn" ? "bg-state-warn" : "bg-state-wait", focused && "bg-graphite-950")} />
      <span className={cn("label uppercase text-[11px] font-bold tracking-[0.06em]", focused ? "text-graphite-800" : "text-graphite-400")}>{job.kind}</span>
      <span className="max-w-56 truncate">{job.label}</span>
      {p !== null && <span className="num text-[11.5px] opacity-80">{Math.round(p * 100)}%</span>}
      {p !== null && (
        <span aria-hidden className="absolute inset-x-0 bottom-0 h-[2px] bg-graphite-700">
          <span className="block h-full bg-fluoro" style={{ width: `${p * 100}%` }} />
        </span>
      )}
    </Link>
  )
}
