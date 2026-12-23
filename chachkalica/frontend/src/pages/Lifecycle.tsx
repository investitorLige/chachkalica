import { duration, stamp } from "@/lib/format"
import type { ResourceDetail } from "@/lib/types"
import { cn } from "@/lib/utils"
import { toneOf } from "@/components/StatusBadge"
import { statusFill } from "@/components/visual/scales"

type Fields = ResourceDetail["fieldsets"][number]["fields"]

const STEPS: [string, string][] = [["created_at", "Created"], ["started_at", "Started"], ["finished_at", "Finished"]]

/**
 * Any job's life on one line: created → started → finished, with how long each
 * leg took, plus a bar for every processed/total counter pair it carries.
 */
export function Lifecycle({ fields, status }: { fields: Fields; status: string | null }) {
  const v = (name: string) => fields.find((f) => f.name === name)?.cell?.value
  const steps = STEPS.filter(([n]) => fields.some((f) => f.name === n)).map(([n, label]) => ({ n, label, at: (v(n) as string) || null }))
  const counters = pairs(fields)
  if (steps.length < 2 && counters.length === 0) return null
  const tone = toneOf(status)
  const live = tone === "run" || tone === "wait" || tone === "warn"

  return (
    <section aria-label="Lifecycle" className="mb-6 rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3.5">
      {steps.length >= 2 && (
        <ol className="flex items-start">
          {steps.map((s, i) => {
            const done = !!s.at
            const next = steps[i + 1]
            return (
              <li key={s.n} className={cn("flex min-w-0 flex-col", next && "flex-1")}>
                <div className="flex items-center">
                  <span aria-hidden className={cn("size-3 shrink-0 rounded-full ring-2 ring-graphite-900", !done && "border-2 border-graphite-600 bg-transparent")}
                    style={done ? { background: i === steps.length - 1 ? statusFill(status) : "var(--graphite-200)" } : undefined} />
                  {next && (
                    <span aria-hidden className="relative mx-1.5 h-0.5 flex-1 bg-graphite-800">
                      {done && (next.at || live) && (
                        <span className={cn("absolute inset-y-0 left-0 bg-graphite-400", !next.at && "pulse-run bg-fluoro")} style={{ width: next.at ? "100%" : "60%" }} />
                      )}
                    </span>
                  )}
                </div>
                <div className="mt-1.5 flex items-baseline gap-3 pr-3">
                  <span className="label text-[12px] font-bold uppercase tracking-[0.05em] text-muted-foreground">{s.label}</span>
                  {next && done && (
                    <span className="num ml-auto hidden text-[11.5px] text-muted-foreground sm:inline">
                      {next.at ? duration(s.at, next.at) : live ? `${duration(s.at)} so far` : ""}
                    </span>
                  )}
                </div>
                <span className="num text-[13px]">{done ? stamp(s.at) : "—"}</span>
              </li>
            )
          })}
        </ol>
      )}
      {counters.length > 0 && (
        <div className={cn("grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3", steps.length >= 2 && "mt-4 border-t border-graphite-800 pt-3.5")}>
          {counters.map((c) => {
            const p = c.total ? Math.min(1, c.done / c.total) : 0
            return (
              <div key={c.label}>
                <div className="flex items-baseline justify-between text-[12.5px]">
                  <span className="text-muted-foreground first-letter:uppercase">{c.label}</span>
                  <span className="num">{c.done.toLocaleString()} / {c.total.toLocaleString()} <span className="text-muted-foreground">· {Math.round(p * 100)}%</span></span>
                </div>
                <span aria-hidden className="mt-1 block h-2 rounded-full bg-graphite-800">
                  <span className={cn("block h-full rounded-full", live && p < 1 && "pulse-run")} style={{ width: `${p * 100}%`, background: live ? "var(--fluoro)" : statusFill(status) }} />
                </span>
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}

function pairs(fields: Fields) {
  const num = (name: string) => {
    const x = fields.find((f) => f.name === name)?.cell?.value
    return typeof x === "number" ? x : null
  }
  const out: { label: string; done: number; total: number }[] = []
  for (const f of fields) {
    const m = f.name.match(/^(\w+?)_(total|planned)$/)
    if (!m) continue
    const total = num(f.name)
    if (!total) continue
    for (const doneName of [`${m[1]}_processed`, `${m[1]}_done`, `${m[1]}_attempted`, `${m[1]}_extracted`]) {
      const done = num(doneName)
      if (done !== null) {
        out.push({ label: m[1].replace(/_/g, " "), done, total })
        break
      }
    }
  }
  return out
}
