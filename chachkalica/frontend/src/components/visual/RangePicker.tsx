import { useState } from "react"
import { cn } from "@/lib/utils"

/** The time windows overview sections can be narrowed to; "all" means no window. */
export type Range = "today" | "3d" | "7d" | "all"

export const RANGE_LABEL: Record<Range, string> = { today: "Today", "3d": "3 days", "7d": "7 days", all: "All time" }
const PHRASE: Record<Range, string> = { today: "today", "3d": "in the last 3 days", "7d": "this week", all: "" }
export const rangePhrase = (r: Range) => PHRASE[r]

export const isRange = (v: string | null | undefined): v is Range => !!v && v in RANGE_LABEL

/** Local midnight at the start of the window (today included), or null for all time. */
export function rangeStart(r: Range): Date | null {
  const days = { today: 1, "3d": 3, "7d": 7, all: 0 }[r]
  if (!days) return null
  const d = new Date()
  d.setHours(0, 0, 0, 0)
  d.setDate(d.getDate() - (days - 1))
  return d
}

/** A per-viewer remembered range (falls back to ``initial`` when storage is unavailable). */
export function useStoredRange(key: string, initial: Range): [Range, (r: Range) => void] {
  const storageKey = `console.range.${key}`
  const [range, setRange] = useState<Range>(() => {
    try {
      const v = localStorage.getItem(storageKey)
      return isRange(v) ? v : initial
    } catch {
      return initial
    }
  })
  const set = (r: Range) => {
    setRange(r)
    try { localStorage.setItem(storageKey, r) } catch { /* private window */ }
  }
  return [range, set]
}

/** Segmented Today / 3 days / 7 days (/ All time) switch for a section's corner. */
export function RangePicker({ value, onChange, options = ["today", "3d", "7d", "all"], className }: {
  value: Range
  onChange: (r: Range) => void
  options?: Range[]
  className?: string
}) {
  return (
    <span role="radiogroup" aria-label="Time range" className={cn("inline-flex rounded-[3px] bg-graphite-850 p-0.5", className)}>
      {options.map((r) => (
        <button key={r} role="radio" aria-checked={value === r} onClick={() => onChange(r)}
          className={cn(
            "rounded-[2px] px-2 py-0.5 text-[11.5px] focus-visible:outline-2 focus-visible:outline-fluoro",
            value === r ? "bg-graphite-700 text-foreground" : "text-muted-foreground hover:text-foreground",
          )}>
          {RANGE_LABEL[r]}
        </button>
      ))}
    </span>
  )
}
