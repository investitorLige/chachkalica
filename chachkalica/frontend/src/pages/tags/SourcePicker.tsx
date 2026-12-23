import { useSearchParams } from "react-router"
import { cn } from "@/lib/utils"

/** "Frames from": narrow the page to the frames one source dataset contributed
 * (``?source=``). The backend subsets the eval's match table before scoring,
 * so every number below is that source's alone. Shared by Tag analytics and
 * What drives errors; hidden when the eval's frames come from one source. */
export function SourcePicker({ current, choices, onPick }: {
  current: string
  choices: { name: string; frames: number }[]
  /** Called before the URL changes, e.g. to close an open gallery. */
  onPick?: () => void
}) {
  const [params, setParams] = useSearchParams()
  if (choices.length <= 1) return null
  return (
    <nav aria-label="Source dataset" className="mb-4 flex flex-wrap items-center gap-1 text-[12.5px]">
      <span className="mr-1 text-muted-foreground">Frames from</span>
      {[{ name: "", frames: 0 }, ...choices].map((s) => {
        const on = (current || "") === s.name
        return (
          <button key={s.name || "all"} aria-pressed={on}
            onClick={() => { onPick?.(); const n = new URLSearchParams(params); if (s.name) n.set("source", s.name); else n.delete("source"); setParams(n) }}
            className={cn("rounded-[3px] px-2 py-1", on ? "band-v bg-graphite-800 pl-3 text-foreground" : "text-graphite-200 hover:bg-graphite-900")}>
            {s.name || "all sources"}{s.frames ? <span className="num ml-1 text-muted-foreground">{s.frames}</span> : null}
          </button>
        )
      })}
    </nav>
  )
}
