import { createContext, useContext, useMemo } from "react"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { cn } from "@/lib/utils"

/**
 * The tag glossary (tag label or name → what it is), the same text the
 * classic pages show on hover. Pages provide it once; any tag name inside
 * them can then explain itself.
 */
const GlossaryCtx = createContext<Record<string, string>>({})

export function GlossaryProvider({ glossary, children }: { glossary?: Record<string, string>; children: React.ReactNode }) {
  return <GlossaryCtx.Provider value={glossary ?? {}}>{children}</GlossaryCtx.Provider>
}

function useEntry(term: string) {
  const g = useContext(GlossaryCtx)
  const text = g[term] ?? g[`auto:${term}`] ?? g[term.replace(/^auto:/, "")]
  return useMemo(() => {
    if (!text) return null
    const [what, unit] = text.split(/\s*Unit:\s*/)
    return { what: what.trim(), unit: unit?.trim().replace(/\.$/, "") }
  }, [text])
}

/** The longest glossary term a piece of text starts with ("effective long side < 94 px" → "effective long side"). */
export function useLeadingTerm(text: string): string | null {
  const g = useContext(GlossaryCtx)
  return useMemo(() => {
    let best: string | null = null
    for (const k of Object.keys(g)) {
      if (k.startsWith("auto:")) continue
      if (text === k || (text.startsWith(k) && /[\s=<>≥≤×(]/.test(text[k.length] ?? " "))) {
        if (!best || k.length > best.length) best = k
      }
    }
    return best
  }, [g, text])
}

/**
 * A tag name that explains itself: hold the pointer on it (or focus it) and a
 * short card says what the tag measures and in what unit. Without a glossary
 * entry it renders as plain text. ``focusable={false}`` inside a control that
 * already takes focus (a button row), so focus isn't nested.
 */
export function Term({ term, children, className, focusable = true }: { term: string; children?: React.ReactNode; className?: string; focusable?: boolean }) {
  const entry = useEntry(term)
  const label = children ?? term.replace(/^auto:/, "")
  if (!entry) return <span className={className}>{label}</span>
  return (
    <Tooltip delayDuration={450}>
      <TooltipTrigger asChild>
        <span tabIndex={focusable ? 0 : undefined}
          className={cn("cursor-help underline decoration-graphite-600 decoration-dotted underline-offset-[3px] hover:decoration-fluoro focus-visible:outline-2 focus-visible:outline-fluoro", className)}>
          {label}
        </span>
      </TooltipTrigger>
      <TooltipContent side="top" align="start" sideOffset={6}
        className="max-w-80 border border-graphite-700 bg-graphite-850 px-3 py-2.5 text-left text-graphite-50 shadow-lg shadow-black/40 [&>svg]:hidden">
        <div className="label text-[12.5px] font-bold uppercase tracking-[0.04em] text-fluoro">{term.replace(/^auto:/, "")}</div>
        <p className="mt-1 text-[12.5px] leading-relaxed text-graphite-200">{entry.what}</p>
        {entry.unit && <p className="mt-1.5 text-[11.5px] text-muted-foreground"><span className="text-graphite-400">Unit</span> · {entry.unit}</p>}
      </TooltipContent>
    </Tooltip>
  )
}

/** Text that starts with a tag name, e.g. a rule condition: only the name part gets the card. */
export function TermText({ text, focusable = true }: { text: string; focusable?: boolean }) {
  const term = useLeadingTerm(text)
  if (!term) return <>{text}</>
  return <><Term term={term} focusable={focusable} />{text.slice(term.length)}</>
}
