import { useState } from "react"
import { useQueryClient } from "@tanstack/react-query"
import { ArrowRight, Check } from "lucide-react"
import { getSection, markSectionChosen, sectionChosen, setSection } from "@/lib/api"
import { useMe } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"

/**
 * Asks which project to work in when the console is opened (once per browser
 * session). The last project used is marked; "All projects" is still there, but
 * as the quiet option, since rows made under it belong to no project.
 */
export function ProjectGate() {
  const { data: me } = useMe()
  const qc = useQueryClient()
  const [open, setOpen] = useState(() => !sectionChosen())
  if (!open || !me) return null
  const sections = me.sections
  if (!sections.length) return null  // nothing to choose from
  const current = getSection()
  const last = sections.some((s) => s.slug === current) ? current : ""

  function choose(slug: string) {
    markSectionChosen()
    const changed = slug !== getSection()
    setSection(slug)
    setOpen(false)
    if (changed) qc.resetQueries()
  }

  return (
    <Dialog open onOpenChange={() => {}}>
      <DialogContent showCloseButton={false} className="sm:max-w-md" onEscapeKeyDown={(e) => e.preventDefault()} onPointerDownOutside={(e) => e.preventDefault()}>
        <DialogHeader>
          <DialogTitle>Which project?</DialogTitle>
          <DialogDescription>
            Datasets, runs and evals you make belong to the project you are in. Switch any time from the Project menu.
          </DialogDescription>
        </DialogHeader>
        <ul className="flex flex-col gap-1.5">
          {sections.map((s, i) => (
            <li key={s.slug}>
              <button
                autoFocus={last ? s.slug === last : i === 0}
                onClick={() => choose(s.slug)}
                className={cn(
                  "group flex w-full items-center gap-2 rounded-md border px-3.5 py-2.5 text-left text-[14px] font-medium hover:border-fluoro hover:bg-fluoro/5 focus-visible:outline-2 focus-visible:outline-fluoro",
                  s.slug === last ? "border-fluoro/70" : "border-graphite-700",
                )}
              >
                {s.name}
                {s.slug === last && <span className="flex items-center gap-1 text-[12px] font-normal text-muted-foreground"><Check className="size-3.5" /> last used</span>}
                <ArrowRight className="ml-auto size-4 text-muted-foreground group-hover:text-foreground" aria-hidden />
              </button>
            </li>
          ))}
        </ul>
        <button onClick={() => choose("")} className="self-start text-[12.5px] text-muted-foreground underline underline-offset-2 hover:text-foreground">
          All projects{!current && " (last used)"}: see everything; new work belongs to none
        </button>
      </DialogContent>
    </Dialog>
  )
}
