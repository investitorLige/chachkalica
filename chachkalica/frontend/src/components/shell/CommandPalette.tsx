import { useNavigate } from "react-router"
import { useState } from "react"
import { CommandDialog, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command"
import { useNav, routes } from "@/lib/nav"
import { useOverview } from "@/lib/overview"
import { StatusBadge } from "@/components/StatusBadge"

export function CommandPalette({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const { data: areas } = useNav()
  const { data: ov } = useOverview()
  const navigate = useNavigate()
  const [query, setQuery] = useState("")
  const go = (to: string) => {
    onOpenChange(false)
    setQuery("")
    navigate(to)
  }
  const runId = query.match(/^#?(\d+)$/)?.[1]

  return (
    <CommandDialog open={open} onOpenChange={onOpenChange} title="Jump to" description="Go to any page, job or training run">
      <CommandInput placeholder="Page, job, or #run number…" value={query} onValueChange={setQuery} />
      <CommandList>
        <CommandEmpty>Nothing matches “{query}”.</CommandEmpty>
        {runId && (
          <CommandGroup heading="Open by number">
            <CommandItem value={`training run ${runId}`} onSelect={() => go(routes.detail("training", "training.trainingrun", runId))}>
              Training run #{runId}
            </CommandItem>
            <CommandItem value={`dataset ${runId}`} onSelect={() => go(routes.detail("datasets", "fleet.dataset", runId))}>
              Dataset #{runId}
            </CommandItem>
            <CommandItem value={`model ${runId}`} onSelect={() => go(routes.detail("training", "training.trainedmodel", runId))}>
              Model #{runId}
            </CommandItem>
          </CommandGroup>
        )}
        {!!ov?.live.length && (
          <CommandGroup heading="Running now">
            {ov.live.map((j) => (
              <CommandItem key={`${j.key}${j.pk}`} value={`${j.kind} ${j.label}`} onSelect={() => go(routes.detail(j.area, j.route_key, j.route_pk))}>
                <span className="truncate">{j.label}</span>
                <span className="ml-auto"><StatusBadge status={j.status} /></span>
              </CommandItem>
            ))}
          </CommandGroup>
        )}
        <CommandGroup heading="Pages">
          <CommandItem value="overview" onSelect={() => go("/")}>Overview</CommandItem>
          {areas?.flatMap((a) =>
            a.resources.map((r) => (
              <CommandItem key={r.key} value={`${a.label} ${r.label} ${r.key}`} onSelect={() => go(routes.list(a.slug, r.key))}>
                <span className="label w-20 shrink-0 text-[11.5px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{a.label}</span>
                {r.label}
              </CommandItem>
            )),
          )}
        </CommandGroup>
      </CommandList>
    </CommandDialog>
  )
}
