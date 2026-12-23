import { NavLink } from "react-router"
import { ArrowUpRight } from "lucide-react"
import { cn } from "@/lib/utils"
import { classicUrl } from "@/lib/api"
import { routes } from "@/lib/nav"
import type { NavArea } from "@/lib/types"

export function SubNav({ area }: { area: NavArea }) {
  const groups: { name: string | null; items: NavArea["resources"] }[] = []
  for (const r of area.resources) {
    const last = groups[groups.length - 1]
    if (last && last.name === r.group) last.items.push(r)
    else groups.push({ name: r.group, items: [r] })
  }
  return (
    <nav aria-label={`${area.label} pages`} className="sticky top-[88px] hidden max-h-[calc(100vh-88px)] w-52 md:flex shrink-0 flex-col gap-4 overflow-y-auto border-r border-graphite-800 px-2 py-4">
      {groups.map((g, i) => (
        <div key={i} className="flex flex-col gap-px">
          {g.name && <h3 className="label px-2 pb-1 text-[11.5px] font-bold uppercase tracking-[0.08em] text-graphite-400">{g.name}</h3>}
          {g.items.map((r) => (
            <NavLink
              key={r.key}
              to={routes.list(area.slug, r.key)}
              className={({ isActive }) =>
                cn(
                  "relative rounded-[3px] px-2 py-1.5 text-[13.5px] text-graphite-200 hover:bg-graphite-850 hover:text-foreground focus-visible:outline-2 focus-visible:outline-fluoro",
                  isActive && "band-v bg-graphite-850 pl-3.5 font-medium text-foreground",
                )
              }
            >
              {r.label}
            </NavLink>
          ))}
        </div>
      ))}
      {area.links.length > 0 && (
        <div className="flex flex-col gap-px border-t border-graphite-800 pt-3">
          <h3 className="label px-2 pb-1 text-[11.5px] font-bold uppercase tracking-[0.08em] text-graphite-400">Classic pages</h3>
          {area.links.map((l) => (
            <a key={l.href} href={l.href.startsWith("/admin/") ? classicUrl(l.href) : l.href}
              className="flex items-center justify-between rounded-[3px] px-2 py-1.5 text-[13.5px] text-graphite-200 hover:bg-graphite-850 hover:text-foreground">
              {l.label} <ArrowUpRight className="size-3.5 text-graphite-400" aria-hidden />
            </a>
          ))}
        </div>
      )}
    </nav>
  )
}

/** Below md the sub-nav becomes one scrolling row of tabs above the page. */
export function SubNavRow({ area }: { area: NavArea }) {
  return (
    <nav aria-label={`${area.label} pages`} className="-mx-4 mb-4 flex gap-1 overflow-x-auto border-b border-graphite-800 px-4 pb-2 md:hidden">
      {area.resources.map((r) => (
        <NavLink
          key={r.key}
          to={routes.list(area.slug, r.key)}
          className={({ isActive }) =>
            cn("shrink-0 whitespace-nowrap rounded-[3px] px-2.5 py-1 text-[13px] text-graphite-200", isActive ? "band font-medium !text-graphite-950" : "bg-graphite-900")
          }
        >
          {r.label}
        </NavLink>
      ))}
    </nav>
  )
}
