import { useState } from "react"
import { NavLink, useLocation, useNavigate } from "react-router"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Search, ExternalLink, ChevronDown, Check, Plus, Settings2 } from "lucide-react"
import { Wordmark } from "./Wordmark"
import { cn } from "@/lib/utils"
import { api, classicUrl, setSection, getSection, markSectionChosen } from "@/lib/api"
import { useMe, useNav } from "@/lib/nav"
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from "@/components/ui/dialog"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"

export function TopBar({ onSearch }: { onSearch: () => void }) {
  const { data: areas } = useNav()
  const { data: me } = useMe()
  const qc = useQueryClient()
  const navigate = useNavigate()
  const section = getSection()
  const sectionName = me?.sections.find((s) => s.slug === section)?.name ?? "All projects"
  const { pathname } = useLocation()
  const currentLabel = areas?.find((a) => pathname.startsWith(`/${a.slug}`))?.label ?? "Overview"

  const [creating, setCreating] = useState(false)
  const [newName, setNewName] = useState("")
  const create = useMutation({
    mutationFn: (name: string) => api.post<{ slug: string; name: string }>("/api/sections", { name }),
    onSuccess: (r) => { setCreating(false); switchSection(r.slug) },
  })

  function switchSection(slug: string) {
    setSection(slug)
    markSectionChosen()
    qc.clear()
    navigate("/")
  }

  return (
    <header className="sticky top-0 z-40 bg-fluoro text-fluoro-ink">
      <div className="flex h-12 items-stretch gap-1 px-3 md:px-4">
        <NavLink to="/" className="flex shrink-0 items-center pr-3 xl:pr-4 focus-visible:outline-2 focus-visible:outline-fluoro-ink rounded-sm">
          <Wordmark />
        </NavLink>
        <DropdownMenu>
          <DropdownMenuTrigger className="flex items-center gap-1 rounded-md px-2 label text-[14px] font-semibold uppercase tracking-[0.03em] text-fluoro-ink focus-visible:outline-2 focus-visible:outline-fluoro-ink md:hidden">
            {currentLabel} <ChevronDown className="size-3.5" aria-hidden />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" className="w-52">
            <DropdownMenuItem onSelect={() => navigate("/")}>Overview</DropdownMenuItem>
            {areas?.map((a) => (
              <DropdownMenuItem key={a.slug} onSelect={() => navigate(`/${a.slug}`)}>{a.label}</DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
        <nav aria-label="Areas" className="hidden min-w-0 items-stretch overflow-x-auto [scrollbar-width:none] md:flex">
          <AreaLink to="/" end>Overview</AreaLink>
          {areas?.map((a) => (
            <AreaLink key={a.slug} to={`/${a.slug}`}>{a.label}</AreaLink>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          <button
            onClick={onSearch}
            className="flex h-8 shrink-0 items-center gap-2 whitespace-nowrap rounded-md bg-fluoro-ink/10 px-2.5 text-[13px] text-fluoro-ink-soft hover:bg-fluoro-ink/15 focus-visible:outline-2 focus-visible:outline-fluoro-ink"
          >
            <Search className="size-4" aria-hidden />
            <span className="hidden 2xl:inline">Jump to…</span>
            <kbd className="num rounded border border-fluoro-ink/25 px-1 text-[11px]">⌘K</kbd>
          </button>
          <DropdownMenu>
            <DropdownMenuTrigger className="flex h-8 items-center gap-1.5 rounded-md bg-fluoro-ink px-2.5 text-[13px] font-medium text-fluoro hover:bg-fluoro-ink/90 focus-visible:outline-2 focus-visible:outline-fluoro-ink">
              <span className="label hidden uppercase tracking-[0.04em] text-[12px] text-fluoro/70 xl:inline">Project</span>
              <span className="max-w-24 truncate md:max-w-40">{sectionName}</span>
              <ChevronDown className="size-3.5" aria-hidden />
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-60">
              <DropdownMenuLabel>Show work from</DropdownMenuLabel>
              <DropdownMenuItem onSelect={() => switchSection("")}>
                All projects {!section && <Check className="ml-auto size-4" />}
              </DropdownMenuItem>
              {me?.sections.map((s) => (
                <DropdownMenuItem key={s.slug} onSelect={() => switchSection(s.slug)}>
                  {s.name} {section === s.slug && <Check className="ml-auto size-4" />}
                </DropdownMenuItem>
              ))}
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={() => { setNewName(""); create.reset(); setCreating(true) }}>
                <Plus className="size-4" /> New project…
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => navigate("/settings/admin_sections.adminsection")}>
                <Settings2 className="size-4" /> Manage projects
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem asChild>
                <a href={classicUrl("/admin/")}>
                  Classic admin <ExternalLink className="ml-auto size-3.5" />
                </a>
              </DropdownMenuItem>
              <DropdownMenuItem asChild>
                <a href="/admin/logout/" onClick={(e) => { e.preventDefault(); logout() }}>Sign out {me?.username}</a>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>
      <Dialog open={creating} onOpenChange={setCreating}>
        <DialogContent className="sm:max-w-md">
          <form onSubmit={(e) => { e.preventDefault(); if (newName.trim()) create.mutate(newName.trim()) }}>
            <DialogHeader>
              <DialogTitle>New project</DialogTitle>
              <DialogDescription>
                A project starts empty. Datasets, runs and evals you create while it is selected belong to it.
              </DialogDescription>
            </DialogHeader>
            <div className="py-4">
              <Input autoFocus value={newName} onChange={(e) => setNewName(e.target.value)} maxLength={100} placeholder="Project name" aria-label="Project name" />
              {create.error && <p className="mt-2 text-[13px] text-state-err">{create.error.message}</p>}
            </div>
            <DialogFooter>
              <Button type="button" variant="ghost" onClick={() => setCreating(false)}>Cancel</Button>
              <Button type="submit" disabled={!newName.trim() || create.isPending}>Create and open</Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </header>
  )
}

function logout() {
  // Django 5 logs out on POST only.
  const m = document.cookie.match(/(?:^|;\s*)chackalica_csrftoken=([^;]+)/)
  const f = document.createElement("form")
  f.method = "POST"
  f.action = "/admin/logout/"
  const i = document.createElement("input")
  i.type = "hidden"
  i.name = "csrfmiddlewaretoken"
  i.value = m ? decodeURIComponent(m[1]) : ""
  f.appendChild(i)
  document.body.appendChild(f)
  f.submit()
}

function AreaLink({ to, end, children }: { to: string; end?: boolean; children: React.ReactNode }) {
  return (
    <NavLink
      to={to}
      end={end}
      className={({ isActive }) =>
        cn(
          "relative flex items-center whitespace-nowrap px-2.5 xl:px-3 label text-[14px] font-semibold uppercase tracking-[0.03em] text-fluoro-ink-soft hover:text-fluoro-ink focus-visible:outline-2 focus-visible:-outline-offset-4 focus-visible:outline-fluoro-ink",
          isActive && "text-fluoro-ink after:absolute after:inset-x-2 after:bottom-0 after:h-[3px] after:bg-fluoro-ink",
        )
      }
    >
      {children}
    </NavLink>
  )
}
