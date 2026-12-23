import { useEffect, useMemo, useState } from "react"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { ChevronRight, Folder, FolderOpen, Play, Search, Trash2 } from "lucide-react"
import { api } from "@/lib/api"
import type { ResourceList } from "@/lib/types"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Input } from "@/components/ui/input"
import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from "@/components/ui/dialog"

type Action = ResourceList["actions"][number]

export const isDestructive = (name: string) => /delete|purge|remove|kill/i.test(name)

/**
 * Action-first route: every action as a cell in a seamed grid; clicking one
 * opens a picker of the rows on this page. The table's ticked rows come pre-ticked.
 */
export function ActionBar({
  data, resourceKey, selected, pending, onRun,
}: {
  data: ResourceList
  resourceKey: string
  selected: Set<string>
  pending: boolean
  onRun: (action: string, ids: string[]) => void
}) {
  const [open, setOpen] = useState<Action | null>(null)
  const [collapsed, setCollapsed] = useState(() => readCollapsed(resourceKey))
  const groups = useMemo(() => groupActions(data.actions), [data.actions])
  const total = data.actions.length
  if (!total) return null
  const toggle = () => {
    setCollapsed(!collapsed)
    writeCollapsed(resourceKey, !collapsed)
  }
  return (
    <section aria-label="Actions" className="overflow-hidden rounded-md border border-graphite-800">
      <button
        type="button"
        onClick={toggle}
        aria-expanded={!collapsed}
        className={cn(
          "flex w-full items-center gap-2 bg-graphite-900 px-3 py-1.5 text-left text-[12px] text-graphite-400 hover:text-graphite-200",
          !collapsed && "border-b border-graphite-800",
        )}
      >
        <ChevronRight className={cn("size-3.5 transition-transform", !collapsed && "rotate-90")} aria-hidden />
        <span className="label font-bold uppercase tracking-[0.06em]">Actions</span>
        <span className="num text-graphite-200">{total}</span>
        <span className="ml-auto hidden sm:inline">
          {collapsed ? "Show" : "Pick an action, then choose the rows"}
        </span>
      </button>
      {!collapsed && (
        <div className="divide-y divide-graphite-800">
          {groups.map((g) => (
            <div key={g.name} role="group" aria-label={g.name}>
              {groups.length > 1 && (
                <div className={cn(
                  "flex items-center gap-2 border-b border-graphite-800 bg-graphite-950 px-3 pb-1 pt-1.5 text-[11px] uppercase tracking-[0.08em]",
                  g.name === "Danger" ? "text-state-err/80" : "text-graphite-400",
                )}>
                  <span className="label font-semibold">{g.name}</span>
                  <span className="num">{g.actions.length}</span>
                </div>
              )}
              <ul className="-mb-px -mr-px grid grid-cols-[repeat(auto-fill,minmax(17rem,1fr))]">
                {g.actions.map((a) => {
                  const danger = g.name === "Danger" || isDestructive(a.name)
                  return (
                    <li key={a.name} className="border-b border-r border-graphite-800">
                      <button
                        type="button"
                        disabled={pending}
                        onClick={() => setOpen(a)}
                        className={cn(
                          "group flex h-full w-full items-center gap-2 px-3 py-[7px] text-left text-[13px] leading-snug outline-none",
                          "hover:bg-graphite-900 focus-visible:bg-graphite-900 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-fluoro/60",
                          "disabled:pointer-events-none disabled:opacity-50",
                          danger ? "text-state-err" : "text-graphite-200 hover:text-foreground",
                        )}
                      >
                        <span className="min-w-0 flex-1 font-semibold">{a.label.replace(/…$/, "")}</span>
                        {danger ? (
                          <Trash2 className="size-3.5 shrink-0 opacity-70 group-hover:opacity-100" aria-hidden />
                        ) : (
                          <Play className="size-3 shrink-0 text-graphite-600 group-hover:text-fluoro group-focus-visible:text-fluoro" aria-hidden />
                        )}
                      </button>
                    </li>
                  )
                })}
              </ul>
            </div>
          ))}
        </div>
      )}
      {open && (
        <RowPicker
          key={open.name}
          action={open}
          data={data}
          resourceKey={resourceKey}
          initial={selected}
          onClose={() => setOpen(null)}
          onRun={(ids) => {
            setOpen(null)
            onRun(open.name, ids)
          }}
        />
      )}
    </section>
  )
}

type ActionGroup = { name: string; actions: Action[] }

/** Subsections in the order the API sends them (it sorts by group); an action
 *  without a group (older API) falls back to "Danger" or a plain "Actions". */
export function groupActions(actions: Action[]): ActionGroup[] {
  const out: ActionGroup[] = []
  const byName = new Map<string, ActionGroup>()
  for (const a of actions) {
    const name = a.group || (isDestructive(a.name) ? "Danger" : "Actions")
    let g = byName.get(name)
    if (!g) {
      g = { name, actions: [] }
      byName.set(name, g)
      out.push(g)
    }
    g.actions.push(a)
  }
  // Danger always last, whatever order the actions arrived in.
  return [...out.filter((g) => g.name !== "Danger"), ...out.filter((g) => g.name === "Danger")]
}

function readCollapsed(key: string) {
  try { return localStorage.getItem(`chk.actions.collapsed.${key}`) === "1" } catch { return false }
}
function writeCollapsed(key: string, v: boolean) {
  try { localStorage.setItem(`chk.actions.collapsed.${key}`, v ? "1" : "0") } catch { /* not essential */ }
}

type PickRow = { pk: string | number; label: string; folder: string | null }
type PickList = { rows: PickRow[]; folders?: string[]; total: number; truncated: boolean }
type PickSection = { folder: string | null; rows: PickRow[] }

/** Rows split by the folder they're filed in: top level (unfiled) first, then
 *  folders in tree order (as the API sends them), any unknown path last. */
function sectionRows(rows: PickRow[], order: string[]): PickSection[] {
  const by = new Map<string | null, PickRow[]>()
  for (const r of rows) {
    const k = r.folder ?? null
    if (!by.has(k)) by.set(k, [])
    by.get(k)!.push(r)
  }
  const rank = new Map(order.map((f, i) => [f, i]))
  return [...by.entries()]
    .sort(([a], [b]) => {
      if (a === null) return -1
      if (b === null) return 1
      return (rank.get(a) ?? Infinity) - (rank.get(b) ?? Infinity) || a.localeCompare(b)
    })
    .map(([folder, rows]) => ({ folder, rows }))
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}

/**
 * The rows an action runs on: every row of this list, across all folders and
 * pages (not just what the table shows). Search is local unless the list is
 * too long to send whole, then it goes to the admin's own search.
 */
function RowPicker({
  action, data, resourceKey, initial, onClose, onRun,
}: {
  action: Action
  data: ResourceList
  resourceKey: string
  initial: Set<string>
  onClose: () => void
  onRun: (ids: string[]) => void
}) {
  const [app, model] = resourceKey.split(".")
  const [picked, setPicked] = useState<Set<string>>(() => new Set(initial))
  const [q, setQ] = useState("")
  const needle = q.trim().toLowerCase()
  const debounced = useDebounced(q.trim(), 250)

  const base = useQuery({
    queryKey: ["pick", resourceKey],
    queryFn: () => api.get<PickList>(`/api/r/${app}/${model}/pick`),
  })
  const serverSearch = !!base.data?.truncated && !!debounced
  const searched = useQuery({
    queryKey: ["pick", resourceKey, debounced],
    queryFn: () => api.get<PickList>(`/api/r/${app}/${model}/pick?q=${encodeURIComponent(debounced)}`),
    enabled: serverSearch,
    placeholderData: keepPreviousData,
  })
  const source = serverSearch ? searched.data : base.data
  const loading = base.isLoading || (serverSearch && searched.isLoading)

  const rows = useMemo(() => {
    const all = source?.rows ?? []
    if (!needle || serverSearch) return all
    return all.filter((r) =>
      r.label.toLowerCase().includes(needle)
      || (r.folder ?? "").toLowerCase().includes(needle)
      || String(r.pk) === needle)
  }, [source, needle, serverSearch])

  const shownIds = rows.map((r) => String(r.pk))
  const allShown = shownIds.length > 0 && shownIds.every((id) => picked.has(id))
  const destructive = isDestructive(action.name)
  const noun = picked.size === 1 ? data.verbose_name : data.verbose_name_plural
  const hasFolders = rows.some((r) => r.folder)
  const sections = useMemo(
    () => (hasFolders ? sectionRows(rows, source?.folders ?? []) : [{ folder: null, rows }]),
    [rows, hasFolders, source],
  )

  function toggle(id: string, on: boolean) {
    const next = new Set(picked)
    if (on) next.add(id)
    else next.delete(id)
    setPicked(next)
  }
  function toggleMany(ids: string[], on: boolean) {
    const next = new Set(picked)
    for (const id of ids) on ? next.add(id) : next.delete(id)
    setPicked(next)
  }

  return (
    <Dialog open onOpenChange={(v) => !v && onClose()}>
      <DialogContent className="flex max-h-[85vh] flex-col gap-3 sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{action.label.replace(/…$/, "")}</DialogTitle>
          <DialogDescription>
            Pick the {data.verbose_name_plural} to run this on, from every folder.
            {base.data?.truncated && (
              <> Showing the first <span className="num">{base.data.rows.length}</span> of{" "}
              <span className="num">{base.data.total}</span>; search to reach the rest.</>
            )}
          </DialogDescription>
        </DialogHeader>

        <div className="flex items-center gap-2">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <Input
              autoFocus
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder={`Filter ${data.verbose_name_plural}${hasFolders ? " or folders" : ""}`}
              aria-label={`Filter ${data.verbose_name_plural}`}
              className="h-8 pl-8"
            />
          </div>
          <Button
            variant="ghost" size="sm" className="h-8"
            disabled={!shownIds.length}
            onClick={() => {
              const next = new Set(picked)
              for (const id of shownIds) allShown ? next.delete(id) : next.add(id)
              setPicked(next)
            }}
          >
            {allShown ? "Untick shown" : `Tick ${q ? "shown" : "all"}`}
          </Button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto rounded-md border border-graphite-800">
          {loading ? (
            <p className="px-3 py-6 text-[13px] text-muted-foreground">Loading every {data.verbose_name}…</p>
          ) : base.isError ? (
            <p className="px-3 py-6 text-[13px] text-state-err">Couldn't load the {data.verbose_name_plural}. Close and try again.</p>
          ) : rows.length === 0 ? (
            <p className="px-3 py-6 text-[13px] text-muted-foreground">No {data.verbose_name_plural} match.</p>
          ) : (
            <div>
              {sections.map((sec) => {
                const ids = sec.rows.map((r) => String(r.pk))
                const n = ids.filter((id) => picked.has(id)).length
                const state = n === 0 ? false : n === ids.length ? true : "indeterminate"
                return (
                  <section key={sec.folder ?? "\u0000root"} aria-label={sec.folder ?? "Not in a folder"}>
                    {hasFolders && (
                      <label className="sticky top-0 z-10 flex cursor-pointer items-center gap-2.5 border-b border-graphite-800 bg-graphite-950 px-3 py-1.5 text-[12px] text-graphite-300 hover:text-graphite-100">
                        <Checkbox
                          checked={state}
                          onCheckedChange={(v) => toggleMany(ids, !!v)}
                          aria-label={`Select every ${data.verbose_name} in ${sec.folder ?? "the top level"}`}
                        />
                        {sec.folder ? (
                          <FolderOpen className="size-3.5 shrink-0 text-graphite-400" aria-hidden />
                        ) : (
                          <Folder className="size-3.5 shrink-0 text-graphite-600" aria-hidden />
                        )}
                        <span className={cn("min-w-0 flex-1 truncate font-semibold", !sec.folder && "italic text-graphite-400")} title={sec.folder ?? undefined}>
                          {sec.folder ?? "Not in a folder"}
                        </span>
                        <span className="num shrink-0 text-graphite-400">
                          {n > 0 && <span className="text-foreground">{n}/</span>}{ids.length}
                        </span>
                      </label>
                    )}
                    <ul>
                      {sec.rows.map((r) => {
                        const id = String(r.pk)
                        const on = picked.has(id)
                        return (
                          <li key={id} className="border-b border-graphite-850 last:border-0">
                            <label className={cn("flex cursor-pointer items-start gap-2.5 py-2 pr-3 text-[13.5px] hover:bg-graphite-900", hasFolders ? "pl-7" : "pl-3", on && "bg-graphite-850 hover:bg-graphite-850")}>
                              <Checkbox className="mt-0.5" checked={on} onCheckedChange={(v) => toggle(id, !!v)} aria-label={`Select ${r.label}`} />
                              <span className="min-w-0 flex-1 break-words">{r.label}</span>
                            </label>
                          </li>
                        )
                      })}
                    </ul>
                  </section>
                )
              })}
            </div>
          )}
        </div>

        <DialogFooter className="items-center sm:justify-between">
          <span className="text-[12.5px] text-muted-foreground">
            <span className="num text-foreground">{picked.size}</span> {noun} ticked
          </span>
          <div className="flex gap-2">
            <Button variant="ghost" size="sm" onClick={onClose}>Cancel</Button>
            <Button
              size="sm"
              variant={destructive ? "destructive" : "default"}
              className="gap-1.5"
              disabled={picked.size === 0}
              onClick={() => onRun([...picked])}
            >
              <Play className="size-3.5" aria-hidden />
              {action.label.replace(/…$/, "")} <span className="num">({picked.size})</span>
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
