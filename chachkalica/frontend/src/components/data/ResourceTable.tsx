import { useEffect, useMemo, useRef, useState } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient, keepPreviousData } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, ChevronsUpDown, ListFilter, Play, RotateCw, Search, X } from "lucide-react"
import { api, submitClassicAction } from "@/lib/api"
import { consoleRouteForClassic, nativeActionRoute, routes, useNav } from "@/lib/nav"
import type { ActionResult, ResourceList } from "@/lib/types"
import { CellView } from "./CellView"
import { ScrollFade } from "./ScrollFade"
import { DRAG_TYPE, MoveMenu } from "./FolderBar"
import { openActionForm } from "./ActionForm"
import { ActionBar, isDestructive } from "./ActionBar"
import { DELETE_ACTIONS, openDeleteDialog } from "./DeleteDialog"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"

// "_status" is the status gate above the table, not a filter.
const OWN_PARAMS = new Set(["q", "o", "p", "_status", "_stale"])

// The admin builds filter links from the current params, folder included,
// so a filter choice keeps you in the folder you are in.
/** An admin filter link, keeping the console's time window (the admin doesn't know ``_since``). */
function cleanParams(qs: string, current: URLSearchParams) {
  const next = new URLSearchParams(qs)
  const since = current.get("_since")
  if (since) next.set("_since", since)
  return next
}

/** Run an admin action and route its outcome: toast, navigate, or hand off to classic. */
export function useRunAction(resourceKey: string, onDone?: () => void) {
  const [app, model] = resourceKey.split(".")
  const navigate = useNavigate()
  const { data: areas } = useNav()
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (v: { action: string; ids: (string | number)[]; all?: boolean }): Promise<ActionResult> => {
      // Deletes get the console's own dialog (cascade, blockers, files to trash).
      if (!v.all && DELETE_ACTIONS.has(v.action)) return { ok: true, delete: true }
      const native = v.all ? null : nativeActionRoute(resourceKey, v.action, v.ids)
      if (native) return { ok: true, native }
      return api.post<ActionResult>(`/api/r/${app}/${model}/action`, v)
    },
    onSuccess: (res, v) => {
      if (res.delete) {
        openDeleteDialog({ resourceKey, ids: v.ids, prefer: v.action, onDone })
        return
      }
      if (res.native) {
        onDone?.()
        navigate(res.native)
        return
      }
      if (res.form) {
        openActionForm({ resourceKey, action: v.action, ids: v.ids, form: res.form })
        return
      }
      if (res.classic_form) {
        toast.message("This action continues on its classic page…")
        submitClassicAction(res.classic_form.url, v.action, v.ids)
        return
      }
      for (const m of res.messages ?? []) {
        if (m.level === "error") toast.error(m.text)
        else if (m.level === "warning") toast.warning(m.text)
        else toast.success(m.text)
      }
      if (!res.messages?.length) toast.success("Done.")
      qc.invalidateQueries()
      onDone?.()
      if (res.redirect) {
        const inApp = consoleRouteForClassic(res.redirect, areas)
        if (inApp) navigate(inApp)
        else window.location.href = res.redirect
      }
    },
    onError: (e: Error) => toast.error(e.message),
  })
}

/** One subscription shared by the page header and the table. */
export function useResourceList(resourceKey: string) {
  const [app, model] = resourceKey.split(".")
  const [params] = useSearchParams()
  const qs = params.toString()
  return useQuery({
    queryKey: ["resource", resourceKey, qs],
    queryFn: () => api.get<ResourceList>(`/api/r/${app}/${model}/${qs ? `?${qs}` : ""}`),
    placeholderData: keepPreviousData,
    // Stale-label checks walk every dataset on the data machine: not every 15 s.
    refetchInterval: params.get("_stale") ? 120_000 : 15_000,
  })
}

export function ResourceTable({ area, resourceKey }: { area: string; resourceKey: string }) {
  const [params, setParams] = useSearchParams()
  const navigate = useNavigate()
  const qs = params.toString()
  const { data, isLoading, isFetching, error } = useResourceList(resourceKey)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [search, setSearch] = useState(params.get("q") ?? "")
  useEffect(() => setSelected(new Set()), [resourceKey, qs])
  useEffect(() => setSearch(params.get("q") ?? ""), [params])
  const runAction = useRunAction(resourceKey, () => setSelected(new Set()))
  const opened = lastOpened(resourceKey)

  // Guide words: the first and last row in view, recomputed as the table scrolls.
  const rowRefs = useRef<(HTMLTableRowElement | null)[]>([])
  const [inView, setInView] = useState<[number, number] | null>(null)
  useEffect(() => {
    const visible = new Set<number>()
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          const i = Number((e.target as HTMLElement).dataset.index)
          if (e.isIntersecting) visible.add(i)
          else visible.delete(i)
        }
        if (visible.size) setInView([Math.min(...visible), Math.max(...visible)])
      },
      { rootMargin: "-130px 0px 0px 0px" },
    )
    rowRefs.current.forEach((el) => el && io.observe(el))
    return () => io.disconnect()
  }, [data])

  const activeFilters = useMemo(() => {
    const out: { key: string; value: string }[] = []
    params.forEach((value, key) => {
      if (!OWN_PARAMS.has(key) && key !== "folder") out.push({ key, value })
    })
    return out
  }, [params])

  if (error) return <ErrorPanel message={(error as Error).message} />
  if (isLoading || !data) return <TableSkeleton />

  const order = params.get("o") ?? ""
  const [primary] = order.split(".")
  const sortIndex = primary ? Math.abs(Number(primary)) : null
  const sortDesc = primary?.startsWith("-")

  function setParam(key: string, value: string | null) {
    const next = new URLSearchParams(params)
    if (value === null || value === "") next.delete(key)
    else next.set(key, value)
    if (key !== "p") next.delete("p")
    setParams(next)
  }

  const allIds = data.rows.map((r) => String(r.pk))
  const allChecked = allIds.length > 0 && allIds.every((id) => selected.has(id))
  const firstLabel = inView ? data.rows[inView[0]]?.label : data.rows[0]?.label
  const lastLabel = inView ? data.rows[inView[1]]?.label : data.rows[data.rows.length - 1]?.label

  const folders = data.folders
  // The bar lists subfolders, not the open folder; the breadcrumb ends on it.
  const inFolder = folders?.current != null ? folders.path[folders.path.length - 1] : undefined

  return (
    <div className="flex flex-col gap-3">
      <ActionBar
        data={data}
        resourceKey={resourceKey}
        selected={selected}
        pending={runAction.isPending}
        onRun={(action, ids) => runAction.mutate({ action, ids })}
      />
      <div className="flex flex-wrap items-center gap-2">
        {data.search_enabled && (
          <form
            className="relative"
            onSubmit={(e) => {
              e.preventDefault()
              setParam("q", search.trim())
            }}
          >
            <Search className="pointer-events-none absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <Input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={`Search ${data.verbose_name_plural}`}
              aria-label={`Search ${data.verbose_name_plural}`}
              className="h-8 w-64 pl-8"
            />
          </form>
        )}
        {data.filters.map((f) => {
          const current = f.choices.find((c) => c.selected)
          const isAll = !current || current === f.choices[0]
          return (
            <Popover key={f.title}>
              <PopoverTrigger asChild>
                <Button variant="outline" size="sm" className={cn("h-8 gap-1.5", !isAll && "border-fluoro/60 text-fluoro")}>
                  <ListFilter className="size-3.5" aria-hidden />
                  <span className="capitalize">{f.title}</span>
                  {!isAll && <span className="max-w-32 truncate font-normal text-foreground">: {current?.label}</span>}
                </Button>
              </PopoverTrigger>
              <PopoverContent align="start" className="max-h-80 w-60 overflow-y-auto p-1">
                {f.choices.map((c) => (
                  <button
                    key={c.query + c.label}
                    onClick={() => setParams(cleanParams(c.query, params))}
                    className={cn(
                      "flex w-full items-center rounded-sm px-2 py-1.5 text-left text-[13px] hover:bg-accent",
                      c.selected && "bg-accent font-medium text-fluoro",
                    )}
                  >
                    {c.label}
                  </button>
                ))}
              </PopoverContent>
            </Popover>
          )
        })}
        {activeFilters.length > 0 && (
          <Button variant="ghost" size="sm" className="h-8 text-muted-foreground" onClick={() => {
            const next = new URLSearchParams()
            if (params.get("q")) next.set("q", params.get("q")!)
            if (params.get("folder")) next.set("folder", params.get("folder")!)
            if (params.get("_status")) next.set("_status", params.get("_status")!)
            params.getAll("_stale").forEach((v) => next.append("_stale", v))
            setParams(next)
          }}>
            <X className="size-3.5" /> Clear filters
          </Button>
        )}
        <div className="ml-auto flex items-center gap-2">
          {isFetching && <span className="text-[12px] text-muted-foreground">Refreshing…</span>}
          {folders && (
            <MoveMenu folders={folders} resourceKey={resourceKey} ids={[...selected]} disabled={selected.size === 0} />
          )}
          {data.actions.length > 0 && (
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button size="sm" className="h-8 gap-1.5" disabled={selected.size === 0 || runAction.isPending}>
                  <Play className="size-3.5" aria-hidden />
                  {selected.size ? <>Act on <span className="num">{selected.size}</span></> : "Select rows to act"}
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="max-h-[70vh] w-80 overflow-y-auto">
                <DropdownMenuLabel>
                  <span className="num">{selected.size}</span> {selected.size === 1 ? data.verbose_name : data.verbose_name_plural} selected
                </DropdownMenuLabel>
                {data.actions.map((a) => (
                  <DropdownMenuItem
                    key={a.name}
                    onSelect={() => runAction.mutate({ action: a.name, ids: [...selected] })}
                    className={cn(isDestructive(a.name) && "mt-1 border-t border-graphite-800 pt-2 text-state-err focus:text-state-err")}
                  >
                    {a.label}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
          )}
        </div>
      </div>

      <div className="sticky top-[88px] z-10 -mb-3 flex items-center gap-2 rounded-t-md border border-b-0 border-graphite-800 bg-graphite-900 px-3 py-1.5 text-[12px] text-graphite-400">
        <span className="label font-bold uppercase tracking-[0.06em]">
          {inFolder ? inFolder.name : data.verbose_name_plural}
        </span>
        {data.rows.length > 0 && (
          <span className="min-w-0 truncate" aria-live="polite">
            <span className="text-graphite-200">{clip(firstLabel)}</span>
            <span className="px-1.5">–</span>
            <span className="text-graphite-200">{clip(lastLabel)}</span>
          </span>
        )}
        <span className="num ml-auto shrink-0">
          {data.count.toLocaleString()}{data.count !== data.total && <> of {data.total.toLocaleString()}</>}
        </span>
      </div>
      <ScrollFade className="rounded-b-md border border-graphite-800">
        <table className="w-full border-collapse text-[13.5px]">
          <thead className="bg-graphite-900">
            <tr className="border-b border-graphite-800 text-left">
              <th className="w-9 px-3 py-2">
                <Checkbox
                  aria-label="Select all rows on this page"
                  checked={allChecked}
                  onCheckedChange={(v) => setSelected(v ? new Set(allIds) : new Set())}
                />
              </th>
              {data.columns.map((c) => {
                const sorted = sortIndex === c.order_index
                return (
                  <th key={c.name} scope="col" className={cn("whitespace-nowrap px-3 py-2 font-medium text-graphite-400", c.kind === "number" && "text-right")}>
                    {c.header_action && (() => {
                      const ha = c.header_action
                      const none = selected.size === 0
                      return (
                        <Button
                          variant="outline" size="sm" title={ha.title || undefined}
                          className="mb-1 flex h-6 gap-1 px-2 text-[11.5px] normal-case tracking-normal"
                          disabled={runAction.isPending || (none && !ha.all_when_none)}
                          onClick={() => {
                            if (none) {
                              if (!window.confirm(`No ${data.verbose_name_plural} ticked — ${ha.label.toLowerCase()} every ${data.verbose_name}?`)) return
                              runAction.mutate({ action: ha.action, ids: [], all: true })
                            } else {
                              runAction.mutate({ action: ha.action, ids: [...selected] })
                            }
                          }}
                        >
                          <RotateCw className={cn("size-3", runAction.isPending && "animate-spin")} aria-hidden />
                          {ha.label}{!none && <span className="num">({selected.size})</span>}
                        </Button>
                      )
                    })()}
                    {c.sortable ? (
                      <button
                        className={cn("label inline-flex items-center gap-1 text-[12.5px] font-semibold uppercase tracking-[0.04em] hover:text-foreground", sorted && "text-foreground")}
                        onClick={() => setParam("o", sorted && !sortDesc ? `-${c.order_index}` : `${c.order_index}`)}
                        aria-sort={sorted ? (sortDesc ? "descending" : "ascending") : "none"}
                      >
                        {c.label}
                        {sorted ? (sortDesc ? <ArrowDown className="size-3.5" /> : <ArrowUp className="size-3.5" />) : <ChevronsUpDown className="size-3 opacity-40" />}
                      </button>
                    ) : (
                      <span className="label text-[12.5px] font-semibold uppercase tracking-[0.04em]">{c.label}</span>
                    )}
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {data.rows.map((r, i) => {
              const id = String(r.pk)
              const isSel = selected.has(id)
              return (
                <tr
                  key={id}
                  ref={(el) => { rowRefs.current[i] = el }}
                  data-index={i}
                  draggable={!!folders}
                  onDragStart={(e) => {
                    // Drag the whole selection when the row is part of it, otherwise just this row.
                    const ids = isSel ? [...selected] : [id]
                    e.dataTransfer.setData(DRAG_TYPE, JSON.stringify(ids))
                    e.dataTransfer.effectAllowed = "move"
                    const ghost = document.createElement("div")
                    ghost.textContent = ids.length === 1 ? r.label : `${ids.length} ${data.verbose_name_plural}`
                    ghost.className = "band fixed -left-[999px] top-0 rounded-[3px] px-2.5 py-1 text-[12.5px] font-medium"
                    document.body.appendChild(ghost)
                    e.dataTransfer.setDragImage(ghost, 12, 12)
                    setTimeout(() => ghost.remove(), 0)
                  }}
                  onClick={(e) => {
                    if ((e.target as HTMLElement).closest("a,button,[role=checkbox]")) return
                    rememberOpened(resourceKey, id)
                    navigate(routes.detail(area, resourceKey, r.pk))
                  }}
                  className={cn(
                    "cursor-pointer border-b border-graphite-850 last:border-0 hover:bg-graphite-900",
                    isSel && "bg-graphite-850 hover:bg-graphite-850",
                    opened === id && "band-v",
                  )}
                >
                  <td className="px-3 py-2 align-top">
                    <Checkbox
                      aria-label={`Select ${r.label}`}
                      checked={isSel}
                      onCheckedChange={(v) => {
                        const next = new Set(selected)
                        if (v) next.add(id)
                        else next.delete(id)
                        setSelected(next)
                      }}
                    />
                  </td>
                  {data.columns.map((c, ci) => (
                    <td key={c.name} className={cn("px-3 py-2 align-top", c.kind === "number" || typeof r.cells[c.name]?.value === "number" ? "whitespace-nowrap text-right" : "max-w-[16rem] break-words", ci === 0 && "min-w-52 max-w-[20rem] font-medium [&_a]:no-underline [&_a:hover]:underline")}>
                      <CellView cell={r.cells[c.name]} kind={c.kind} name={c.name} clamp />
                    </td>
                  ))}
                </tr>
              )
            })}
          </tbody>
        </table>
        </ScrollFade>
        {data.rows.length === 0 && (
          <div className="-mt-3 flex flex-col items-start gap-2 rounded-b-md border border-t-0 border-graphite-800 px-4 py-10">
            <p className="text-[15px] font-medium">
              {activeFilters.length || params.get("q")
                ? `No ${data.verbose_name_plural} match these filters.`
                : inFolder ? `“${inFolder.name}” is empty.`
                : folders && !folders.showing_all && data.total > 0 ? `Every ${data.verbose_name} is filed in a folder.`
                : `No ${data.verbose_name_plural} yet.`}
            </p>
            <p className="text-[13px] text-muted-foreground">
              {inFolder && !activeFilters.length && !params.get("q")
                ? "Drag rows onto this folder from another view, or select rows and use Move to folder."
                : folders && !folders.showing_all && !folders.current && data.total > 0 && !activeFilters.length && !params.get("q")
                ? "Open a folder above, or All to see every row at once."
                : activeFilters.length || params.get("q")
                ? "Clear the search or filters to see everything on this project."
                : data.can_add ? "New ones appear here as soon as they are created, from here or from the classic admin." : "Rows show up here when jobs or syncs create them."}
            </p>
          </div>
        )}

      {data.pages > 1 && (
        <div className="flex items-center justify-end gap-2 text-[13px] text-muted-foreground">
          <span>
            Page <span className="num text-foreground">{data.page}</span> of <span className="num">{data.pages}</span>
          </span>
          <Button variant="outline" size="icon" className="size-8" aria-label="Previous page" disabled={data.page <= 1} onClick={() => setParam("p", String(data.page - 1))}>
            <ChevronLeft className="size-4" />
          </Button>
          <Button variant="outline" size="icon" className="size-8" aria-label="Next page" disabled={data.page >= data.pages} onClick={() => setParam("p", String(data.page + 1))}>
            <ChevronRight className="size-4" />
          </Button>
        </div>
      )}
    </div>
  )
}

function clip(s: string | undefined, n = 42) {
  const id = s?.match(/#\d+/)
  if (id) return id[0]
  if (!s) return ""
  return s.length > n ? `${s.slice(0, n - 1)}…` : s
}

// The row you last opened wears the tape when you come back to its list.
function rememberOpened(key: string, id: string) {
  try { sessionStorage.setItem(`chk.opened.${key}`, id) } catch { /* not essential */ }
}
function lastOpened(key: string): string | null {
  try { return sessionStorage.getItem(`chk.opened.${key}`) } catch { return null }
}

export function TableSkeleton() {
  return (
    <div className="flex flex-col gap-2" aria-busy="true" aria-label="Loading">
      <Skeleton className="h-8 w-80" />
      {Array.from({ length: 8 }).map((_, i) => (
        <Skeleton key={i} className="h-9 w-full" style={{ opacity: 1 - i * 0.1 }} />
      ))}
    </div>
  )
}

export function ErrorPanel({ message }: { message: string }) {
  return (
    <div role="alert" className="rounded-md border border-state-err/40 bg-state-err/5 px-4 py-3 text-[13.5px]">
      <p className="font-medium text-state-err">This page could not load.</p>
      <p className="mt-1 text-graphite-200">{message}</p>
      <p className="mt-1 text-muted-foreground">Reload to try again; if it keeps failing, the classic admin page still works.</p>
    </div>
  )
}
