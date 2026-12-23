import { useEffect, useState } from "react"
import { Link } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, FileIcon, FolderIcon, Lock, Trash2 } from "lucide-react"
import { api } from "@/lib/api"
import { consoleRouteForClassic, useNav } from "@/lib/nav"
import type { ActionResult } from "@/lib/types"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"

export const DELETE_ACTIONS = new Set(["delete_selected", "delete_with_files"])

type TrashFile = { path: string; owner: string; model: string; is_dir: boolean; size: number | null; size_at_least: number | null }
type DeletePlan = {
  verbose_name: string
  verbose_name_plural: string
  count: number
  objects: string[]
  model_count: { label: string; count: number }[]
  protected: { label: string; href: string | null }[]
  protected_count: number
  perms_needed: string[]
  can_delete: boolean
  plain_delete_removes_files: boolean
  trash: null | {
    items: TrashFile[]
    item_count: number
    skipped: { path: string; owner: string; reason: string }[]
    missing: number
    total_size: number
    sizes_complete: boolean
    retention_days: number
  }
}
type Mode = "delete_with_files" | "delete_selected"
type Open = { resourceKey: string; ids: (string | number)[]; prefer?: string; onDone?: () => void }

// One dialog for the whole app, like ActionFormHost.
let setOpenExternal: ((o: Open | null) => void) | null = null
export function openDeleteDialog(o: Open) {
  setOpenExternal?.(o)
}

export function fmtBytes(n: number | null | undefined) {
  if (n == null) return "—"
  const u = ["B", "KB", "MB", "GB", "TB"]
  let i = 0
  let v = n
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++ }
  return `${v >= 100 || i === 0 ? Math.round(v) : v.toFixed(1)} ${u[i]}`
}

export function DeleteDialogHost() {
  const [open, setOpen] = useState<Open | null>(null)
  useEffect(() => {
    setOpenExternal = setOpen
    return () => { setOpenExternal = null }
  }, [])
  if (!open) return null
  // Keyed so a second open starts fresh.
  return <DeleteDialog key={`${open.resourceKey}:${open.ids.join(",")}`} open={open} close={() => setOpen(null)} />
}

function DeleteDialog({ open, close }: { open: Open; close: () => void }) {
  const [app, model] = open.resourceKey.split(".")
  const qc = useQueryClient()
  const { data: areas } = useNav()
  const [busy, setBusy] = useState(false)
  const [mode, setMode] = useState<Mode | null>(null)
  const { data: plan, error, isLoading } = useQuery({
    queryKey: ["delete-plan", open.resourceKey, open.ids],
    queryFn: () => api.post<DeletePlan>(`/api/r/${app}/${model}/delete-plan`, { ids: open.ids }),
    gcTime: 0,
    staleTime: 0,
  })

  const canTrash = !!plan?.trash
  const hasFiles = (plan?.trash?.item_count ?? 0) > 0
  // Preferred mode: what was clicked, else trash when there are files to move.
  const chosen: Mode | null = mode ?? (plan
    ? (open.prefer === "delete_selected" && plan.can_delete) ? "delete_selected"
      : canTrash && (hasFiles || !plan.can_delete) ? "delete_with_files"
      : plan.can_delete ? "delete_selected" : null
    : null)
  const blocked = !!plan && (plan.protected_count > 0 || plan.perms_needed.length > 0)
  const noun = plan ? (plan.count === 1 ? plan.verbose_name : plan.verbose_name_plural) : ""

  async function run() {
    if (!chosen) return
    setBusy(true)
    try {
      const fields = chosen === "delete_selected" ? [["post", "yes"]] : [["apply", "1"]]
      const res = await api.post<ActionResult>(`/api/r/${app}/${model}/action`, { action: chosen, ids: open.ids, fields })
      let failed = false
      for (const m of res.messages ?? []) {
        if (m.level === "error") { toast.error(m.text); failed = true }
        else if (m.level === "warning") toast.warning(m.text)
        else toast.success(m.text)
      }
      if (res.form) {
        // The server drew a page instead of deleting: something changed since the preview.
        toast.error("The delete was not done. Something changed; reopen the dialog to see why.")
        failed = true
      }
      if (!res.messages?.length && !failed) toast.success("Deleted.")
      qc.invalidateQueries()
      if (!failed) {
        close()
        open.onDone?.()
      }
    } catch (e) {
      toast.error((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog open onOpenChange={(o) => !o && !busy && close()}>
      <DialogContent className="flex max-h-[88vh] flex-col gap-0 p-0 sm:max-w-2xl">
        <DialogHeader className="border-b border-graphite-800 px-6 pb-4 pt-5">
          <DialogTitle className="label text-[20px] font-bold leading-tight">
            {plan ? `Delete ${plan.count} ${noun}` : "Delete"}
          </DialogTitle>
          <DialogDescription asChild>
            <div className="mt-1 text-[13px] leading-relaxed text-graphite-200">
              {plan && plan.objects.length > 0 && (
                <ul className="flex flex-wrap gap-x-3 gap-y-0.5">
                  {plan.objects.map((o, i) => <li key={i} className="num text-[12.5px]">{o}</li>)}
                  {plan.count > plan.objects.length && <li className="text-muted-foreground">and {plan.count - plan.objects.length} more</li>}
                </ul>
              )}
            </div>
          </DialogDescription>
        </DialogHeader>

        <div className="min-h-0 flex-1 overflow-y-auto px-6 py-4 text-[13.5px]">
          {isLoading && <div className="flex flex-col gap-2"><Skeleton className="h-5 w-2/3" /><Skeleton className="h-16 w-full" /><Skeleton className="h-24 w-full" /></div>}
          {error && <p className="text-state-err">{(error as Error).message}</p>}

          {plan && blocked && (
            <section aria-label="What blocks the delete" className="rounded-md border border-state-err/40 bg-state-err/5 p-4">
              <h3 className="mb-1 flex items-center gap-2 font-semibold text-state-err"><Lock className="size-4" aria-hidden /> Can't delete yet</h3>
              {plan.perms_needed.length > 0 && (
                <p className="text-graphite-200">You don't have permission to delete: {plan.perms_needed.join(", ")}.</p>
              )}
              {plan.protected_count > 0 && (
                <>
                  <p className="text-graphite-200">
                    {plan.protected_count === 1 ? "Another row still points" : `${plan.protected_count} other rows still point`} at
                    {plan.count === 1 ? " it" : " them"}. Delete {plan.protected_count === 1 ? "it" : "those"} first, or point
                    {plan.protected_count === 1 ? " it" : " them"} somewhere else.
                  </p>
                  <ul className="mt-2 flex flex-col gap-1">
                    {plan.protected.map((p, i) => {
                      const to = p.href ? consoleRouteForClassic(p.href, areas) : null
                      return (
                        <li key={i} className="text-[13px]">
                          {to ? <Link to={to} onClick={close} className="underline decoration-graphite-600 underline-offset-2 hover:decoration-fluoro">{p.label}</Link>
                            : p.href ? <a href={p.href} className="inline-flex items-center gap-1 underline decoration-graphite-600 underline-offset-2">{p.label} <ArrowUpRight className="size-3" /></a>
                            : p.label}
                        </li>
                      )
                    })}
                    {plan.protected_count > plan.protected.length && <li className="text-muted-foreground">and {plan.protected_count - plan.protected.length} more</li>}
                  </ul>
                </>
              )}
            </section>
          )}

          {plan && !blocked && (
            <div className="flex flex-col gap-5">
              {canTrash && plan.can_delete && (
                <div role="radiogroup" aria-label="How to delete" className="grid gap-2 sm:grid-cols-2">
                  <ModeCard on={chosen === "delete_with_files"} onPick={() => setMode("delete_with_files")}
                    title="Delete with files"
                    body={hasFiles
                      ? `Moves ${plan.trash!.item_count} path${plan.trash!.item_count === 1 ? "" : "s"} (${fmtBytes(plan.trash!.total_size)}${plan.trash!.sizes_complete ? "" : "+"}) to the trash. Purged after ${plan.trash!.retention_days} days.`
                      : "No files on disk to move; deletes the rows."} />
                  <ModeCard on={chosen === "delete_selected"} onPick={() => setMode("delete_selected")}
                    title="Delete rows only"
                    body={plan.plain_delete_removes_files
                      ? "This tab also deletes the files right away, for good. No trash."
                      : "The files stay where they are on disk."} />
                </div>
              )}

              {plan.model_count.length > 0 && (
                <section aria-label="Rows deleted">
                  <h3 className="label mb-1.5 text-[12px] font-bold uppercase tracking-[0.06em] text-graphite-400">Rows deleted</h3>
                  <ul className="flex flex-wrap gap-1.5">
                    {plan.model_count.map((m) => (
                      <li key={m.label} className="rounded-[3px] border border-graphite-800 px-2 py-0.5 text-[12.5px]">
                        <span className="num mr-1.5">{m.count.toLocaleString()}</span>{m.label}
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              {chosen === "delete_with_files" && plan.trash && (
                <section aria-label="Files moved to the trash">
                  <h3 className="label mb-1.5 flex items-baseline gap-2 text-[12px] font-bold uppercase tracking-[0.06em] text-graphite-400">
                    To the trash
                    <span className="num ml-auto text-[12px] font-normal normal-case tracking-normal text-graphite-200">
                      {fmtBytes(plan.trash.total_size)}{plan.trash.sizes_complete ? "" : "+"}
                    </span>
                  </h3>
                  {plan.trash.items.length === 0 ? (
                    <p className="text-muted-foreground">Nothing on disk belongs to {plan.count === 1 ? "this row" : "these rows"}.</p>
                  ) : (
                    <ul className="divide-y divide-graphite-850 rounded-md border border-graphite-800">
                      {plan.trash.items.map((f) => (
                        <li key={f.path} className="flex items-start gap-2.5 px-3 py-2">
                          {f.is_dir ? <FolderIcon className="mt-0.5 size-3.5 shrink-0 text-graphite-400" aria-label="folder" /> : <FileIcon className="mt-0.5 size-3.5 shrink-0 text-graphite-400" aria-label="file" />}
                          <div className="min-w-0 flex-1">
                            <div className="num break-all text-[12.5px]">{f.path}</div>
                            <div className="text-[11.5px] text-muted-foreground">{f.owner}</div>
                          </div>
                          <span className="num shrink-0 text-[12.5px] text-graphite-200">
                            {f.size != null ? fmtBytes(f.size) : `≥ ${fmtBytes(f.size_at_least)}`}
                          </span>
                        </li>
                      ))}
                      {plan.trash.item_count > plan.trash.items.length && (
                        <li className="px-3 py-2 text-muted-foreground">and {plan.trash.item_count - plan.trash.items.length} more</li>
                      )}
                    </ul>
                  )}
                  {plan.trash.skipped.length > 0 && (
                    <div className="mt-3">
                      <h4 className="mb-1 text-[12.5px] font-semibold text-state-warn">Left in place</h4>
                      <ul className="flex flex-col gap-1">
                        {plan.trash.skipped.map((s) => (
                          <li key={s.path} className="text-[12.5px]"><span className="num break-all">{s.path}</span> <span className="text-muted-foreground">— {s.reason}</span></li>
                        ))}
                      </ul>
                    </div>
                  )}
                  <p className="mt-3 text-[12.5px] leading-relaxed text-muted-foreground">
                    Kept for {plan.trash.retention_days} days, then removed for good. Until then you can put the files back from
                    <Link to="/more/trash.trashitem" onClick={close} className="mx-1 underline underline-offset-2">More → Trash</Link>
                    (the rows stay deleted).
                  </p>
                </section>
              )}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2 border-t border-graphite-800 px-6 py-3.5">
          <Button type="button" variant="ghost" onClick={close} disabled={busy}>{blocked ? "Close" : "Cancel"}</Button>
          {plan && !blocked && chosen && (
            <Button type="button" variant="destructive" onClick={run} disabled={busy}>
              <Trash2 className="size-3.5" />
              {busy ? "Deleting…" : chosen === "delete_with_files" && hasFiles ? "Delete and move files to trash" : `Delete ${plan.count} ${noun}`}
            </Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}

function ModeCard({ on, onPick, title, body }: { on: boolean; onPick: () => void; title: string; body: string }) {
  return (
    <button type="button" role="radio" aria-checked={on} onClick={onPick}
      className={cn("flex flex-col gap-1 rounded-md px-3.5 py-3 text-left outline-none focus-visible:ring-2 focus-visible:ring-fluoro/60",
        on ? "band" : "bg-graphite-850 hover:bg-graphite-800")}>
      <span className="text-[13.5px] font-semibold">{title}</span>
      <span className={cn("text-[12.5px] leading-snug", on ? "" : "text-muted-foreground")}>{body}</span>
    </button>
  )
}
