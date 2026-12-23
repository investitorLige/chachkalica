import { Fragment, useState } from "react"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import {
  ChevronRight, Folder, FolderInput, FolderOpen, FolderPlus, FolderTree, Layers, MoreHorizontal, Pencil, Trash2,
} from "lucide-react"
import { api } from "@/lib/api"
import type { ResourceList } from "@/lib/types"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from "@/components/ui/dialog"
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"

type Folders = NonNullable<ResourceList["folders"]>
export type FolderTarget = number | "root"
export const DRAG_TYPE = "application/x-chk-rows"

type OpResult = { folder?: { id: number; name: string }; created?: boolean; message?: string; parent?: number | null }

/** Folder operations for one list, on the current front (main or a section). */
export function useFolderOps(resourceKey: string) {
  const [app, model] = resourceKey.split(".")
  const qc = useQueryClient()
  const refresh = () => qc.invalidateQueries({ queryKey: ["resource", resourceKey] })
  const move = useMutation({
    mutationFn: (v: { ids: (string | number)[]; folder?: FolderTarget; new_folder?: string; parent?: number | null }) =>
      api.post<{ message: string; folder: { id: number; name: string } | null }>(`/api/r/${app}/${model}/move`, v),
    onSuccess: (r) => { toast.success(r.message); refresh() },
    onError: (e: Error) => toast.error(e.message),
  })
  const op = useMutation({
    mutationFn: (v: { op: "create" | "rename" | "move" | "delete"; name?: string; folder?: number; parent?: FolderTarget | null }) =>
      api.post<OpResult>(`/api/r/${app}/${model}/folders`, v),
    onSuccess: (r, v) => {
      if (v.op === "delete" || v.op === "move") toast.success(r.message ?? "Done.")
      else if (v.op === "create" && r.created === false) toast.message(`“${r.folder?.name}” already exists. Opened it.`)
      refresh()
    },
    onError: (e: Error) => toast.error(e.message),
  })
  return { move, op }
}

type DialogState =
  | null
  | { kind: "create" }
  | { kind: "rename" | "delete" | "move"; id: number; name: string }

/**
 * The list's folders, exactly as the classic changelist has them: the top
 * level holds unfiled rows, each folder its own rows plus subfolders, All
 * ignores folders. A breadcrumb leads back up; rows can be dragged onto any
 * crumb or subfolder.
 */
export function FolderBar({
  folders, resourceKey, totalLabel, onOpen,
}: {
  folders: Folders
  resourceKey: string
  totalLabel: string
  onOpen: (folder: string | null) => void
}) {
  const { move, op } = useFolderOps(resourceKey)
  const [dialog, setDialog] = useState<DialogState>(null)
  const [name, setName] = useState("")
  const [dest, setDest] = useState<string>("root")
  const [over, setOver] = useState<string | null>(null)
  const atRoot = folders.current === null && !folders.showing_all
  const path = folders.current !== null ? folders.path : []
  const current = path[path.length - 1]
  const parentId = path.length > 1 ? path[path.length - 2].id : null

  function dropProps(target: FolderTarget) {
    const key = String(target)
    return {
      onDragOver: (e: React.DragEvent) => {
        if (!e.dataTransfer.types.includes(DRAG_TYPE)) return
        e.preventDefault()
        e.dataTransfer.dropEffect = "move"
        setOver(key)
      },
      onDragLeave: () => setOver((o) => (o === key ? null : o)),
      onDrop: (e: React.DragEvent) => {
        setOver(null)
        const raw = e.dataTransfer.getData(DRAG_TYPE)
        if (!raw) return
        e.preventDefault()
        move.mutate({ ids: JSON.parse(raw), folder: target })
      },
    }
  }

  function submit() {
    if (!dialog) return
    if (dialog.kind === "create") {
      op.mutate({ op: "create", name, parent: folders.current }, {
        onSuccess: (r) => { setDialog(null); if (r.folder) onOpen(String(r.folder.id)) },
      })
    } else if (dialog.kind === "rename") {
      op.mutate({ op: "rename", folder: dialog.id, name }, { onSuccess: () => setDialog(null) })
    } else if (dialog.kind === "move") {
      op.mutate({ op: "move", folder: dialog.id, parent: dest === "root" ? "root" : Number(dest) }, { onSuccess: () => setDialog(null) })
    } else {
      op.mutate({ op: "delete", folder: dialog.id }, {
        onSuccess: (r) => { setDialog(null); onOpen(r.parent != null ? String(r.parent) : null) },
      })
    }
  }

  const folderMenu = current && (
    <DropdownMenu>
      <DropdownMenuTrigger className="-mr-1 ml-0.5 rounded-sm p-0.5 hover:bg-graphite-700" aria-label={`Folder options for ${current.name}`}>
        <MoreHorizontal className="size-3.5" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start">
        <DropdownMenuItem onSelect={() => { setName(current.name); setDialog({ kind: "rename", ...current }) }}>
          <Pencil className="size-3.5" /> Rename
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => { setDest(parentId === null ? "root" : String(parentId)); setDialog({ kind: "move", ...current }) }}>
          <FolderTree className="size-3.5" /> Move folder…
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem className="text-state-err focus:text-state-err" onSelect={() => setDialog({ kind: "delete", ...current })}>
          <Trash2 className="size-3.5" /> Delete folder…
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )

  const parentLabel = parentId === null ? "the top level" : `“${path[path.length - 2].name}”`

  return (
    <>
      <nav aria-label="Folders" className="flex flex-wrap items-center gap-1">
        <Chip active={atRoot} dropTarget={over === "root"} onClick={() => onOpen(null)} {...dropProps("root")}
          icon={atRoot ? <FolderOpen className="size-3.5" /> : <Folder className="size-3.5" />}>
          Top level
        </Chip>
        {path.map((p, i) => {
          const last = i === path.length - 1
          return (
            <Fragment key={p.id}>
              <ChevronRight className="size-3.5 text-graphite-500" aria-hidden />
              <Chip active={last} dropTarget={over === String(p.id)} onClick={() => onOpen(String(p.id))} {...dropProps(p.id)}
                icon={last ? <FolderOpen className="size-3.5" /> : <Folder className="size-3.5" />}
                menu={last ? folderMenu : undefined}>
                {p.name}
              </Chip>
            </Fragment>
          )
        })}

        {folders.items.length > 0 && <span className="mx-1 h-4 w-px bg-graphite-700" aria-hidden />}
        {folders.items.map((f) => (
          <Chip key={f.id} active={false} dropTarget={over === String(f.id)} onClick={() => onOpen(String(f.id))} {...dropProps(f.id)}
            icon={<Folder className="size-3.5" />} count={f.count}>
            {f.name}
          </Chip>
        ))}

        <span className="mx-1 h-4 w-px bg-graphite-700" aria-hidden />
        <Chip active={folders.showing_all} onClick={() => onOpen("all")} icon={<Layers className="size-3.5" />}>
          All {totalLabel}
        </Chip>
        <button
          onClick={() => { setName(""); setDialog({ kind: "create" }) }}
          className="ml-1 inline-flex h-7 items-center gap-1.5 rounded-[3px] px-2 text-[12.5px] text-muted-foreground hover:bg-graphite-900 hover:text-foreground focus-visible:outline-2 focus-visible:outline-fluoro"
        >
          <FolderPlus className="size-3.5" /> {current ? "New subfolder" : "New folder"}
        </button>
      </nav>
      {folders.searching_all && (
        <p className="-mt-1 text-[12.5px] text-muted-foreground">Searching every folder, not just the top level.</p>
      )}
      {folders.searching_subtree && (
        <p className="-mt-1 text-[12.5px] text-muted-foreground">Searching this folder and its subfolders.</p>
      )}

      <Dialog open={dialog !== null} onOpenChange={(o) => !o && setDialog(null)}>
        <DialogContent className="sm:max-w-md">
          <form onSubmit={(e) => { e.preventDefault(); submit() }} className="contents">
            <DialogHeader>
              <DialogTitle>
                {dialog?.kind === "create" ? (current ? `New folder in “${current.name}”` : "New folder")
                  : dialog?.kind === "rename" ? "Rename folder"
                  : dialog?.kind === "move" ? `Move “${dialog.name}”`
                  : `Delete “${dialog && "name" in dialog ? dialog.name : ""}”?`}
              </DialogTitle>
              <DialogDescription>
                {dialog?.kind === "delete"
                  ? `Its rows and subfolders move up to ${parentLabel}. Nothing else is deleted.`
                  : dialog?.kind === "move"
                  ? "The folder moves with everything inside it."
                  : "Folders belong to this list on this project, and match the classic admin’s folders."}
              </DialogDescription>
            </DialogHeader>
            {(dialog?.kind === "create" || dialog?.kind === "rename") && (
              <Input autoFocus value={name} onChange={(e) => setName(e.target.value)} maxLength={100} placeholder="Folder name" aria-label="Folder name" />
            )}
            {dialog?.kind === "move" && (
              <Select value={dest} onValueChange={setDest}>
                <SelectTrigger className="w-full" aria-label="Move into"><SelectValue /></SelectTrigger>
                <SelectContent className="max-h-[50vh]">
                  <SelectItem value="root">Top level</SelectItem>
                  {folders.tree.filter((t) => t.can_hold_current).map((t) => (
                    <SelectItem key={t.id} value={String(t.id)}>
                      <span style={{ paddingLeft: t.depth * 14 }} className="inline-flex items-center gap-1.5">
                        <Folder className="size-3.5" /> {t.name}
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
            <DialogFooter>
              <Button type="button" variant="ghost" onClick={() => setDialog(null)}>Cancel</Button>
              <Button type="submit" variant={dialog?.kind === "delete" ? "destructive" : "default"}
                disabled={op.isPending || ((dialog?.kind === "create" || dialog?.kind === "rename") && !name.trim())}>
                {dialog?.kind === "create" ? "Create folder" : dialog?.kind === "rename" ? "Rename" : dialog?.kind === "move" ? "Move folder" : "Delete folder"}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </>
  )
}

function Chip({
  active, dropTarget, onClick, icon, count, menu, children, ...drop
}: {
  active: boolean
  dropTarget?: boolean
  onClick: () => void
  icon: React.ReactNode
  count?: number
  menu?: React.ReactNode
  children: React.ReactNode
} & Partial<Pick<React.HTMLAttributes<HTMLDivElement>, "onDragOver" | "onDragLeave" | "onDrop">>) {
  return (
    <div
      {...drop}
      className={cn(
        "relative inline-flex h-7 items-center rounded-[3px] text-[12.5px] transition-colors",
        active ? "band-v bg-graphite-800 pl-1 font-medium text-foreground" : "text-graphite-200 hover:bg-graphite-900",
        dropTarget && "bg-fluoro text-fluoro-ink outline-2 outline-dashed outline-offset-1 outline-fluoro",
      )}
    >
      <button onClick={onClick} aria-current={active ? "true" : undefined}
        className="inline-flex h-full items-center gap-1.5 rounded-[3px] px-2 focus-visible:outline-2 focus-visible:outline-fluoro">
        {icon}
        <span className="max-w-48 truncate">{children}</span>
        {count !== undefined && <span className={cn("num text-[11.5px]", dropTarget ? "text-fluoro-ink-soft" : "text-muted-foreground")}>{count}</span>}
      </button>
      {menu && <span className="pr-1.5">{menu}</span>}
    </div>
  )
}

/** "Move to folder" for the current selection: the whole tree, indented. */
export function MoveMenu({
  folders, resourceKey, ids, disabled,
}: {
  folders: Folders
  resourceKey: string
  ids: string[]
  disabled: boolean
}) {
  const { move } = useFolderOps(resourceKey)
  const [creating, setCreating] = useState(false)
  const [name, setName] = useState("")
  const here = folders.current !== null ? folders.path[folders.path.length - 1] : undefined
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="outline" size="sm" className="h-8 gap-1.5" disabled={disabled || move.isPending}>
            <FolderInput className="size-3.5" aria-hidden /> Move to folder
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="max-h-[60vh] w-72 overflow-y-auto">
          <DropdownMenuLabel><span className="num">{ids.length}</span> selected</DropdownMenuLabel>
          <DropdownMenuItem disabled={folders.current === null && !folders.showing_all} onSelect={() => move.mutate({ ids, folder: "root" })}>
            <Folder className="size-3.5" /> Top level
          </DropdownMenuItem>
          {folders.tree.map((f) => (
            <DropdownMenuItem key={f.id} disabled={f.id === folders.current} title={f.label}
              onSelect={() => move.mutate({ ids, folder: f.id })}>
              <span style={{ paddingLeft: f.depth * 14 }} className="inline-flex min-w-0 items-center gap-1.5">
                <Folder className="size-3.5 shrink-0" /> <span className="truncate">{f.name}</span>
              </span>
              <span className="num ml-auto text-[11.5px] text-muted-foreground">{f.count}</span>
            </DropdownMenuItem>
          ))}
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => { setName(""); setCreating(true) }}>
            <FolderPlus className="size-3.5" /> {here ? "New subfolder here…" : "New folder…"}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <Dialog open={creating} onOpenChange={setCreating}>
        <DialogContent className="sm:max-w-md">
          <form onSubmit={(e) => {
            e.preventDefault()
            move.mutate({ ids, new_folder: name, parent: folders.current }, { onSuccess: () => setCreating(false) })
          }} className="contents">
            <DialogHeader>
              <DialogTitle>Move <span className="num">{ids.length}</span> to a new folder</DialogTitle>
              <DialogDescription>
                {here ? `The folder is created inside “${here.name}”, then the selection moves into it.`
                  : "The folder is created on this list and project, then the selection moves into it."}
              </DialogDescription>
            </DialogHeader>
            <Input autoFocus value={name} onChange={(e) => setName(e.target.value)} maxLength={100} placeholder="Folder name" aria-label="Folder name" />
            <DialogFooter>
              <Button type="button" variant="ghost" onClick={() => setCreating(false)}>Cancel</Button>
              <Button type="submit" disabled={!name.trim() || move.isPending}>Create and move</Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </>
  )
}
