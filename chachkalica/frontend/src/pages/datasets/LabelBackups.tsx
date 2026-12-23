import { useState } from "react"
import { Link, useParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, Check, Copy, Images, RotateCcw } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { ago, stamp } from "@/lib/format"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { type BackupsCtx, explicitPreview, type LabelBackup, type Msg, showMessages } from "./dsxApi"
import { Note } from "./ViewerBits"

/**
 * Every snapshot of a dataset's source labels that a promote or restore
 * replaced. Each can be previewed, used as an explicit-path label source, or
 * restored (which backs up the current labels first). Restore calls the
 * classic label_backups_view.
 *
 * Route: /datasets/label-backups/:pk
 */
export function LabelBackups() {
  const { pk = "" } = useParams()
  const qc = useQueryClient()
  const key = ["dataset-label-backups", pk]
  const q = useQuery({ queryKey: key, queryFn: () => api.get<BackupsCtx>(`/api/datasets/${pk}/label-backups`) })
  const restore = useMutation({
    mutationFn: (backup: string) => api.post<BackupsCtx & { messages: Msg[] }>(`/api/datasets/${pk}/label-backups`, { backup }),
    onSuccess: (res) => {
      showMessages(res.messages)
      qc.setQueryData(key, res)
      qc.invalidateQueries({ queryKey: ["resource", "fleet.dataset"] })
    },
    onError: (e: Error) => toast.error(e.message),
  })
  const [confirm, setConfirm] = useState<LabelBackup | null>(null)
  const [copied, setCopied] = useState("")

  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const { dataset: ds, backups } = q.data
  const copy = (path: string) => {
    navigator.clipboard?.writeText(path).then(() => { setCopied(path); setTimeout(() => setCopied(""), 1500) }, () => toast.error("Couldn't copy."))
  }

  return (
    <>
      <PageHeader
        title={<>Label backups <span className="text-graphite-400">·</span> {ds.name}</>}
        crumbs={[{ label: "Datasets", to: "/datasets/fleet.dataset" }, { label: ds.name, to: `/datasets/fleet.dataset/${ds.pk}` }, { label: "Label backups" }]}
        meta={<span><span className="num text-graphite-200">{backups.length}</span> backup{backups.length === 1 ? "" : "s"}</span>}
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={classicUrl(q.data.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button variant="outline" size="sm" asChild><Link to={`/datasets/labels/${ds.pk}`}><Images className="size-3.5" /> Current labels</Link></Button>
          </>
        }
      />
      <Note className="mb-5 mt-0 text-[13px]">
        Every promote into {ds.name}'s source <span className="num">labels/</span> first copies the labels it is about to replace
        here. A backup can be previewed, trained or evaluated on through the <em>explicit path</em> label source (use the path
        shown), or restored as the source labels. Restoring backs up the current labels first, so it can be undone from this page too.
      </Note>

      {backups.length ? (
        <div className="overflow-x-auto rounded-md border border-graphite-800">
          <table className="w-full min-w-[820px] border-collapse text-[13px]">
            <thead className="bg-graphite-900">
              <tr className="label text-left text-[12px] uppercase tracking-[0.04em] text-muted-foreground">
                <th className="px-3 py-2 font-semibold">Taken</th>
                <th className="px-3 py-2 font-semibold">Why</th>
                <th className="px-3 py-2 text-right font-semibold">Label files</th>
                <th className="px-3 py-2 font-semibold">Tag answers</th>
                <th className="px-3 py-2 font-semibold">Path</th>
                <th className="px-3 py-2" />
              </tr>
            </thead>
            <tbody>
              {backups.map((b) => (
                <tr key={b.id} className="border-t border-graphite-850 align-top hover:bg-graphite-900">
                  <td className="whitespace-nowrap px-3 py-2">
                    <span className="num">{stamp(b.created)}</span>
                    <span className="block text-[12px] text-muted-foreground">{ago(b.created)}</span>
                  </td>
                  <td className="px-3 py-2 text-graphite-200">{b.reason}</td>
                  <td className="num px-3 py-2 text-right">{b.label_files.toLocaleString()}</td>
                  <td className="px-3 py-2">{b.has_tags ? "yes" : <span className="text-muted-foreground">—</span>}</td>
                  <td className="px-3 py-2">
                    <button type="button" onClick={() => copy(b.path)} title="Copy the path"
                      className="num group flex items-start gap-1.5 break-all text-left text-[12px] text-graphite-200 hover:text-foreground">
                      {b.path}
                      {copied === b.path ? <Check className="mt-0.5 size-3.5 shrink-0 text-state-ok" /> : <Copy className="mt-0.5 size-3.5 shrink-0 opacity-50 group-hover:opacity-100" />}
                    </button>
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex justify-end gap-2">
                      <Button variant="outline" size="sm" className="h-7" asChild><Link to={explicitPreview(ds.pk, b.path)}><Images className="size-3.5" /> Preview</Link></Button>
                      <Button variant="outline" size="sm" className="h-7" disabled={restore.isPending} onClick={() => setConfirm(b)}>
                        <RotateCcw className="size-3.5" /> Restore as source labels
                      </Button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="rounded-md border border-dashed border-graphite-700 px-4 py-6 text-[13px] text-muted-foreground">
          No backups yet. One is taken the next time labels are promoted into this dataset.
        </p>
      )}

      <Dialog open={!!confirm} onOpenChange={(o) => !o && setConfirm(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Restore {ds.name}'s source labels from this backup?</DialogTitle>
            <DialogDescription>
              Replaces the source labels with backup <span className="num break-all">{confirm?.id}</span> ({confirm?.label_files.toLocaleString()} label files).
              The current labels are backed up first, so this can be undone here.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirm(null)}>Cancel</Button>
            <Button onClick={() => { if (confirm) restore.mutate(confirm.id); setConfirm(null) }}>Restore</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
