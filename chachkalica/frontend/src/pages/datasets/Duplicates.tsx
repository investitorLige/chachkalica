import { useState } from "react"
import { Link, useNavigate, useParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, Images, Lock, LockOpen, RotateCw, Scissors } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { ago, stamp } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"

type Overlap = { name: string; pk: number; images: number; exact: number; near: number }
type DupContext = {
  dataset: {
    pk: number; name: string; status: string; status_display: string
    checked_at: string | null; error: string; keep: boolean; local: boolean
  }
  image_count: number | null
  intra_extra: number
  overlaps: Overlap[]
  kept_overlaps: { name: string; images: number }[]
  classic: string
}
type DupAction = "recheck" | "prune_shared" | "keep" | "unkeep"

/**
 * What the automatic duplicate check found for one dataset, and how to fix it.
 * Opened from the Duplicates badge on the Datasets list. The one-click fixes
 * (re-check, prune shared, keep as is) run here; the image-by-image review and
 * resolve viewers are their own console pages and come back here.
 */
export function Duplicates() {
  const { pk = "" } = useParams()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const key = ["dataset-duplicates", pk]
  const q = useQuery({
    queryKey: key,
    queryFn: () => api.get<DupContext>(`/api/datasets/${pk}/duplicates`),
    // A check is running: watch it land.
    refetchInterval: (query) => (query.state.data?.dataset.status === "reviewing" ? 5_000 : false),
  })
  const run = useMutation({
    mutationFn: (action: DupAction) =>
      api.post<DupContext & { messages: { level: string; text: string }[] }>(`/api/datasets/${pk}/duplicates`, { action }),
    onSuccess: (res) => {
      for (const m of res.messages ?? []) {
        if (m.level === "error") toast.error(m.text)
        else if (m.level === "warning") toast.warning(m.text)
        else toast.success(m.text)
      }
      qc.setQueryData(key, res)
      qc.invalidateQueries({ queryKey: ["resource", "fleet.dataset"] })
    },
    onError: (e: Error) => toast.error(e.message),
  })
  const [confirmPrune, setConfirmPrune] = useState(false)

  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const d = q.data
  const ds = d.dataset
  const classic = classicUrl(d.classic)

  // The review/resolve viewers are console pages; they come back here (origin).
  function openViewer(action: "check_duplicate_images" | "check_overlapping_images", ids: number[]) {
    navigate(action === "check_duplicate_images"
      ? `/datasets/duplicates-review?ids=${ids.join(",")}&origin=${ds.pk}`
      : `/datasets/overlaps?ids=${ids.join(",")}&origin=${ds.pk}`)
  }

  const reviewing = ds.status === "reviewing"
  const sharedTotal = d.overlaps.reduce((s, o) => s + o.images, 0)
  const maxShared = Math.max(1, ...d.overlaps.map((o) => o.images))

  return (
    <>
      <PageHeader
        title={<>Duplicates <span className="text-graphite-400">·</span> {ds.name}</>}
        crumbs={[{ label: "Datasets", to: "/datasets/fleet.dataset" }, { label: ds.name, to: `/datasets/fleet.dataset/${ds.pk}` }, { label: "Duplicates" }]}
        meta={
          <>
            <StatusBadge status={ds.status} detail={ds.status_display} />
            {ds.checked_at && <span title={stamp(ds.checked_at)}>checked {ago(ds.checked_at)}</span>}
            {d.image_count != null && <span><span className="num text-graphite-200">{d.image_count.toLocaleString()}</span> images</span>}
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild>
              <a href={classic}>Classic view <ArrowUpRight className="size-3.5" /></a>
            </Button>
            <Button variant="outline" size="sm" asChild>
              <Link to={`/datasets/labels/${ds.pk}`}><Images className="size-3.5" /> Preview labels</Link>
            </Button>
            <Button size="sm" disabled={run.isPending || reviewing || !ds.local} onClick={() => run.mutate("recheck")}>
              <RotateCw className={cn("size-3.5", (reviewing || (run.isPending && run.variables === "recheck")) && "animate-spin")} />
              {reviewing ? "Checking…" : "Re-check now"}
            </Button>
          </>
        }
      />

      {(reviewing || ds.error || !ds.local) && (
        <div className={cn("mb-5 rounded-md border bg-graphite-900 px-4 py-3 text-[13px]", ds.error ? "border-state-err/40" : "border-graphite-800")}>
          {reviewing && <p className="text-graphite-200">A check is queued or running. The numbers below are from the previous one and update when it finishes.</p>}
          {!ds.local && <p className="text-graphite-200">Only local-storage datasets can be checked for duplicates.</p>}
          {ds.error && <p className="whitespace-pre-wrap text-state-err">{ds.error}</p>}
        </div>
      )}

      <div className="grid gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-3">
        <Tile value={d.intra_extra} label="repeated inside" tone={d.intra_extra ? "warn" : "ok"} />
        <Tile value={sharedTotal} label={`shared with ${d.overlaps.length} other dataset${d.overlaps.length === 1 ? "" : "s"}`} tone={sharedTotal ? "warn" : "ok"} />
        <Tile value={ds.keep ? "Kept as is" : "Prunable"} label={ds.keep ? "never pruned" : "duplicates can be pruned"} tone={ds.keep ? "keep" : "dim"} />
      </div>

      <div className="mt-8 grid gap-10 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]">
        <Section title="Repeated inside" sub={ds.name}>
          {d.intra_extra > 0 ? (
            <>
              <p className="text-[13.5px]">
                <span className="num text-[15px] font-medium text-state-warn">{d.intra_extra.toLocaleString()}</span>{" "}
                extra cop{d.intra_extra === 1 ? "y" : "ies"} of images already in the dataset.
              </p>
              <Button size="sm" className="mt-3 w-fit" disabled={!ds.local} onClick={() => openViewer("check_duplicate_images", [ds.pk])}>
                Review &amp; prune duplicates… <ArrowUpRight className="size-3.5" />
              </Button>
              <Note>Lists every duplicate group. Pruning keeps the first image of each group and backs up the rest before deleting.</Note>
            </>
          ) : (
            <Note>No image appears twice inside this dataset.</Note>
          )}
        </Section>

        <Section title="Shared with other datasets" sub={d.overlaps.length ? `${d.overlaps.length}` : undefined}>
          {d.overlaps.length > 0 ? (
            <>
              <div className="overflow-x-auto rounded-md border border-graphite-800">
                <table className="w-full min-w-[520px] border-collapse text-[13px]">
                  <thead className="bg-graphite-900">
                    <tr className="text-left text-[11.5px] text-muted-foreground">
                      <th className="px-3 py-2 font-medium">Dataset</th>
                      <th className="w-[40%] px-3 py-2 font-medium">Images of {ds.name} also there</th>
                      <th className="px-3 py-2 text-right font-medium">Exact / near</th>
                      <th className="px-3 py-2" />
                    </tr>
                  </thead>
                  <tbody>
                    {d.overlaps.map((o) => (
                      <tr key={o.name} className="border-t border-graphite-850">
                        <td className="px-3 py-2">
                          <Link to={`/datasets/duplicates/${o.pk}`} className="underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{o.name}</Link>
                        </td>
                        <td className="px-3 py-2">
                          <span className="flex items-center gap-2">
                            <span aria-hidden className="h-1.5 flex-1 rounded-full bg-graphite-800">
                              <span className="block h-full rounded-full bg-state-warn" style={{ width: `${(o.images / maxShared) * 100}%` }} />
                            </span>
                            <span className="num w-14 text-right">{o.images.toLocaleString()}</span>
                          </span>
                        </td>
                        <td className="num whitespace-nowrap px-3 py-2 text-right text-graphite-200">{o.exact.toLocaleString()} / {o.near.toLocaleString()}</td>
                        <td className="px-3 py-2 text-right">
                          <Button variant="outline" size="sm" className="h-7" disabled={!ds.local} onClick={() => openViewer("check_overlapping_images", [ds.pk, o.pk])}>
                            Resolve… <ArrowUpRight className="size-3.5" />
                          </Button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {d.overlaps.length > 1 && (
                  <Button size="sm" disabled={!ds.local} onClick={() => openViewer("check_overlapping_images", [ds.pk, ...d.overlaps.map((o) => o.pk)])}>
                    Resolve against all {d.overlaps.length} at once… <ArrowUpRight className="size-3.5" />
                  </Button>
                )}
                {!ds.keep && (
                  <Button variant="outline" size="sm" className="border-state-err/50 text-state-err hover:text-state-err" disabled={run.isPending || !ds.local} onClick={() => setConfirmPrune(true)}>
                    <Scissors className="size-3.5" /> Prune everything shared from {ds.name}
                  </Button>
                )}
              </div>
              <Note>
                Resolving shows one card per picture with every copy of it. Pick which copy survives and the rest are
                backed up and deleted; both sides are re-checked when the prune finishes.
              </Note>
            </>
          ) : (
            <Note>No image of this dataset was found in any other dataset{d.kept_overlaps.length ? " that isn't kept as is" : ""}.</Note>
          )}
          {d.kept_overlaps.length > 0 && (
            <Note>
              Also in datasets kept as is (not counted, never pruned against):{" "}
              {d.kept_overlaps.map((k, i) => (
                <span key={k.name}>{i > 0 && ", "}<span className="text-graphite-200">{k.name}</span> (<span className="num">{k.images}</span>)</span>
              ))}.
            </Note>
          )}
        </Section>
      </div>

      <section aria-label="Keep as is" className="mt-10 flex flex-wrap items-center gap-4 rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3">
        <div className="min-w-0 flex-1 text-[13px]">
          <p className="label text-[13px] font-bold uppercase tracking-[0.05em]">Keep as is</p>
          <p className="mt-1 text-muted-foreground">
            {ds.keep
              ? `${ds.name} is kept as is: its duplicates are still reported, but nothing is ever pruned from it. A resolve that picks one of its copies for deletion skips that copy.`
              : "Leave the dataset exactly as it is. Duplicates stay reported, but it shows as “kept as is” instead of “has duplicates” and no prune deletes anything from it."}
          </p>
        </div>
        <Button variant="outline" size="sm" disabled={run.isPending} onClick={() => run.mutate(ds.keep ? "unkeep" : "keep")}>
          {ds.keep ? <><LockOpen className="size-3.5" /> Stop keeping as is</> : <><Lock className="size-3.5" /> Keep as is</>}
        </Button>
      </section>

      <Dialog open={confirmPrune} onOpenChange={setConfirmPrune}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Prune everything shared from {ds.name}?</DialogTitle>
            <DialogDescription>
              Deletes this dataset's copy of every picture found in any other dataset ({sharedTotal.toLocaleString()} at the last check)
              and keeps the other copies. Deleted files are backed up first. It re-hashes everything when it runs, so it acts on what is on disk then.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirmPrune(false)}>Cancel</Button>
            <Button
              className="bg-state-err text-white hover:bg-state-err/90"
              onClick={() => { setConfirmPrune(false); run.mutate("prune_shared") }}
            >
              Prune shared images
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}

function Tile({ value, label, tone }: { value: number | string; label: string; tone: "ok" | "warn" | "keep" | "dim" }) {
  return (
    <div className="bg-graphite-900 px-4 py-3.5">
      <div className={cn("num text-[24px] font-medium leading-none",
        tone === "warn" && "text-state-warn", tone === "ok" && "text-state-ok", tone === "dim" && "text-graphite-200")}>
        {typeof value === "number" ? value.toLocaleString() : value}
      </div>
      <div className="label mt-1.5 text-[12px] text-muted-foreground">{label}</div>
    </div>
  )
}

function Section({ title, sub, children }: { title: string; sub?: string; children: React.ReactNode }) {
  return (
    <section aria-label={title} className="flex flex-col">
      <h2 className="label mb-3 text-[14px] font-bold uppercase tracking-[0.05em]">
        {title}{sub && <span className="ml-2 text-[12px] font-normal normal-case tracking-normal text-muted-foreground">{sub}</span>}
      </h2>
      {children}
    </section>
  )
}

const Note = ({ children }: { children: React.ReactNode }) => (
  <p className="mt-2 text-[12.5px] text-muted-foreground">{children}</p>
)
