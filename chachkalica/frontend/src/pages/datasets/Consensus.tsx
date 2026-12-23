import { useState } from "react"
import { Link, useParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, Images, RotateCw, Upload } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { stamp } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton, useRunAction } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { type ConsensusCtx, explicitPreview, type Msg, showMessages } from "./dsxApi"
import { Banner, Note, SectionTitle } from "./ViewerBits"

const TOTALS: { key: keyof NonNullable<NonNullable<ConsensusCtx["report"]>["totals"]>; label: string; tone?: "warn" | "dim" }[] = [
  { key: "images", label: "images with labels" },
  { key: "contested", label: "contested", tone: "warn" },
  { key: "kept", label: "boxes kept" },
  { key: "dropped", label: "dropped · under half the votes", tone: "warn" },
  { key: "ties", label: "kept on a tie" },
  { key: "class_conflicts", label: "class disagreements", tone: "warn" },
  { key: "group_boxes", label: "group boxes replaced by the split" },
  { key: "tag_conflicts", label: "tag disagreements", tone: "warn" },
  { key: "unlabeled", label: "images nobody labeled", tone: "dim" },
]

/**
 * The last consensus run of one dataset: totals, agreement between every two
 * label sets, the worst images, and the promote into source labels/. The build
 * itself is the "Build consensus" action's native form; promote calls the
 * classic consensus_promote_view.
 *
 * Route: /datasets/consensus/:pk
 */
export function Consensus() {
  const { pk = "" } = useParams()
  const qc = useQueryClient()
  const key = ["dataset-consensus", pk]
  const q = useQuery({
    queryKey: key,
    queryFn: () => api.get<ConsensusCtx>(`/api/datasets/${pk}/consensus`),
    // A build is running: watch it land, like the classic page's 5 s refresh.
    refetchInterval: (query) => (query.state.data?.report?.status === "running" ? 5_000 : false),
  })
  const promote = useMutation({
    mutationFn: () => api.post<ConsensusCtx & { messages: Msg[] }>(`/api/datasets/${pk}/consensus/promote`, {}),
    onSuccess: (res) => {
      showMessages(res.messages)
      qc.setQueryData(key, res)
      qc.invalidateQueries({ queryKey: ["dataset-label-backups", pk] })
      qc.invalidateQueries({ queryKey: ["resource", "fleet.dataset"] })
    },
    onError: (e: Error) => toast.error(e.message),
  })
  const build = useRunAction("fleet.dataset", () => qc.invalidateQueries({ queryKey: key }))
  const [confirm, setConfirm] = useState(false)

  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const c = q.data
  const r = c.report
  const ds = c.dataset
  const done = r && r.status !== "running" && r.status !== "error"

  return (
    <>
      <PageHeader
        title={<>Consensus <span className="text-graphite-400">·</span> {ds.name}</>}
        crumbs={[{ label: "Datasets", to: "/datasets/fleet.dataset" }, { label: ds.name, to: `/datasets/fleet.dataset/${ds.pk}` }, { label: "Consensus" }]}
        meta={r && (
          <>
            <StatusBadge status={done ? "ok" : r.status} detail={done ? "built" : undefined} />
            {r.participants && <span>of <span className="text-graphite-200">{r.participants.join(", ")}</span></span>}
            {done && r.iou_threshold != null && <span>IoU ≥ <span className="num text-graphite-200">{r.iou_threshold}</span></span>}
            {done && r.generated_at && <span>built <span className="num">{stamp(r.generated_at)}</span></span>}
          </>
        )}
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={classicUrl(c.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button variant={done && c.label_files ? "outline" : "default"} size="sm" disabled={build.isPending || r?.status === "running"}
              onClick={() => build.mutate({ action: "build_consensus", ids: [ds.pk] })}>
              <RotateCw className="size-3.5" /> {r ? "Build again…" : "Build consensus…"}
            </Button>
            {done && c.label_files > 0 && (
              <Button size="sm" disabled={promote.isPending} onClick={() => setConfirm(true)}><Upload className="size-3.5" /> Promote to source labels</Button>
            )}
          </>
        }
      />

      {!r && <Note className="mt-0 text-[13.5px]">No consensus has been built for {ds.name} yet. Build one from its source labels and annotators.</Note>}
      {r?.status === "running" && <Banner>Building the consensus of {(r.participants ?? []).join(", ")}… this page updates itself.</Banner>}
      {r?.status === "error" && <Banner tone="err">The consensus run failed: {r.error}</Banner>}

      {done && (
        <>
          <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-3 xl:grid-cols-5">
            {TOTALS.map((t) => {
              const v = r.totals?.[t.key] ?? 0
              return (
                <div key={t.key} className="bg-graphite-900 px-4 py-3">
                  <div className={cn("num text-[20px] leading-none", t.tone === "warn" && v > 0 && "text-state-warn", t.tone === "dim" && "text-graphite-200")}>{v.toLocaleString()}</div>
                  <div className="label mt-1.5 text-[12px] text-muted-foreground">{t.label}</div>
                </div>
              )
            })}
          </div>

          <div className="mt-8 grid gap-10 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
            <section aria-label="Agreement between label sets">
              <SectionTitle>Agreement between label sets</SectionTitle>
              <Note className="mb-3 mt-0">
                Over the images both labeled: boxes they drew on the same object with the same class (agree), and boxes only
                one of them drew or labeled differently. F1 = 2·agree / all boxes drawn; under 0.8 is flagged.
              </Note>
              <div className="overflow-x-auto rounded-md border border-graphite-800">
                <table className="w-full min-w-[560px] border-collapse text-[13px]">
                  <thead className="bg-graphite-900">
                    <tr className="label text-left text-[12px] uppercase tracking-[0.04em] text-muted-foreground">
                      <th className="px-3 py-2 font-semibold">A</th>
                      <th className="px-3 py-2 font-semibold">B</th>
                      <th className="px-3 py-2 text-right font-semibold">Both labeled</th>
                      <th className="px-3 py-2 text-right font-semibold">Agree</th>
                      <th className="px-3 py-2 text-right font-semibold">Only A</th>
                      <th className="px-3 py-2 text-right font-semibold">Only B</th>
                      <th className="w-[22%] px-3 py-2 font-semibold">F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(r.pairs ?? []).map((p) => (
                      <tr key={`${p.a}|${p.b}`} className="border-t border-graphite-850">
                        <td className="px-3 py-2">{p.a}</td>
                        <td className="px-3 py-2">{p.b}</td>
                        <td className="num px-3 py-2 text-right">{p.both.toLocaleString()}</td>
                        <td className="num px-3 py-2 text-right">{p.agree.toLocaleString()}</td>
                        <td className="num px-3 py-2 text-right text-graphite-200">{p.a_only.toLocaleString()}</td>
                        <td className="num px-3 py-2 text-right text-graphite-200">{p.b_only.toLocaleString()}</td>
                        <td className="px-3 py-2">
                          {p.f1 == null ? <span className="text-muted-foreground">—</span> : (
                            <span className="flex items-center gap-2">
                              <span aria-hidden className="h-1.5 flex-1 rounded-full bg-graphite-800">
                                <span className={cn("block h-full rounded-full", p.f1 < 0.8 ? "bg-state-err" : "bg-state-ok")} style={{ width: `${Math.max(0, Math.min(1, p.f1)) * 100}%` }} />
                              </span>
                              <span className={cn("num w-12 text-right", p.f1 < 0.8 && "font-semibold text-state-err")}>{p.f1}</span>
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section aria-label="Promote">
              <SectionTitle>Promote</SectionTitle>
              {c.label_files > 0 ? (
                <>
                  <p className="text-[13.5px]">
                    <span className="num">{c.label_files.toLocaleString()}</span> label file{c.label_files === 1 ? "" : "s"} in{" "}
                    <span className="num text-graphite-200">target/{ds.name}/_consensus/</span>.
                  </p>
                  <div className="mt-3 flex flex-wrap gap-2">
                    <Button variant="outline" size="sm" asChild><Link to={explicitPreview(ds.pk, c.consensus_dir)}><Images className="size-3.5" /> Preview the consensus labels</Link></Button>
                    <Button size="sm" disabled={promote.isPending} onClick={() => setConfirm(true)}><Upload className="size-3.5" /> Promote to source labels</Button>
                  </div>
                  <Note>Moves them into {ds.name}'s source <span className="num">labels/</span>, overwriting labels of the same images. The labels it replaces are backed up first (see <Link to={`/datasets/label-backups/${ds.pk}`} className="underline underline-offset-4 hover:text-foreground">Label backups</Link>).</Note>
                </>
              ) : (
                <Note className="mt-0">The consensus folder holds no label files: already promoted, or nothing was labeled.</Note>
              )}
            </section>
          </div>

          <section aria-label="Contested images" className="mt-10">
            <SectionTitle sub={c.contested_total.toLocaleString()}>Contested images</SectionTitle>
            {c.contested.length ? (
              <>
                <Note className="mb-3 mt-0">
                  Worst agreement first{c.contested_total > c.contested.length && <>; the first <span className="num">{c.contested.length}</span> shown</>}.
                  Agreement = share of objects every voter drew with the same class. Each image opens in the label previewer on the consensus labels.
                </Note>
                <div className="overflow-x-auto rounded-md border border-graphite-800">
                  <table className="w-full min-w-[820px] border-collapse text-[13px]">
                    <thead className="bg-graphite-900">
                      <tr className="label text-left text-[12px] uppercase tracking-[0.04em] text-muted-foreground">
                        <th className="px-3 py-2 font-semibold">Image</th>
                        <th className="px-3 py-2 text-right font-semibold">Voters</th>
                        <th className="w-[18%] px-3 py-2 font-semibold">Agreement</th>
                        <th className="px-3 py-2 text-right font-semibold">Kept</th>
                        <th className="px-3 py-2 text-right font-semibold">Dropped</th>
                        <th className="px-3 py-2 text-right font-semibold">Ties</th>
                        <th className="px-3 py-2 text-right font-semibold">Class</th>
                        <th className="px-3 py-2 text-right font-semibold">Group</th>
                        <th className="px-3 py-2 text-right font-semibold">Tags</th>
                      </tr>
                    </thead>
                    <tbody>
                      {c.contested.map((row) => (
                        <tr key={row.image} className="border-t border-graphite-850 hover:bg-graphite-900">
                          <td className="px-3 py-1.5">
                            <Link to={explicitPreview(ds.pk, c.consensus_dir, row.index)} className="num break-all text-[12.5px] underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{row.image}</Link>
                          </td>
                          <td className="num px-3 py-1.5 text-right">{row.voters}</td>
                          <td className="px-3 py-1.5">
                            <span className="flex items-center gap-2">
                              <span aria-hidden className="h-1.5 flex-1 rounded-full bg-graphite-800">
                                <span className="block h-full rounded-full bg-state-warn" style={{ width: `${Math.max(0, Math.min(1, row.agreement)) * 100}%` }} />
                              </span>
                              <span className="num w-10 text-right">{row.agreement}</span>
                            </span>
                          </td>
                          {(["kept", "dropped", "ties", "class_conflicts", "group_boxes", "tag_conflicts"] as const).map((k) => (
                            <td key={k} className={cn("num px-3 py-1.5 text-right", !row[k] && "text-graphite-600")}>{row[k]}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : <Note className="mt-0">None: every labeled image agreed.</Note>}
          </section>
        </>
      )}

      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Promote the consensus to {ds.name}'s source labels?</DialogTitle>
            <DialogDescription>
              Moves {c.label_files.toLocaleString()} label file{c.label_files === 1 ? "" : "s"} into source <span className="num">labels/</span>,
              overwriting labels of the same images. The current labels are backed up first and can be restored from Label backups.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setConfirm(false)}>Cancel</Button>
            <Button onClick={() => { setConfirm(false); promote.mutate() }}>Promote</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
