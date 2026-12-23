import { useMemo, useState } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { Merge as MergeIcon } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Input } from "@/components/ui/input"
import { type Msg, parseIds, plural, showMessages, type ViewerDataset } from "./dsxApi"
import { Banner, Note, SectionTitle } from "./ViewerBits"

type MergeDataset = ViewerDataset & { labeled: boolean; images: number | null }
type MergeClass = { name: string; datasets: string[]; common: boolean }
type MergeCtx = {
  datasets: MergeDataset[]
  classes: MergeClass[]
  tools: string[]
  cloud: string[]
  problem: string | null
}

const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/

/**
 * Merge the selected datasets into a new one, picking which classes to keep.
 * A class only some datasets have is kept for those; the rest contribute
 * images with none of its boxes. The merge itself is the classic
 * merge_selected action, queued on the worker.
 *
 * Route: /datasets/merge?ids=1,2,…
 */
export function Merge() {
  const [params] = useSearchParams()
  const ids = parseIds(params.get("ids"))
  const navigate = useNavigate()
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ["dataset-merge", ids.join(",")],
    queryFn: () => api.get<MergeCtx>(`/api/datasets/merge?ids=${ids.join(",")}`),
  })
  // null until the user touches a box: the ticks follow "in every dataset".
  const [picked, setPicked] = useState<Set<string> | null>(null)
  const [name, setName] = useState("")
  const run = useMutation({
    mutationFn: () => api.post<{ ok: boolean; messages: Msg[] }>("/api/datasets/merge", { ids, new_name: name.trim(), classes: [...selected] }),
    onSuccess: (res) => {
      showMessages(res.messages)
      if (res.ok) {
        qc.invalidateQueries({ queryKey: ["resource", "fleet.dataset"] })
        navigate("/datasets/fleet.dataset")
      }
    },
    onError: (e: Error) => toast.error(e.message),
  })

  const c = q.data
  const common = useMemo(() => new Set((c?.classes ?? []).filter((k) => k.common).map((k) => k.name)), [c])
  const selected = picked ?? common

  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!c) return <TableSkeleton />

  const total = c.datasets.length
  const labeled = c.datasets.filter((d) => d.labeled)
  const images = c.datasets.reduce((n, d) => n + (d.images ?? 0), 0)
  const partial = c.classes.filter((k) => selected.has(k.name) && !k.common)
  const blocked = c.cloud.length > 0 || !!c.problem || c.tools.length === 0
  const nameOk = NAME_RE.test(name.trim())

  const toggle = (n: string, on: boolean) => {
    const next = new Set(selected)
    on ? next.add(n) : next.delete(n)
    setPicked(next)
  }

  return (
    <>
      <PageHeader
        title={<>Merge <span className="num">{total}</span> datasets</>}
        crumbs={[{ label: "Datasets", to: "/datasets/fleet.dataset" }, { label: "Merge" }]}
        meta={
          <>
            <span><span className="num text-graphite-200">{images.toLocaleString()}</span> images</span>
            <span><span className="num text-graphite-200">{labeled.length}</span> of {total} labeled</span>
            {c.tools.length > 0 && <span>tools <span className="text-graphite-200">{c.tools.join(", ")}</span></span>}
          </>
        }
      />

      {c.cloud.length > 0 && <Banner tone="err">Merge supports local-storage datasets only. These are cloud: {c.cloud.join(", ")}.</Banner>}
      {c.problem && <Banner tone="err">Cannot merge: {c.problem}</Banner>}
      {!c.problem && !c.cloud.length && c.tools.length === 0 && (
        <Banner tone="err">These datasets share no labeling tool (the <span className="num"># tools:</span> line of classes.txt), so their labels can't be combined.</Banner>
      )}

      <div className="grid grid-cols-1 gap-10 xl:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <section aria-label="Classes">
          <SectionTitle sub={<><span className="num">{selected.size}</span> of {c.classes.length} kept</>}>Classes</SectionTitle>
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <Button variant="outline" size="sm" className="h-7" onClick={() => setPicked(new Set(common))}>In every dataset</Button>
            <Button variant="outline" size="sm" className="h-7" onClick={() => setPicked(new Set(c.classes.map((k) => k.name)))}>All</Button>
            <Button variant="ghost" size="sm" className="h-7" onClick={() => setPicked(new Set())}>None</Button>
          </div>
          {c.classes.length ? (
            <div className="overflow-x-auto rounded-md border border-graphite-800">
              <table className="w-full min-w-[520px] border-collapse text-[13px]">
                <thead className="bg-graphite-900">
                  <tr className="label text-left text-[12px] uppercase tracking-[0.04em] text-muted-foreground">
                    <th className="w-10 px-3 py-2"><span className="sr-only">Keep</span></th>
                    <th className="px-3 py-2 font-semibold">Class</th>
                    <th className="w-[26%] px-3 py-2 font-semibold">In datasets</th>
                    <th className="px-3 py-2 font-semibold">Where</th>
                  </tr>
                </thead>
                <tbody>
                  {c.classes.map((k) => {
                    const on = selected.has(k.name)
                    const n = k.datasets.length
                    const missing = c.datasets.map((d) => d.name).filter((d) => !k.datasets.includes(d))
                    const id = `merge-class-${k.name}`
                    return (
                      <tr key={k.name} className={cn("border-t border-graphite-850 hover:bg-graphite-900", !on && "text-muted-foreground")}>
                        <td className="px-3 py-1.5">
                          <Checkbox id={id} checked={on} onCheckedChange={(v) => toggle(k.name, !!v)} aria-label={`Keep ${k.name}`} />
                        </td>
                        <td className="px-3 py-1.5">
                          <label htmlFor={id} className={cn("cursor-pointer", on && "font-semibold text-foreground")}>{k.name}</label>
                        </td>
                        <td className="px-3 py-1.5">
                          <span className="flex items-center gap-2">
                            <span aria-hidden className="h-1.5 flex-1 rounded-full bg-graphite-800">
                              <span className={cn("block h-full rounded-full", k.common ? "bg-state-ok" : on ? "bg-state-warn" : "bg-graphite-600")}
                                style={{ width: `${(n / total) * 100}%` }} />
                            </span>
                            <span className="num w-10 text-right">{n}/{total}</span>
                          </span>
                        </td>
                        <td className="px-3 py-1.5 text-[12px] text-muted-foreground">
                          {k.common ? "every dataset" : n <= missing.length ? <>only {k.datasets.join(", ")}</> : <>not in {missing.join(", ")}</>}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          ) : <Note className="mt-0">No classes found.</Note>}
          {partial.length > 0 && (
            <Note className="text-state-warn">
              {partial.length} kept {plural(partial.length, "class is", "classes are")} missing from some datasets. Images from those datasets
              keep their other boxes but have none of {partial.map((k) => k.name).join(", ")}. A model trained on them reads that as
              "not there", so only keep a class like this if those images really don't contain it.
            </Note>
          )}
        </section>

        <div className="flex flex-col gap-10">
          <section aria-label="Sources">
            <SectionTitle sub={total}>Sources</SectionTitle>
            <ul className="divide-y divide-graphite-850 overflow-hidden rounded-md border border-graphite-800">
              {c.datasets.map((d) => {
                const kept = c.classes.filter((k) => selected.has(k.name) && k.datasets.includes(d.name)).length
                return (
                  <li key={d.pk} className="flex items-baseline gap-3 px-3 py-2 text-[13px]">
                    <span className="min-w-0 flex-1 break-all">{d.name}</span>
                    <span className="num shrink-0 text-muted-foreground">{d.images == null ? "—" : d.images.toLocaleString()} img</span>
                    <span className={cn("shrink-0 text-[12px]", d.labeled ? (kept ? "text-graphite-200" : "text-state-warn") : "text-muted-foreground")}>
                      {d.labeled ? (kept ? <><span className="num">{kept}</span> {plural(kept, "class", "classes")} kept</> : "no kept class") : "images only"}
                    </span>
                  </li>
                )
              })}
            </ul>
            <Note>Labeled sources carry their boxes over, renumbered into the merged class order. Each image is renamed
              <span className="num"> &lt;dataset&gt;__&lt;image&gt;</span> and remembers where it came from.</Note>
          </section>

          <section aria-label="New dataset">
            <SectionTitle>New dataset</SectionTitle>
            <form className="flex flex-col gap-3" onSubmit={(e) => { e.preventDefault(); if (nameOk && selected.size && !blocked) run.mutate() }}>
              <label htmlFor="merge-name" className="text-[13px] font-medium">Name</label>
              <Input id="merge-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="merged_dataset"
                autoComplete="off" spellCheck={false} className="num" aria-invalid={!!name && !nameOk} />
              {!!name && !nameOk && <p className="text-[12px] text-state-err">Letters, digits, '.', '_' and '-' only, no spaces.</p>}
              <div className="flex items-center gap-3">
                <Button type="submit" disabled={blocked || !nameOk || !selected.size || run.isPending}>
                  <MergeIcon className="size-3.5" /> {run.isPending ? "Queuing…" : `Merge ${total} datasets`}
                </Button>
                <span className="text-[12.5px] text-muted-foreground">
                  {selected.size ? <><span className="num">{selected.size}</span> {plural(selected.size, "class", "classes")} kept, <span className="num">{c.classes.length - selected.size}</span> dropped</> : "Pick at least one class"}
                </span>
              </div>
              <Note className="mt-0">Runs on the worker; the dataset appears in the list when it's done. The sources aren't changed.</Note>
            </form>
          </section>
        </div>
      </div>
    </>
  )
}
