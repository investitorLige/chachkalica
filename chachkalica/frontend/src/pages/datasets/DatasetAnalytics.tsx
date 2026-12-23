import { useState } from "react"
import { Link, useSearchParams } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { Images } from "lucide-react"
import { api, csrf } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { seq } from "@/components/visual/scales"
import type { Analytics, AnalyticsReport } from "./dsApi"

/**
 * "Analyze selected datasets", drawn natively: headline counts, the class
 * balance as bars (labels and images side by side), object sizes, image
 * dimensions and the data-quality checks with their one-click repairs.
 */
export function DatasetAnalytics() {
  const [params] = useSearchParams()
  const ids = params.get("ids") ?? ""
  const q = useQuery({
    queryKey: ["dataset-analytics", ids],
    queryFn: () => api.get<Analytics>(`/api/datasets/analytics?ids=${encodeURIComponent(ids)}`),
    enabled: !!ids,
    staleTime: 60_000,
  })
  if (!ids) return <ErrorPanel message="Pick datasets on the Datasets list and run “Analyze selected datasets”." />
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const { reports, skipped, errors } = q.data
  const single = reports.length === 1 ? reports[0] : null
  return (
    <>
      <PageHeader
        title={single ? <>Analytics <span className="text-graphite-400">·</span> {single.dataset.name}</> : "Dataset analytics"}
        crumbs={[{ label: "Datasets", to: "/datasets" }, ...(single ? [{ label: single.dataset.name, to: `/datasets/fleet.dataset/${single.dataset.pk}` }] : []), { label: "Analytics" }]}
        meta={!single && <span><span className="num text-graphite-200">{reports.length}</span> datasets, source labels</span>}
        actions={single && <Button size="sm" asChild><Link to={`/datasets/labels/${single.dataset.pk}`}><Images className="size-3.5" /> Preview labels</Link></Button>}
      />
      {(skipped.length > 0 || errors.length > 0) && (
        <div className="mb-4 flex flex-col gap-1 rounded-md border border-state-warn/40 bg-graphite-900 px-4 py-3 text-[13px]">
          {skipped.length > 0 && <p className="text-state-warn">Skipped, no source <span className="num">labels/</span> folder: {skipped.join(", ")}</p>}
          {errors.map((e) => <p key={e} className="text-state-err">{e}</p>)}
        </div>
      )}
      {reports.length > 1 && (
        <nav aria-label="Datasets" className="mb-4 flex flex-wrap gap-1 text-[12.5px]">
          {reports.map((r) => (
            <a key={r.dataset.pk} href={`#ds-${r.dataset.pk}`} className="rounded-[3px] bg-graphite-900 px-2.5 py-1 text-graphite-200 hover:bg-graphite-850">
              {r.dataset.name}
              {r.quality.issue_total > 0 && <span className="num ml-1.5 text-state-warn">{r.quality.issue_total}</span>}
            </a>
          ))}
        </nav>
      )}
      <div className="flex flex-col gap-10">
        {reports.map((r) => <Report key={r.dataset.pk} r={r} fixUrl={q.data.fix_url} showName={!single} />)}
      </div>
    </>
  )
}

function Report({ r, fixUrl, showName }: { r: AnalyticsReport; fixUrl: string; showName: boolean }) {
  const s = r.summary
  const tiles: { v: string; l: string; info: string; tone?: "warn" | "dim" }[] = [
    { v: s.image_count.toLocaleString(), l: "images", info: "Every image file in the dataset, labelled or not." },
    { v: `${s.labeled_pct}%`, l: `labelled · ${s.labeled_images.toLocaleString()}`, info: "Images with at least one valid annotation." },
    { v: s.total_regions.toLocaleString(), l: "objects", info: "Annotation regions (boxes and polygons) across every labelled image." },
    { v: String(s.class_count), l: "classes", info: "Classes declared in classes.txt." },
    { v: String(s.avg_regions_per_labeled_image), l: "per labelled image", info: "Objects ÷ labelled images. Empty images are left out." },
    { v: String(s.median_regions_per_labeled_image), l: "median per image", info: "The middle objects-per-image value, less pulled by a few crowded frames." },
    { v: String(s.max_regions_per_image), l: "most on one image", info: "The highest object count on a single image." },
    { v: s.crowded_images.toLocaleString(), l: `crowded · ≥${s.crowded_min}`, info: `Images with ${s.crowded_min} or more objects: dense, busy scenes.` },
    { v: s.empty_images.toLocaleString(), l: "empty / background", info: "No label file, or an empty one. An empty .txt is YOLO's way of marking a background image, usually on purpose.", tone: "dim" },
    { v: `${s.bbox_regions.toLocaleString()} / ${s.polygon_regions.toLocaleString()}`, l: "boxes / polygons", info: "Regions split by shape." },
  ]
  return (
    <section id={`ds-${r.dataset.pk}`} aria-label={r.dataset.name} className="scroll-mt-32">
      {showName && (
        <header className="mb-3 flex items-baseline gap-3 border-b border-graphite-800 pb-2">
          <h2 className="label text-[20px] font-bold">{r.dataset.name}</h2>
          <Link to={`/datasets/labels/${r.dataset.pk}`} className="text-[12.5px] text-graphite-400 underline-offset-4 hover:text-foreground hover:underline">Preview labels</Link>
        </header>
      )}
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-5">
        {tiles.map((t) => (
          <Tooltip key={t.l}>
            <TooltipTrigger asChild>
              <div tabIndex={0} className="cursor-help bg-graphite-900 px-3.5 py-3 outline-none focus-visible:bg-graphite-850 hover:bg-graphite-850">
                <div className={cn("num text-[22px] font-medium leading-none", t.tone === "dim" ? "text-graphite-200" : "text-foreground")}>{t.v}</div>
                <div className="label mt-1.5 text-[12px] text-muted-foreground">{t.l}</div>
              </div>
            </TooltipTrigger>
            <TooltipContent className="max-w-64">{t.info}</TooltipContent>
          </Tooltip>
        ))}
      </div>

      {s.total_regions > 0 ? (
        <div className="mt-6 grid gap-8 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
          <ClassBalance r={r} />
          <div className="flex flex-col gap-8">
            <Quality r={r} fixUrl={fixUrl} />
            <Sizes r={r} />
            <Dimensions r={r} />
          </div>
        </div>
      ) : (
        <div className="mt-6 grid gap-8 xl:grid-cols-2">
          <p className="text-[13px] text-muted-foreground">No objects in this dataset's <span className="num">labels/</span> folder.</p>
          <Dimensions r={r} />
        </div>
      )}
    </section>
  )
}

const H2 = ({ children, sub }: { children: React.ReactNode; sub?: React.ReactNode }) => (
  <h3 className="label mb-3 text-[14px] font-bold uppercase tracking-[0.05em]">
    {children}{sub && <span className="ml-2 text-[12px] font-normal normal-case tracking-normal text-muted-foreground">{sub}</span>}
  </h3>
)

/** Labels and images per class, two aligned bars per row, most-labelled first. */
function ClassBalance({ r }: { r: AnalyticsReport }) {
  const maxR = Math.max(1, ...r.rows.map((x) => x.region_count))
  const maxI = Math.max(1, ...r.rows.map((x) => x.image_count))
  const maxSize = Math.max(0.01, ...r.rows.map((x) => x.avg_size_pct))
  return (
    <section aria-label="Class balance">
      <H2 sub="objects, and images that contain the class">Class balance</H2>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[560px] border-collapse text-[12.5px]">
          <thead>
            <tr className="text-left text-[11.5px] text-muted-foreground">
              <th className="py-1.5 pr-3 font-medium">Class</th>
              <th className="w-[34%] py-1.5 pr-3 font-medium">Objects</th>
              <th className="w-[28%] py-1.5 pr-3 font-medium">Images</th>
              <th className="py-1.5 text-right font-medium" title="Mean box area as a share of the image">Avg size</th>
            </tr>
          </thead>
          <tbody>
            {r.rows.map((row) => (
              <tr key={row.name} className={cn("border-t border-graphite-800", !row.region_count && "text-muted-foreground")}>
                <td className="py-1.5 pr-3">
                  <span className="flex items-center gap-2"><span className="size-2.5 shrink-0 rounded-[2px]" style={{ background: row.color }} />{row.name}</span>
                </td>
                <td className="py-1.5 pr-3"><Bar v={row.region_count} max={maxR} pct={row.region_pct} color={row.color} /></td>
                <td className="py-1.5 pr-3"><Bar v={row.image_count} max={maxI} pct={row.image_pct} color={row.color} faint /></td>
                <td className="py-1.5 text-right">
                  <span className="inline-flex items-center gap-2">
                    <span className="h-1.5 w-12 overflow-hidden rounded-full bg-graphite-850"><span className="block h-full bg-graphite-400" style={{ width: `${(row.avg_size_pct / maxSize) * 100}%` }} /></span>
                    <span className="num w-12 text-graphite-200">{row.avg_size_pct}%</span>
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {r.summary.unused_classes.length > 0 && (
        <p className="mt-2 text-[12px] text-state-warn">Declared but never annotated: {r.summary.unused_classes.join(", ")}.</p>
      )}
    </section>
  )
}

function Bar({ v, max, pct, color, faint }: { v: number; max: number; pct: number; color: string; faint?: boolean }) {
  return (
    <span className="flex items-center gap-2">
      <span className="h-3 flex-1 overflow-hidden rounded-[2px] bg-graphite-850">
        <span className="block h-full rounded-[2px]" style={{ width: `${(v / max) * 100}%`, minWidth: v ? 2 : 0, background: color, opacity: faint ? 0.55 : 0.9 }} />
      </span>
      <span className="num w-[86px] shrink-0 text-right"><span className="text-graphite-50">{v.toLocaleString()}</span> <span className="text-muted-foreground">{pct}%</span></span>
    </span>
  )
}

function Sizes({ r }: { r: AnalyticsReport }) {
  // Small → large as one ramp of the vest colour: an ordered scale, not three categories.
  const ramp = [0.25, 0.6, 1]
  return (
    <section aria-label="Object sizes">
      <H2 sub="box area relative to the image">Object sizes</H2>
      <div className="flex h-6 overflow-hidden rounded-[3px] bg-graphite-850">
        {r.size_dist.map((d, i) => d.pct > 0 && (
          <span key={d.label} title={`${d.label}: ${d.count}`} className="h-full border-r-2 border-graphite-950 last:border-r-0" style={{ width: `${d.pct}%`, background: seq(ramp[i]) }} />
        ))}
      </div>
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[12px]">
        {r.size_dist.map((d, i) => (
          <li key={d.label} className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-[2px]" style={{ background: seq(ramp[i]) }} />
            <span className="text-graphite-200">{d.label}</span>
            <span className="num text-muted-foreground">{d.count.toLocaleString()} · {d.pct}%</span>
          </li>
        ))}
      </ul>
    </section>
  )
}

function Dimensions({ r }: { r: AnalyticsReport }) {
  const rows = r.image_size_dist
  const max = Math.max(1, ...rows.map((x) => x.count))
  return (
    <section aria-label="Image dimensions">
      <H2 sub="width × height of the source images">Image dimensions</H2>
      {rows.length === 0 ? (
        <p className="text-[12.5px] text-muted-foreground">No readable image dimensions.</p>
      ) : (
        <ul className="flex max-h-56 flex-col gap-1 overflow-y-auto pr-1">
          {rows.map((d) => (
            <li key={d.label} className="flex items-center gap-3 text-[12px]">
              <span className="num w-28 shrink-0 text-right text-graphite-200">{d.label}</span>
              <span className="h-2.5 flex-1 overflow-hidden rounded-[2px] bg-graphite-850"><span className="block h-full bg-chart-2" style={{ width: `${(d.count / max) * 100}%`, minWidth: 2 }} /></span>
              <span className="num w-32 shrink-0 whitespace-nowrap text-muted-foreground">{d.count.toLocaleString()} · {d.pct}%</span>
            </li>
          ))}
        </ul>
      )}
      {r.unreadable_images > 0 && <p className="mt-1.5 text-[12px] text-state-warn">{r.unreadable_images} image{r.unreadable_images === 1 ? "" : "s"} could not be read.</p>}
    </section>
  )
}

// ── data quality, with the repairs the classic page offers ───────────────────

type Fix = { issue: string; title: string; message: string; primary: [string, string]; secondary?: [string, string] }

function Quality({ r, fixUrl }: { r: AnalyticsReport; fixUrl: string }) {
  const q = r.quality
  const [open, setOpen] = useState<Fix | null>(null)
  const [busy, setBusy] = useState(false)
  const qc = useQueryClient()
  const issues: (Fix & { count: number; text: string })[] = []
  if (q.orphan_label_files) issues.push({
    issue: "orphan_label_files", count: q.orphan_label_files,
    text: `label file${q.orphan_label_files === 1 ? "" : "s"} with no matching image${q.orphan_examples.length ? ` (e.g. ${q.orphan_examples.join(", ")})` : ""}`,
    title: "Delete orphan label files", message: `Delete ${q.orphan_label_files} label file(s) that match no image?`, primary: ["delete", "Delete them"],
  })
  if (q.invalid_class_regions) issues.push({
    issue: "invalid_class_regions", count: q.invalid_class_regions,
    text: "regions with a class index outside classes.txt (left out of the numbers above)",
    title: "Remove invalid regions", message: `Remove ${q.invalid_class_regions} region(s) whose class index is outside classes.txt?`, primary: ["remove", "Remove them"],
  })
  if (q.out_of_bounds_boxes) issues.push({
    issue: "out_of_bounds_boxes", count: q.out_of_bounds_boxes, text: "boxes reaching past the image edge",
    title: "Fix out-of-bounds boxes", message: `Fix ${q.out_of_bounds_boxes} box(es) that reach past the image? Clipping keeps the label and fits it to the image.`,
    primary: ["clip", "Clip to the image"], secondary: ["remove", "Remove them"],
  })
  if (q.zero_area_boxes) issues.push({
    issue: "zero_area_boxes", count: q.zero_area_boxes, text: "boxes with zero or negative area",
    title: "Remove zero-area boxes", message: `Remove ${q.zero_area_boxes} box(es) with zero or negative area?`, primary: ["remove", "Remove them"],
  })

  async function apply(action: string) {
    if (!open) return
    setBusy(true)
    try {
      const body = new URLSearchParams({ dataset_id: String(r.dataset.pk), issue: open.issue, action })
      const res = await fetch(fixUrl, {
        method: "POST", credentials: "same-origin", body,
        headers: { "X-CSRFToken": csrf(), "Content-Type": "application/x-www-form-urlencoded", Accept: "application/json" },
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.error || `The fix failed (${res.status}).`)
      toast.success(`${open.title}: done. Changed files were backed up first.`)
      setOpen(null)
      await qc.invalidateQueries({ queryKey: ["dataset-analytics"] })
    } catch (e) {
      toast.error((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section aria-label="Data quality">
      <H2 sub="checked on every run; duplicates have their own action">Data quality</H2>
      {issues.length === 0 ? (
        <p className="flex items-center gap-2 text-[13px] text-state-ok"><span className="size-2 rounded-full bg-state-ok" />No problems found.</p>
      ) : (
        <ul className="flex flex-col gap-1.5">
          {issues.map((i) => (
            <li key={i.issue} className="flex items-start gap-3 rounded-[3px] border-l-2 border-state-warn bg-graphite-900 py-2 pl-3 pr-2 text-[12.5px]">
              <span className="num pt-px text-[13px] text-state-warn">{i.count.toLocaleString()}</span>
              <span className="flex-1 text-graphite-200">{i.text}</span>
              <Button size="sm" variant="outline" className="h-7 shrink-0" onClick={() => setOpen(i)}>Fix…</Button>
            </li>
          ))}
        </ul>
      )}
      {q.empty_label_files > 0 && (
        <p className="mt-2 text-[12px] text-muted-foreground">{q.empty_label_files.toLocaleString()} empty label file{q.empty_label_files === 1 ? "" : "s"}: background images, not counted as a problem.</p>
      )}
      <Dialog open={!!open} onOpenChange={(o) => !o && !busy && setOpen(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle className="label text-[18px]">{open?.title} · {r.dataset.name}</DialogTitle>
            <DialogDescription className="text-[13px] leading-relaxed text-graphite-200">
              {open?.message} The label files change on disk; every file is backed up before it is rewritten.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="ghost" disabled={busy} onClick={() => setOpen(null)}>Cancel</Button>
            {open?.secondary && <Button variant="outline" disabled={busy} onClick={() => apply(open.secondary![0])}>{open.secondary[1]}</Button>}
            {open && <Button disabled={busy} onClick={() => apply(open.primary[0])}>{busy ? "Applying…" : open.primary[1]}</Button>}
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </section>
  )
}
