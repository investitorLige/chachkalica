import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Link } from "react-router"
import { ChevronRight, Images } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"

/** ``dataset-evals/<pk>/bucket-images``: one cut's images, by the dataset they came from. */
export type CutImagesResponse = {
  dataset: { pk: number | null; name: string }
  dim: string; bucket: string; label: string
  count: number; of: number; has_sources: boolean
  sources: { dataset: string; images: string[]; origins: { dataset: string; images: string[] }[] }[]
  error?: string
}

export const cutImagesUrl = (pk: string | number, dim: string | null, bucket: string | null | undefined) => {
  const q = new URLSearchParams()
  if (dim) q.set("dim", dim)
  if (dim && bucket) q.set("bucket", bucket)
  return `/api/dataset-evals/${encodeURIComponent(String(pk))}/bucket-images${q.size ? `?${q}` : ""}`
}

/** The label previewer on the eval's test set, showing only this cut (and, with ``from``, one source's share of it). */
function previewUrl(datasetPk: number, evalPk: string | number, dim: string | null, bucket: string | undefined, from?: string) {
  const q = new URLSearchParams({ cut: String(evalPk) })
  if (dim) q.set("dim", dim)
  if (dim && bucket) q.set("bucket", bucket)
  if (from !== undefined) q.set("from", from)
  return `/datasets/labels/${datasetPk}?${q}`
}

type Group = { dataset: string; images: string[]; origins: { dataset: string; images: string[] }[] }

/**
 * One matrix cell's images in the current cut, by the dataset they came from:
 * each source with its count, a merged source opening to the datasets it was
 * built from. Every name opens the label previewer on those images.
 * ``part``: the cell is a merged dataset's part, so only that part's images.
 */
export function CutImagesList({ evalPk, dim, bucket, part, onOpen }: {
  evalPk: string | number; dim: string | null; bucket: string | undefined; part?: string
  /** Called when a link is followed (to close the popup). */
  onOpen?: () => void
}) {
  const q = useQuery({
    queryKey: ["cut-images", evalPk, dim, bucket],
    queryFn: () => api.get<CutImagesResponse>(cutImagesUrl(evalPk, dim, bucket)),
    enabled: !dim || !!bucket,
    staleTime: 10 * 60_000,
  })
  const d = q.data
  if (q.isLoading) return <div className="flex flex-col gap-1.5 py-1">{[0, 1, 2].map((i) => <div key={i} className="h-5 animate-pulse rounded-[2px] bg-graphite-800" />)}</div>
  if (q.error) return <p className="text-[12px] text-state-err">{(q.error as Error).message}</p>
  if (!d || d.error || d.dataset.pk == null) return <p className="text-[12px] text-state-err">{d?.error ?? "No image list for this eval."}</p>

  // A part's row: only the images that came through that part.
  let groups: Group[] = d.has_sources ? d.sources : []
  let from: string | undefined
  if (part) {
    const own = groups.find((g) => g.dataset === part)
    const viaOrigin = groups.flatMap((g) => g.origins).find((o) => o.dataset === part)
    groups = own ? [{ ...own, dataset: part }] : viaOrigin ? [{ dataset: part, images: viaOrigin.images, origins: [] }] : []
    from = part
  }
  const total = part ? (groups[0]?.images.length ?? 0) : d.count
  const pk = d.dataset.pk
  return (
    <div className="flex flex-col gap-0.5 text-[12px]">
      <p className="mb-1 text-muted-foreground">
        <span className="num text-foreground">{total.toLocaleString()}</span> of <span className="num">{d.of.toLocaleString()}</span> images
        {part && <> from <span className="text-graphite-200">{part}</span></>} are in <span className="text-fluoro">{d.label}</span>.
      </p>
      {total === 0 ? <p className="text-muted-foreground">Nothing to show.</p> : (
        <>
          <Link to={previewUrl(pk, evalPk, dim, bucket, from)} onClick={onOpen}
            className="flex items-center gap-1.5 rounded-[2px] px-1 py-1 font-medium text-foreground hover:bg-graphite-800">
            <Images className="size-3.5" /> All {total.toLocaleString()} images
            <span className="ml-auto text-[11px] font-normal text-muted-foreground">preview ›</span>
          </Link>
          {!part && groups.length > 0 && <p className="mt-1 text-[11px] uppercase tracking-[0.06em] text-muted-foreground">By source dataset</p>}
          {(!part ? groups : groups.filter((g) => g.origins.length)).map((g) => (
            <SourceRow key={g.dataset || "?"} g={g} pk={pk} evalPk={evalPk} dim={dim} bucket={bucket} onOpen={onOpen} originsOnly={!!part} />
          ))}
          {!d.has_sources && !part && <p className="mt-1 text-muted-foreground">This test set records no image sources (not a merge).</p>}
        </>
      )}
    </div>
  )
}

function SourceRow({ g, pk, evalPk, dim, bucket, onOpen, originsOnly }: {
  g: Group; pk: number; evalPk: string | number; dim: string | null; bucket: string | undefined; onOpen?: () => void; originsOnly?: boolean
}) {
  const [open, setOpen] = useState(originsOnly)
  const link = (name: string, n: number, small?: boolean) => (
    <Link to={previewUrl(pk, evalPk, dim, bucket, name)} onClick={onOpen}
      className={cn("flex min-w-0 flex-1 items-baseline gap-2 rounded-[2px] px-1 py-0.5 hover:bg-graphite-800",
        small ? "text-[11.5px] text-graphite-400 hover:text-graphite-200" : "text-graphite-200 hover:text-foreground")}>
      <span className="truncate">{name || <em className="text-muted-foreground">unknown source</em>}</span>
      <span className="num ml-auto shrink-0 text-muted-foreground">{n.toLocaleString()}</span>
    </Link>
  )
  return (
    <div>
      {!originsOnly && (
        <div className="flex items-center">
          {g.origins.length > 0
            ? <button onClick={() => setOpen((o) => !o)} aria-expanded={open} aria-label={`Datasets ${g.dataset} was merged from`}
                className="grid size-5 shrink-0 place-items-center rounded-[2px] text-muted-foreground hover:bg-graphite-800 hover:text-foreground">
                <ChevronRight className={cn("size-3.5 transition-transform", open && "rotate-90")} />
              </button>
            : <span className="size-5 shrink-0" />}
          {link(g.dataset, g.images.length)}
        </div>
      )}
      {open && g.origins.length > 0 && (
        <div className={cn("flex flex-col gap-0.5 border-l border-graphite-800 pl-2", originsOnly ? "ml-1" : "ml-[18px]")}>
          {g.origins.map((o) => <div key={o.dataset} className="flex">{link(o.dataset, o.images.length, true)}</div>)}
        </div>
      )}
    </div>
  )
}
