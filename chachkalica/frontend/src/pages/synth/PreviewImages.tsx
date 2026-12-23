import { useQuery } from "@tanstack/react-query"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import type { JobFrames } from "./synthApi"

const file = (pk: number, path: string, thumb: boolean) =>
  `/api/synth/jobs/${pk}/file?path=${encodeURIComponent(path)}${thumb ? "&thumb=1" : ""}`

/**
 * The images a finished generation wrote, read straight from the box (a preview
 * never becomes a run, so this is the only place they show). Click one for full size.
 */
export function PreviewImages({ job, cols = "grid-cols-2", className }: { job: number; cols?: string; className?: string }) {
  const q = useQuery({
    queryKey: ["synth-job-frames", job],
    queryFn: () => api.get<JobFrames>(`/api/synth/jobs/${job}/frames`),
    staleTime: Infinity,
  })
  if (q.error) return <p className="text-[12.5px] text-state-err">{(q.error as Error).message}</p>
  if (!q.data) return <p className="text-[12.5px] text-muted-foreground">Reading the images from the box…</p>
  if (!q.data.frames.length) return <p className="text-[12.5px] text-muted-foreground">The script wrote no frames.</p>
  return (
    <div className={cn("grid gap-2", cols, className)}>
      {q.data.frames.map((f) => (
        <figure key={f.key} className="min-w-0">
          {f.failed ? (
            <div className="flex aspect-video items-center justify-center rounded-[3px] border border-state-err/50 text-[12px] text-state-err">failed</div>
          ) : (
            <a href={file(job, f.file, false)} target="_blank" rel="noreferrer" title={f.prompt}
              className="block overflow-hidden rounded-[3px] border border-graphite-800 bg-graphite-950 hover:border-fluoro/70 focus-visible:outline-2 focus-visible:outline-fluoro">
              <img src={file(job, f.file, true)} alt={f.prompt} loading="lazy" className="aspect-video w-full object-cover" />
            </a>
          )}
          <figcaption className="mt-0.5 flex gap-2 text-[11px] text-muted-foreground">
            <span className="num text-graphite-200">{f.key}</span>
            {f.seed != null && <span className="num">seed {f.seed}</span>}
          </figcaption>
        </figure>
      ))}
    </div>
  )
}
