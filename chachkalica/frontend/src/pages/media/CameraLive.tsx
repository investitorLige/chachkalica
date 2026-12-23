import { useParams, useSearchParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { ArrowUpRight } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { ago, stamp } from "@/lib/format"
import { useNav } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Facts, Missing } from "./Player"
import { PANEL, resourceRoute, type CameraLiveCtx } from "./mediaApi"

/**
 * A camera's live view (classic `cameras/camera/live/`). The picture is the
 * classic MJPEG endpoint, raw or with the model's boxes drawn in; keeping the
 * annotated stream open is what keeps live inference running. The status
 * and the latest detections are re-read every few seconds.
 */
export function CameraLive() {
  const { pk = "" } = useParams()
  const { data: areas } = useNav()
  const [params, setParams] = useSearchParams()
  const annotated = params.get("annotated") === "1"
  const q = useQuery({
    queryKey: ["media-camera-live", pk, annotated],
    queryFn: () => api.get<CameraLiveCtx>(`/api/media/cameras/${pk}/live${annotated ? "?annotated=1" : ""}`),
    refetchInterval: 3_000,
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const ctx = q.data
  const inf = ctx.inference
  const toggle = (on: boolean) => setParams((p) => { const n = new URLSearchParams(p); if (on) n.set("annotated", "1"); else n.delete("annotated"); return n }, { replace: true })
  const mjpeg = classicUrl(ctx.urls.mjpeg)

  return (
    <>
      <PageHeader
        title={`Live: ${ctx.name}`}
        crumbs={[{ label: "Cameras", to: resourceRoute(areas, "cameras.camera", "cameras") }, { label: ctx.name, to: resourceRoute(areas, "cameras.camera", "cameras", ctx.pk) }, { label: "Live" }]}
        meta={
          <>
            <StatusBadge status={ctx.status} detail={ctx.status_display} />
            {ctx.last_checked_at && <span>last checked <span className="num text-graphite-200" title={stamp(ctx.last_checked_at)}>{ago(ctx.last_checked_at)}</span></span>}
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={classicUrl(ctx.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <div role="group" aria-label="Stream" className="flex overflow-hidden rounded-md border border-graphite-700">
              {([false, true] as const).map((on) => (
                <button key={String(on)} type="button" aria-pressed={annotated === on} onClick={() => toggle(on)}
                  className={cn("h-8 px-3 text-[13px] font-medium", annotated === on ? "bg-graphite-800 text-foreground" : "text-muted-foreground hover:bg-graphite-850")}>
                  {on ? "Annotated" : "Raw"}
                </button>
              ))}
            </div>
          </>
        }
      />

      <div className="grid max-w-[1400px] grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_300px]">
        <div className="flex flex-col gap-3">
          {/* Keyed on the URL: switching streams closes the old connection. */}
          <img key={mjpeg} src={mjpeg} alt={`Live view of ${ctx.name}, ${annotated ? "annotated" : "raw"}`} className="block w-full rounded-md bg-black" />
          {ctx.last_error && <Missing>{ctx.last_error}</Missing>}
          {annotated && !inf?.enabled && (
            <Missing>Live inference is not enabled for this camera, so the annotated stream will stay blank. Enable it on the camera's page.</Missing>
          )}
          {inf?.enabled && (
            <Facts items={[
              { label: "Model", value: <>{inf.model_label} <span className="num text-muted-foreground">[{inf.pipeline}]</span></> },
              { label: "Inference", value: <StatusBadge status={inf.status} detail={inf.status_display} /> },
              { label: "Latency", value: <span className="num">{inf.last_latency_ms != null ? `${inf.last_latency_ms} ms` : "—"}</span> },
              { label: "Last run", value: <span className="num" title={stamp(inf.last_inference_at)}>{ago(inf.last_inference_at)}</span> },
              { label: "Boxes refresh", value: <span className="num">up to {inf.target_fps} fps</span> },
            ]} />
          )}
          {inf?.enabled && annotated && <p className="text-[12px] text-muted-foreground">The video itself stays at the camera's preview rate; only the boxes refresh at the inference rate.</p>}
          {inf?.enabled && inf.last_error && <Missing>{inf.last_error}</Missing>}
        </div>

        {inf?.enabled && annotated && (
          <section aria-label="Latest detections" className={cn(PANEL, "self-start")}>
            <h2 className="label flex items-baseline gap-2 border-b border-graphite-800 px-3.5 py-2.5 text-[13px] font-bold uppercase tracking-[0.05em]">
              Latest detections <span className="num font-normal text-muted-foreground">{ctx.boxes.length}</span>
            </h2>
            {!ctx.boxes.length ? (
              <p className="px-3.5 py-4 text-[12.5px] text-muted-foreground">No detections cached yet.</p>
            ) : (
              <ul className="max-h-[60vh] divide-y divide-graphite-850 overflow-y-auto">
                {ctx.boxes.map((b, i) => (
                  <li key={i} className="flex items-center gap-3 px-3.5 py-2 text-[13px]">
                    <span className="flex-1 truncate">{b.class_name || "?"}</span>
                    <span aria-hidden className="h-1.5 w-14 overflow-hidden rounded-full bg-graphite-800"><span className="block h-full bg-chart-2" style={{ width: `${Math.max(0, Math.min(1, b.confidence ?? 0)) * 100}%` }} /></span>
                    <span className="num w-10 text-right text-graphite-200">{b.confidence != null ? b.confidence.toFixed(2) : "—"}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        )}
      </div>
    </>
  )
}
