import { forwardRef, useEffect, useImperativeHandle, useRef } from "react"
import { cn } from "@/lib/utils"

/** What an overlay is handed each frame: a cleared, DPR-scaled context and the video's letterboxed rect. */
export type OverlayFrame = {
  g: CanvasRenderingContext2D
  /** Seconds into the clip; the decoded frame's own media time where the browser reports it. */
  time: number
  /** The picture's rect inside the element (the video is letterboxed when aspect ratios differ). */
  ox: number
  oy: number
  vw: number
  vh: number
}

type Props = {
  src: string
  autoPlay?: boolean
  /** Draws over the picture every frame; leave out for a plain player. */
  overlay?: (f: OverlayFrame) => void
  /** Called every frame (or timeupdate) with the clip time, overlay or not. */
  onTime?: (time: number) => void
  className?: string
  videoClassName?: string
  label: string
}

/**
 * The console's one video stage: the classic stream endpoint in a <video>
 * (Range requests, so it seeks), with an optional canvas overlay redrawn on
 * every presented frame. requestVideoFrameCallback gives the exact media time
 * of the frame on screen; browsers without it fall back to currentTime.
 */
export type StageHandle = {
  readonly video: HTMLVideoElement | null
  /** Redraw the overlay now (after a toggle changes what it draws, while paused). */
  redraw: () => void
}

export const VideoStage = forwardRef<StageHandle, Props>(function VideoStage(
  { src, autoPlay, overlay, onTime, className, videoClassName, label }, ref,
) {
  const video = useRef<HTMLVideoElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const redrawRef = useRef<() => void>(() => {})
  useImperativeHandle(ref, () => ({
    get video() { return video.current },
    redraw: () => redrawRef.current(),
  }), [])
  const overlayRef = useRef(overlay)
  overlayRef.current = overlay
  const onTimeRef = useRef(onTime)
  onTimeRef.current = onTime

  useEffect(() => {
    const v = video.current
    if (!v) return
    let handle = 0
    let mediaTime: number | null = null
    function draw() {
      const time = mediaTime ?? v!.currentTime
      onTimeRef.current?.(time)
      const c = canvas.current
      if (!c) return
      const dpr = window.devicePixelRatio || 1
      const w = c.clientWidth, h = c.clientHeight
      if (c.width !== Math.round(w * dpr)) c.width = Math.round(w * dpr)
      if (c.height !== Math.round(h * dpr)) c.height = Math.round(h * dpr)
      const g = c.getContext("2d")
      if (!g) return
      g.setTransform(dpr, 0, 0, dpr, 0, 0)
      g.clearRect(0, 0, w, h)
      if (!overlayRef.current || !v!.videoWidth) return
      const scale = Math.min(w / v!.videoWidth, h / v!.videoHeight)
      const vw = v!.videoWidth * scale, vh = v!.videoHeight * scale
      overlayRef.current({ g, time, ox: (w - vw) / 2, oy: (h - vh) / 2, vw, vh })
    }
    const rvfc = typeof v.requestVideoFrameCallback === "function"
    const tick = (_now: number, meta: VideoFrameCallbackMetadata) => {
      mediaTime = meta?.mediaTime ?? null
      draw()
      handle = v.requestVideoFrameCallback(tick)
    }
    const plain = () => { mediaTime = null; draw() }
    if (rvfc) handle = v.requestVideoFrameCallback(tick)
    else v.addEventListener("timeupdate", plain)
    v.addEventListener("seeked", plain)
    v.addEventListener("loadedmetadata", plain)
    window.addEventListener("resize", plain)
    redrawRef.current = plain
    plain()
    return () => {
      if (rvfc) v.cancelVideoFrameCallback(handle)
      else v.removeEventListener("timeupdate", plain)
      v.removeEventListener("seeked", plain)
      v.removeEventListener("loadedmetadata", plain)
      window.removeEventListener("resize", plain)
    }
  }, [src])

  return (
    <div className={cn("relative overflow-hidden rounded-md bg-black", className)}>
      <video ref={video} src={src} controls autoPlay={autoPlay} preload="metadata" playsInline aria-label={label}
        className={cn("block max-h-[70vh] w-full", videoClassName)}>
        Your browser cannot play this video.
      </video>
      {overlay && <canvas ref={canvas} aria-hidden className="pointer-events-none absolute inset-0 size-full" />}
    </div>
  )
})

/** Seek so the given frame is on screen: its middle, so rounding never lands on a neighbour. */
export function seekFrame(v: HTMLVideoElement, frame: number, fps: number, frames: number) {
  const f = Math.max(0, Math.min(frames - 1, frame))
  v.currentTime = (f + 0.5) / fps
}

/** True while the user is typing in a field, where page shortcuts must stay out of the way. */
export function typing(e: KeyboardEvent) {
  const t = e.target as HTMLElement | null
  const tag = (t?.tagName ?? "").toLowerCase()
  return tag === "input" || tag === "select" || tag === "textarea" || !!t?.isContentEditable
}

/** Name: value pairs under a player, as a divided row of readouts. */
export function Facts({ items }: { items: { label: string; value: React.ReactNode }[] }) {
  return (
    <dl className="flex flex-wrap gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800">
      {items.map((it) => (
        <div key={it.label} className="min-w-[120px] flex-1 bg-graphite-900 px-3 py-2">
          <dt className="label text-[11.5px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{it.label}</dt>
          <dd className="mt-0.5 truncate text-[13.5px] text-foreground">{it.value}</dd>
        </div>
      ))}
    </dl>
  )
}

export function Kbd({ children }: { children: React.ReactNode }) {
  return <kbd className="num rounded-[3px] border border-graphite-700 bg-graphite-850 px-1 text-[11px] text-graphite-200">{children}</kbd>
}

export function Missing({ children }: { children: React.ReactNode }) {
  return (
    <div role="alert" className="rounded-md border border-state-err/40 bg-state-err/5 px-4 py-3 text-[13.5px] text-graphite-200">
      {children}
    </div>
  )
}
