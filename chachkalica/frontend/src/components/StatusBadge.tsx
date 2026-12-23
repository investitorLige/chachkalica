import { cn } from "@/lib/utils"

type Tone = "ok" | "run" | "wait" | "warn" | "err" | "idle"

const TONES: Record<string, Tone> = {
  ok: "ok", clean: "ok", online: "ok", active: "ok", ready: "ok", applied: "ok", production: "ok", kept: "ok",
  running: "run", cropping: "run", downloading: "run", reviewing: "run",
  queued: "wait", created: "wait", pending: "wait", unknown: "wait", idle: "wait", dev: "wait", staging: "warn",
  paused: "warn", awaiting_review: "warn", cancel_requested: "warn", duplicates: "warn", shared: "warn", stale: "warn",
  error: "err", offline: "err", unsupported: "err",
  cancelled: "idle", retired: "idle", archived: "idle",
  // GPU pool jobs (training.GpuJob).
  starting: "run", done: "ok", failed: "err", free: "ok", busy: "warn",
  // Synthetic runs (synthgen.SynthRun).
  available: "ok", no_manifest: "warn", invalid: "err", gone: "idle",
  // Launched synthetic jobs (synthgen.SynthJob).
  lost: "err",
}

const DOT: Record<Tone, string> = {
  ok: "bg-state-ok",
  run: "bg-state-run pulse-run",
  wait: "bg-state-wait",
  warn: "bg-state-warn",
  err: "bg-state-err",
  idle: "bg-graphite-600",
}

const TEXT: Record<Tone, string> = {
  ok: "text-state-ok",
  run: "text-fluoro",
  wait: "text-graphite-200",
  warn: "text-state-warn",
  err: "text-state-err",
  idle: "text-graphite-400",
}

export function toneOf(status: string | null | undefined): Tone {
  return TONES[(status ?? "").toLowerCase()] ?? "wait"
}

export function StatusBadge({ status, detail, className }: { status: string | null | undefined; detail?: string; className?: string }) {
  if (!status) return <span className="text-muted-foreground">—</span>
  const tone = toneOf(status)
  return (
    <span className={cn("inline-flex items-baseline gap-1.5 label font-semibold uppercase text-[12px] tracking-[0.04em]", TEXT[tone], className)}>
      <span aria-hidden className={cn("size-2 shrink-0 self-center rounded-full", DOT[tone])} />
      <span className="whitespace-nowrap">{status.replace(/_/g, " ")}</span>
      {detail && detail.toLowerCase() !== status.toLowerCase() && (() => {
        const rest = detail.replace(new RegExp(`^${status}\\s*`, "i"), "")
        const numeric = /^[\d\s/.,%:()-]+$/.test(rest)
        return <span className={cn("font-sans normal-case tracking-normal font-normal text-muted-foreground text-[12px]", numeric && "num whitespace-nowrap")}>{rest}</span>
      })()}
    </span>
  )
}
