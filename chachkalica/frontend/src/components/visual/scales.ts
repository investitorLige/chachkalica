// Sequential magnitude on the dark ground: one hue (the vest), graphite -> fluoro.
export function seq(t: number | null | undefined): string {
  if (t == null || Number.isNaN(t)) return "transparent"
  const v = Math.max(0, Math.min(1, t))
  const L = 0.3 + v * 0.58
  const C = 0.03 + v * 0.18
  return `oklch(${L.toFixed(3)} ${C.toFixed(3)} 124)`
}

/** Ink that stays legible on a seq() fill. */
export function seqInk(t: number | null | undefined): string {
  return t != null && t > 0.55 ? "var(--fluoro-ink)" : "var(--graphite-50)"
}

export const STATUS_FILL: Record<string, string> = {
  ok: "var(--state-ok)", clean: "var(--state-ok)", online: "var(--state-ok)", active: "var(--state-ok)", ready: "var(--state-ok)", production: "var(--state-ok)", kept: "var(--state-ok)",
  running: "var(--state-run)", cropping: "var(--state-run)", downloading: "var(--state-run)", reviewing: "var(--state-run)",
  queued: "var(--state-wait)", created: "var(--state-wait)", pending: "var(--state-wait)", unknown: "var(--state-wait)", unchecked: "var(--state-wait)", dev: "var(--state-wait)",
  paused: "var(--state-warn)", awaiting_review: "var(--state-warn)", stale: "var(--state-warn)", duplicates: "var(--state-warn)", shared: "var(--state-warn)", staging: "var(--state-warn)", cancel_requested: "var(--state-warn)",
  error: "var(--state-err)", offline: "var(--state-err)", unsupported: "var(--state-err)",
  cancelled: "var(--graphite-600)", retired: "var(--graphite-600)", archived: "var(--graphite-600)", rows: "var(--graphite-400)",
}
export const statusFill = (s: string | null | undefined) => STATUS_FILL[(s ?? "").toLowerCase()] ?? "var(--graphite-400)"
