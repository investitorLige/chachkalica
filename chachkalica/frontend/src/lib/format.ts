export function ago(iso: string | null | undefined): string {
  if (!iso) return "—"
  const t = new Date(iso).getTime()
  if (Number.isNaN(t)) return "—"
  const s = Math.round((Date.now() - t) / 1000)
  const future = s < 0
  const a = Math.abs(s)
  const unit = a < 45 ? null : a < 3600 ? `${Math.round(a / 60)}m` : a < 86400 ? `${Math.round(a / 3600)}h` : a < 86400 * 30 ? `${Math.round(a / 86400)}d` : null
  if (a < 45) return "just now"
  if (!unit) return new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })
  return future ? `in ${unit}` : `${unit} ago`
}
export function stamp(iso: string | null | undefined): string {
  if (!iso) return "—"
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return String(iso)
  return d.toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" })
}

export function duration(from: string | null | undefined, to?: string | null): string {
  if (!from) return "—"
  const ms = (to ? new Date(to).getTime() : Date.now()) - new Date(from).getTime()
  if (!(ms >= 0)) return "—"
  const m = Math.floor(ms / 60000)
  if (m < 1) return `${Math.round(ms / 1000)}s`
  if (m < 60) return `${m}m`
  const h = Math.floor(m / 60)
  if (h < 48) return `${h}h ${String(m % 60).padStart(2, "0")}m`
  return `${Math.floor(h / 24)}d ${h % 24}h`
}

export function num(v: unknown, digits = 3): string {
  if (v === null || v === undefined || v === "") return "—"
  const n = typeof v === "number" ? v : Number(v)
  if (!Number.isFinite(n)) return String(v)
  if (Number.isInteger(n)) return Math.abs(n) >= 10000 ? n.toLocaleString("en-US") : String(n)
  if (Math.abs(n) < 1) return n.toFixed(digits)
  return n.toLocaleString("en-US", { maximumFractionDigits: 2 })
}

export function pct(done: number | null, total: number | null): number | null {
  if (done == null || !total) return null
  return Math.max(0, Math.min(1, done / total))
}
