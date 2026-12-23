// Shared pieces of the Generate / Score launch forms and the job page.

import { useId } from "react"
import { cn } from "@/lib/utils"
import { PANEL } from "../reports/rpUi"
import type { LaunchNode, Runner } from "./synthApi"

export const FIELD = "h-9 w-full min-w-0 rounded-md border border-graphite-700 bg-graphite-900 px-3 py-1 text-[13px] outline-none placeholder:text-graphite-600 focus-visible:border-fluoro focus-visible:ring-[3px] focus-visible:ring-fluoro/20 disabled:opacity-50"
export const AREA = "w-full min-w-0 rounded-md border border-graphite-700 bg-graphite-900 px-3 py-2 text-[13px] leading-relaxed outline-none placeholder:text-graphite-600 focus-visible:border-fluoro focus-visible:ring-[3px] focus-visible:ring-fluoro/20"

/** A labelled control. ``hint`` sits under it, in the muted voice. */
export function Field({ label, hint, className, children }: {
  label: string; hint?: React.ReactNode; className?: string; children: (id: string) => React.ReactNode
}) {
  const id = useId()
  return (
    <div className={cn("flex min-w-0 flex-col gap-1", className)}>
      <label htmlFor={id} className="text-[12px] font-semibold uppercase tracking-[0.05em] text-muted-foreground">{label}</label>
      {children(id)}
      {hint && <p className="text-[11.5px] leading-snug text-muted-foreground">{hint}</p>}
    </div>
  )
}

export function TextField({ label, hint, value, onChange, placeholder, className, mono }: {
  label: string; hint?: React.ReactNode; value: string; onChange: (v: string) => void; placeholder?: string; className?: string; mono?: boolean
}) {
  return (
    <Field label={label} hint={hint} className={className}>
      {(id) => <input id={id} value={value} placeholder={placeholder} onChange={(e) => onChange(e.target.value)} className={cn(FIELD, mono && "font-mono text-[12.5px]")} />}
    </Field>
  )
}

export function NumberField({ label, hint, value, onChange, step, min, max, className }: {
  label: string; hint?: React.ReactNode; value: number | null | undefined; onChange: (v: number | null) => void
  step?: number; min?: number; max?: number; className?: string
}) {
  return (
    <Field label={label} hint={hint} className={className}>
      {(id) => (
        <input id={id} type="number" inputMode="decimal" value={value ?? ""} step={step} min={min} max={max}
          onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} className={cn(FIELD, "num")} />
      )}
    </Field>
  )
}

export function FormSection({ n, title, note, children, className }: {
  n: number; title: string; note?: React.ReactNode; children: React.ReactNode; className?: string
}) {
  return (
    <section className={cn(PANEL, "px-4 pb-4 pt-3", className)} aria-labelledby={`fs-${n}`}>
      <header className="mb-3 flex items-baseline gap-2.5">
        <span className="num text-[12px] text-fluoro">{String(n).padStart(2, "0")}</span>
        <h2 id={`fs-${n}`} className="label text-[14px] font-bold uppercase tracking-[0.04em]">{title}</h2>
        {note && <span className="text-[12px] text-muted-foreground">{note}</span>}
      </header>
      {children}
    </section>
  )
}

export function runnerLine(r: Runner | null | undefined): { tone: "ok" | "warn" | "err"; text: string } {
  if (!r) return { tone: "err", text: "this node cannot launch: reinstall it from a current blob" }
  if (!r.alive) {
    return { tone: "warn", text: r.age_s != null ? `runner silent for ${Math.round(r.age_s)} s: jobs wait until it is back` : "runner not started: jobs wait until it is (see RUNNER.md)" }
  }
  const who = [r.user, r.host].filter(Boolean).join("@")
  return { tone: "ok", text: `runner up${who ? ` (${who})` : ""}${r.busy ? `, busy with ${r.busy}` : ", idle"}` }
}

export function NodePicker({ nodes, value, onChange, kind }: {
  nodes: LaunchNode[]; value: number | null; onChange: (pk: number) => void; kind: "generate" | "score"
}) {
  if (!nodes.length) {
    return (
      <div role="alert" className="rounded-md border border-state-warn/50 bg-state-warn/5 px-3.5 py-2.5 text-[13px] text-graphite-200">
        No build node serves synthetic runs yet. Install the node on the generation box with <code className="text-foreground">NODE_SYNTH_DIR</code> set,
        add it under Bundles → Build nodes, and ping it.
      </div>
    )
  }
  const node = nodes.find((n) => n.pk === value)
  const line = runnerLine(node?.runner)
  const missing = node?.runner?.alive && node.runner.kinds && !node.runner.kinds.includes(kind)
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <label className="flex items-center gap-2 text-[13px]">
        <span className="text-muted-foreground">on</span>
        <select value={value ?? ""} onChange={(e) => onChange(Number(e.target.value))} className={cn(FIELD, "w-auto")} aria-label="Generation box">
          {nodes.map((n) => <option key={n.pk} value={n.pk} disabled={!n.can_launch}>{n.name}{n.can_launch ? "" : " (cannot launch)"}</option>)}
        </select>
      </label>
      <span className={cn("flex items-center gap-1.5 text-[12.5px]", line.tone === "ok" ? "text-state-ok" : line.tone === "warn" ? "text-state-warn" : "text-state-err")}>
        <span className={cn("size-1.5 rounded-full", line.tone === "ok" ? "bg-state-ok" : line.tone === "warn" ? "bg-state-warn" : "bg-state-err")} aria-hidden />
        {line.text}
      </span>
      {missing && <span className="text-[12.5px] text-state-err">the runner has no --{kind} command</span>}
      {node?.in_gpu_pool && <span className="text-[12.5px] text-state-warn">still in the GPU pool: untick it on its Build node row, or trainings will land on this GPU</span>}
    </div>
  )
}
