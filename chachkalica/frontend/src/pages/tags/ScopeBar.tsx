import { useMemo, useState } from "react"
import { useSearchParams } from "react-router"
import { Plus, X } from "lucide-react"
import { cn } from "@/lib/utils"
import { fmtX, type ScopeOption, type ScopeState } from "./taApi"

/** One condition as it rides in the URL: ``[tag, op, value]``. */
type Cond = [string, string, string | number | string[] | [number, number]]

const NUMERIC_OPS = [">", ">=", "<", "<=", "between"] as const
const NAMED_OPS = ["=", "!=", "in"] as const
const OP_LABEL: Record<string, string> = { "=": "is", "!=": "is not", in: "is one of", ">": ">", ">=": "≥", "<": "<", "<=": "≤", between: "between" }

const field = "h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12px] text-foreground"

/** A raw measure as the reader types it: a fraction of the frame reads as a percentage. */
const toShown = (v: number, o: ScopeOption) => (o.x_format === "fraction" ? +(v * 100).toFixed(2) : +v.toFixed(o.x_format === "px" ? 0 : 3))
const fromShown = (v: number, o: ScopeOption) => (o.x_format === "fraction" ? v / 100 : v)
const unitOf = (o: ScopeOption) => (o.x_format === "fraction" ? "%" : o.x_format === "px" ? "px" : o.unit)

export function parseScope(raw: string | null): Cond[] {
  if (!raw) return []
  try { const v = JSON.parse(raw); return Array.isArray(v) ? (v as Cond[]) : [] } catch { return [] }
}

function condText(c: Cond, o: ScopeOption | undefined) {
  const [, op, v] = c
  const show = (x: number) => (o ? fmtX(x, o.x_format) + (o.x_format || !o.unit ? "" : ` ${o.unit}`) : String(x))
  if (op === "between" && Array.isArray(v)) return `${OP_LABEL[op]} ${show(Number(v[0]))} – ${show(Number(v[1]))}`
  if (op === "in" && Array.isArray(v)) return `${OP_LABEL[op]} ${(v as string[]).join(", ")}`
  if (typeof v === "number") return `${OP_LABEL[op]} ${show(v)}`
  return `${OP_LABEL[op] ?? op} ${v}`
}

/**
 * "Take exactly this section of the eval": conditions ANDed into ``?scope=``.
 * The server narrows the match table before any tag is built, so every number
 * on the page — headline, curves, bars, cross-tabs, galleries, What drives
 * errors — describes the section alone. Frame conditions drop frames; box
 * conditions ignore the boxes they rule out (COCO's rule), keeping every
 * frame's false alarms unless "only frames with a matching box" is on.
 */
export function ScopeBar({ scope, onChange }: { scope?: ScopeState | null; onChange?: () => void }) {
  const [params, setParams] = useSearchParams()
  const conds = useMemo(() => parseScope(params.get("scope")), [params])
  const framesOnly = params.get("scope_frames") === "1"
  const [adding, setAdding] = useState(false)
  const options = scope?.options ?? []
  const byName = useMemo(() => new Map(options.map((o) => [o.name, o])), [options])
  if (!scope) return null

  const write = (next: Cond[], frames = framesOnly) => {
    onChange?.()
    setParams((cur) => {
      const n = new URLSearchParams(cur)
      if (next.length) n.set("scope", JSON.stringify(next)); else n.delete("scope")
      const hasBox = next.some(([t]) => byName.get(t)?.kind === "box")
      if (frames && hasBox) n.set("scope_frames", "1"); else n.delete("scope_frames")
      return n
    })
  }
  const hasBox = conds.some(([t]) => byName.get(t)?.kind === "box")
  const a = scope.applied

  return (
    <section aria-label="Section of the eval" className="mb-4 rounded-md border border-graphite-800 bg-graphite-900/60 px-3 py-2.5 text-[12.5px]">
      <div className="flex flex-wrap items-center gap-2">
        <span className="label mr-1 text-[13px] font-bold uppercase tracking-[0.05em] text-foreground">Section</span>
        {conds.length === 0 && !adding && <span className="text-muted-foreground">the whole eval</span>}
        {conds.map((c, i) => {
          const o = byName.get(c[0])
          return (
            <span key={i} className="band-v inline-flex items-center gap-1.5 rounded-[3px] bg-graphite-800 py-1 pl-3 pr-1.5 text-foreground">
              <span className="text-graphite-200">{o?.kind === "box" ? "box" : "frame"}</span>
              <span className="font-medium">{o?.label ?? c[0]}</span>
              <span className="num">{condText(c, o)}</span>
              <button aria-label={`Remove ${o?.label ?? c[0]}`} onClick={() => write(conds.filter((_, j) => j !== i))}
                className="ml-0.5 rounded-[2px] p-0.5 text-graphite-400 hover:bg-graphite-700 hover:text-foreground">
                <X className="size-3.5" />
              </button>
            </span>
          )
        })}
        {adding
          ? <Editor options={options} onCancel={() => setAdding(false)} onAdd={(c) => { setAdding(false); write([...conds, c]) }} />
          : <button onClick={() => setAdding(true)} className="inline-flex items-center gap-1 rounded-[3px] px-2 py-1 text-graphite-200 hover:bg-graphite-800 hover:text-foreground">
              <Plus className="size-3.5" />{conds.length ? "and…" : "Add condition"}
            </button>}
        {conds.length > 0 && (
          <button onClick={() => write([], false)} className="ml-auto text-graphite-200 underline underline-offset-4">Whole eval</button>
        )}
      </div>

      {hasBox && (
        <label className="mt-2 flex w-fit cursor-pointer items-center gap-2 text-graphite-200">
          <input type="checkbox" checked={framesOnly} onChange={(e) => write(conds, e.target.checked)} className="accent-[var(--fluoro)]" />
          Only frames that contain a matching box
        </label>
      )}

      {scope.error && <p role="alert" className="mt-2 text-state-warn">{scope.error}</p>}

      {a && (
        <p className="mt-2 text-muted-foreground">
          <span className="num text-graphite-200">{a.after.images}</span> of <span className="num">{a.before.images}</span> frames ·{" "}
          <span className="num text-graphite-200">{a.after.gt}</span> of <span className="num">{a.before.gt}</span> labelled boxes
          {a.ignored_predictions > 0 && <> · <span className="num text-graphite-200">{a.ignored_predictions.toLocaleString()}</span> predictions on out-of-section boxes ignored</>}
          {hasBox && !a.frames_with_match && (
            <span className="block">Boxes outside the section are ignored, along with the predictions that found them. False alarms that found no box carry no box tag, so they stay on every frame; tick the box above to count only frames that hold a matching box.</span>
          )}
        </p>
      )}
    </section>
  )
}

function Editor({ options, onAdd, onCancel }: { options: ScopeOption[]; onAdd: (c: Cond) => void; onCancel: () => void }) {
  const [tag, setTag] = useState(options[0]?.name ?? "")
  const o = options.find((x) => x.name === tag)
  const ops = o?.numeric ? [...NUMERIC_OPS, ...(o.values.length ? NAMED_OPS : [])] : NAMED_OPS
  const [op, setOp] = useState<string>(ops[0])
  const [v1, setV1] = useState("")
  const [v2, setV2] = useState("")
  const [picked, setPicked] = useState<string[]>([])
  const pickTag = (name: string) => {
    const next = options.find((x) => x.name === name)
    setTag(name); setOp(next?.numeric ? ">" : "="); setV1(""); setV2(""); setPicked([])
  }
  if (!o) return null
  const numeric = (NUMERIC_OPS as readonly string[]).includes(op)
  const unit = unitOf(o)

  let cond: Cond | null = null
  if (numeric) {
    const a = Number(v1), b = Number(v2)
    if (op === "between") { if (v1 !== "" && v2 !== "" && Number.isFinite(a) && Number.isFinite(b)) cond = [tag, op, [fromShown(a, o), fromShown(b, o)]] }
    else if (v1 !== "" && Number.isFinite(a)) cond = [tag, op, fromShown(a, o)]
  } else if (op === "in") { if (picked.length) cond = [tag, op, picked] }
  else if (v1) cond = [tag, op, v1]

  const frames = options.filter((x) => x.kind === "frame"), boxes = options.filter((x) => x.kind === "box")
  return (
    <form className="flex flex-wrap items-center gap-1.5" onSubmit={(e) => { e.preventDefault(); if (cond) onAdd(cond) }}>
      <select aria-label="Tag" value={tag} onChange={(e) => pickTag(e.target.value)} className={cn(field, "max-w-56")}>
        <optgroup label="Frames">{frames.map((x) => <option key={x.name} value={x.name}>{x.label}</option>)}</optgroup>
        <optgroup label="Boxes">{boxes.map((x) => <option key={x.name} value={x.name}>{x.label}</option>)}</optgroup>
      </select>
      <select aria-label="Operator" value={op} onChange={(e) => { setOp(e.target.value); setV1(""); setV2(""); setPicked([]) }} className={field}>
        {ops.map((x) => <option key={x} value={x}>{OP_LABEL[x]}</option>)}
      </select>
      {numeric ? (
        <>
          <input aria-label="Value" inputMode="decimal" value={v1} onChange={(e) => setV1(e.target.value)} placeholder={o.min != null ? String(toShown(o.min, o)) : ""} className={cn(field, "num w-20")} autoFocus />
          {op === "between" && <><span className="text-muted-foreground">and</span><input aria-label="Upper value" inputMode="decimal" value={v2} onChange={(e) => setV2(e.target.value)} placeholder={o.max != null ? String(toShown(o.max, o)) : ""} className={cn(field, "num w-20")} /></>}
          {unit && <span className="text-muted-foreground">{unit}</span>}
          {o.min != null && o.max != null && (
            <span className="num text-[11.5px] text-muted-foreground">
              range {toShown(o.min, o)}–{toShown(o.max, o)}
              {o.cuts?.length ? <> · terciles {o.cuts.slice(0, -1).map((c) => toShown(c.max, o)).join(" / ")}</> : null}
            </span>
          )}
        </>
      ) : op === "in" ? (
        <span className="flex max-w-[36rem] flex-wrap gap-1">
          {o.values.map((v) => {
            const on = picked.includes(v)
            return <button type="button" key={v} aria-pressed={on} onClick={() => setPicked(on ? picked.filter((p) => p !== v) : [...picked, v])}
              className={cn("rounded-[3px] px-1.5 py-0.5", on ? "bg-graphite-700 text-foreground" : "text-graphite-200 hover:bg-graphite-800")}>{v}</button>
          })}
        </span>
      ) : (
        <select aria-label="Value" value={v1} onChange={(e) => setV1(e.target.value)} className={cn(field, "max-w-64")}>
          <option value="">choose…</option>
          {o.values.map((v) => <option key={v} value={v}>{v}</option>)}
        </select>
      )}
      <button type="submit" disabled={!cond} className="h-7 rounded-[3px] bg-[var(--fluoro)] px-2.5 text-[12px] font-semibold text-graphite-950 disabled:opacity-40">Apply</button>
      <button type="button" onClick={onCancel} className="h-7 px-1.5 text-graphite-200 underline underline-offset-4">Cancel</button>
    </form>
  )
}
