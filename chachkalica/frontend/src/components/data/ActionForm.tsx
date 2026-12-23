import { useEffect, useMemo, useState } from "react"
import { useNavigate } from "react-router"
import { useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight } from "lucide-react"
import { api, submitClassicAction } from "@/lib/api"
import { consoleRouteForClassic, useNav } from "@/lib/nav"
import type { ActionResult } from "@/lib/types"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"

export type FormField = {
  name: string
  type: string
  label: string
  help: string
  required: boolean
  conditions: Record<string, string[]>
  attrs: Record<string, string>
  value?: string
  checked?: boolean
  multiple?: boolean
  options?: { value: string; label: string; selected: boolean; disabled?: boolean; group?: string | null }[]
}
export type ParsedForm = {
  title: string
  intro: string[]
  sections: { title: string | null; fields: FormField[] }[]
  hidden: [string, string][]
  submits: { name: string | null; value: string; label: string }[]
}
type Open = { resourceKey: string; action: string; ids: (string | number)[]; form: ParsedForm }
type Values = Record<string, string | string[] | boolean>

// One dialog for the whole app; any action anywhere can open it.
let setOpenExternal: ((o: Open | null) => void) | null = null
export function openActionForm(o: Open) {
  setOpenExternal?.(o)
}

function initialValues(form: ParsedForm): Values {
  const v: Values = {}
  for (const s of form.sections) for (const f of s.fields) {
    if (f.type === "select" && f.multiple) v[f.name] = (f.options ?? []).filter((o) => o.selected).map((o) => o.value)
    else if (f.type === "select") v[f.name] = (f.options ?? []).find((o) => o.selected)?.value ?? f.options?.[0]?.value ?? ""
    else if (f.type === "radio") v[f.name] = (f.options ?? []).find((o) => o.selected)?.value ?? ""
    else if (f.type === "checkboxes") v[f.name] = (f.options ?? []).filter((o) => o.selected).map((o) => o.value)
    else if (f.type === "checkbox") v[f.name] = !!f.checked
    else v[f.name] = f.value ?? ""
  }
  return v
}

/** A row tagged data-pipelines="a b" shows only while the pipeline field is a or b. */
function visible(f: FormField, values: Values, names: Set<string>) {
  for (const [key, allowed] of Object.entries(f.conditions)) {
    const ctrl = names.has(key) ? key : names.has(key.replace(/s$/, "")) ? key.replace(/s$/, "") : null
    if (!ctrl) continue
    const cur = values[ctrl]
    const curList = Array.isArray(cur) ? cur : [String(cur ?? "")]
    if (!curList.some((c) => allowed.includes(c))) return false
  }
  return true
}

export function ActionFormHost() {
  const [open, setOpen] = useState<Open | null>(null)
  const [values, setValues] = useState<Values>({})
  const [busy, setBusy] = useState(false)
  const navigate = useNavigate()
  const { data: areas } = useNav()
  const qc = useQueryClient()
  useEffect(() => {
    setOpenExternal = setOpen
    return () => { setOpenExternal = null }
  }, [])
  useEffect(() => { if (open) setValues(initialValues(open.form)) }, [open])
  const names = useMemo(() => new Set(open?.form.sections.flatMap((s) => s.fields.map((f) => f.name)) ?? []), [open])

  if (!open) return null
  const { form } = open
  const [app, model] = open.resourceKey.split(".")

  async function submit(button?: ParsedForm["submits"][number]) {
    if (!open) return
    const pairs: [string, string][] = [...form.hidden]
    for (const s of form.sections) for (const f of s.fields) {
      const v = values[f.name]
      if (f.type === "checkbox") { if (v) pairs.push([f.name, f.value ?? "on"]) }
      else if (Array.isArray(v)) v.forEach((x) => pairs.push([f.name, x]))
      else if (v !== undefined) pairs.push([f.name, String(v)])
    }
    if (button?.name) pairs.push([button.name, button.value])
    setBusy(true)
    try {
      const res = await api.post<ActionResult & { form?: ParsedForm }>(`/api/r/${app}/${model}/action`, { action: open.action, ids: open.ids, fields: pairs })
      for (const m of res.messages ?? []) {
        if (m.level === "error") toast.error(m.text)
        else if (m.level === "warning") toast.warning(m.text)
        else toast.success(m.text)
      }
      if (res.form) {
        setOpen({ ...open, form: res.form }) // next step, or the same step with its warning
        return
      }
      if (res.classic_form) {
        submitClassicAction(res.classic_form.url, open.action, open.ids)
        return
      }
      if (!res.messages?.length) toast.success("Done.")
      qc.invalidateQueries()
      setOpen(null)
      if (res.redirect) {
        const inApp = consoleRouteForClassic(res.redirect, areas)
        if (inApp) navigate(inApp)
        else window.location.href = res.redirect
      }
    } catch (e) {
      toast.error((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const set = (name: string, v: string | string[] | boolean) => setValues((cur) => ({ ...cur, [name]: v }))
  const submits = form.submits.length ? form.submits : [{ name: null, value: "", label: "Submit" }]

  return (
    <Dialog open onOpenChange={(o) => !o && !busy && setOpen(null)}>
      <DialogContent className="flex max-h-[88vh] flex-col gap-0 p-0 sm:max-w-2xl">
        <DialogHeader className="border-b border-graphite-800 px-6 pb-4 pt-5">
          <DialogTitle className="label text-[20px] font-bold leading-tight">{form.title || open.action.replace(/_/g, " ")}</DialogTitle>
          {form.intro.length > 0 && (
            <DialogDescription asChild>
              <div className="mt-1 flex flex-col gap-1.5 text-[13px] leading-relaxed text-graphite-200">
                {form.intro.slice(0, 3).map((p, i) => <p key={i} className={cn(i > 0 && "text-muted-foreground")}>{p}</p>)}
              </div>
            </DialogDescription>
          )}
        </DialogHeader>
        <form
          className="flex min-h-0 flex-1 flex-col"
          onSubmit={(e) => { e.preventDefault(); submit(submits[0]) }}
        >
          <div className="min-h-0 flex-1 overflow-y-auto px-6 py-4">
            {form.sections.map((s, si) => {
              const shown = s.fields.filter((f) => visible(f, values, names))
              if (!shown.length) return null
              return (
                <fieldset key={si} className={cn("flex flex-col gap-4", si > 0 && "mt-6 border-t border-graphite-800 pt-5")}>
                  {s.title && <legend className="label mb-1 text-[13px] font-bold uppercase tracking-[0.05em] text-graphite-200">{s.title}</legend>}
                  {shown.map((f) => <Field key={f.name} f={f} value={values[f.name]} onChange={(v) => set(f.name, v)} />)}
                </fieldset>
              )
            })}
            {form.sections.length === 0 && <p className="text-[13.5px] text-graphite-200">Nothing to fill in. Confirm to run it.</p>}
          </div>
          <div className="flex flex-wrap items-center gap-2 border-t border-graphite-800 px-6 py-3.5">
            <a href={`/admin/${app}/${model}/`} onClick={(e) => { e.preventDefault(); submitClassicAction(`/admin/${app}/${model}/`, open.action, open.ids) }}
              className="mr-auto inline-flex items-center gap-1 text-[12.5px] text-muted-foreground hover:text-foreground">
              Open the classic page <ArrowUpRight className="size-3" />
            </a>
            <Button type="button" variant="ghost" onClick={() => setOpen(null)} disabled={busy}>Cancel</Button>
            {submits.map((b, i) => (
              <Button key={i} type={i === 0 ? "submit" : "button"} variant={i === 0 ? (/delete|purge|remove|kill/i.test(open.action) ? "destructive" : "default") : "outline"} disabled={busy}
                onClick={i === 0 ? undefined : () => submit(b)}>
                {busy && i === 0 ? "Working…" : b.label}
              </Button>
            ))}
          </div>
        </form>
      </DialogContent>
    </Dialog>
  )
}

function Field({ f, value, onChange }: { f: FormField; value: Values[string]; onChange: (v: string | string[] | boolean) => void }) {
  const id = `af-${f.name}`
  const help = f.help && <p className="text-[12px] leading-relaxed text-muted-foreground">{f.help}</p>
  const label = (
    <label htmlFor={id} className="text-[13px] font-medium">
      {f.label}{f.required && <span className="text-state-err"> *</span>}
    </label>
  )

  if (f.type === "checkbox") {
    return (
      <div className="flex items-start gap-3">
        <Checkbox id={id} checked={!!value} onCheckedChange={(v) => onChange(!!v)} className="mt-0.5" />
        <div className="flex flex-col gap-1">{label}{help}</div>
      </div>
    )
  }
  if (f.type === "radio") {
    return (
      <div role="radiogroup" aria-labelledby={id} className="flex flex-col gap-1.5">
        <span id={id} className="text-[13px] font-medium">{f.label}</span>
        <div className="grid gap-1.5 sm:grid-cols-2">
          {f.options?.map((o) => (
            <button type="button" key={o.value} role="radio" aria-checked={value === o.value} onClick={() => onChange(o.value)}
              className={cn("rounded-md px-3 py-2.5 text-left text-[13px]", value === o.value ? "band font-medium" : "bg-graphite-850 hover:bg-graphite-800")}>
              {o.label || o.value}
            </button>
          ))}
        </div>
        {help}
      </div>
    )
  }
  if ((f.type === "select" && f.multiple) || f.type === "checkboxes") {
    return <MultiPick f={f} value={value} onChange={onChange} label={label} help={help} />
  }
  if (f.type === "select") {
    const groups = [...new Set((f.options ?? []).map((o) => o.group ?? ""))]
    return (
      <div className="flex flex-col gap-1.5">
        {label}
        <select id={id} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} required={f.required}
          className="h-9 rounded-md border border-graphite-700 bg-graphite-950 px-2.5 text-[13.5px] focus-visible:outline-2 focus-visible:outline-fluoro">
          {groups.map((g) => {
            const os = (f.options ?? []).filter((o) => (o.group ?? "") === g).map((o) => (
              <option key={o.value} value={o.value} disabled={o.disabled}>{o.label || "—"}</option>
            ))
            return g ? <optgroup key={g} label={g}>{os}</optgroup> : os
          })}
        </select>
        {help}
      </div>
    )
  }
  if (f.type === "textarea") {
    return (
      <div className="flex flex-col gap-1.5">
        {label}
        <textarea id={id} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} rows={Number(f.attrs.rows) || 4}
          className="num rounded-md border border-graphite-700 bg-graphite-950 px-2.5 py-2 text-[12.5px] focus-visible:outline-2 focus-visible:outline-fluoro" />
        {help}
      </div>
    )
  }
  if (f.type === "range") {
    return (
      <div className="flex flex-col gap-1.5">
        <div className="flex items-baseline">{label}<span className="num ml-auto text-[14px]">{String(value)}</span></div>
        <input id={id} type="range" min={f.attrs.min} max={f.attrs.max} step={f.attrs.step} value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)} className="h-1.5 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" />
        {help}
      </div>
    )
  }
  return (
    <div className="flex flex-col gap-1.5">
      {label}
      <Input id={id} type={["number", "email", "url", "date", "datetime-local", "password"].includes(f.type) ? f.type : "text"}
        value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} required={f.required}
        min={f.attrs.min} max={f.attrs.max} step={f.attrs.step} placeholder={f.attrs.placeholder}
        className={cn("h-9", (f.type === "number" || /path|dir|checkpoint/i.test(f.name)) && "num text-[12.5px]")} />
      {help}
    </div>
  )
}

function MultiPick({ f, value, onChange, label, help }: {
  f: FormField; value: Values[string]; onChange: (v: string[]) => void; label: React.ReactNode; help: React.ReactNode
}) {
  const cur = Array.isArray(value) ? value : []
  const [q, setQ] = useState("")
  const opts = (f.options ?? []).filter((o) => !q || o.label.toLowerCase().includes(q.toLowerCase()))
  return (
    <div className="flex flex-col gap-1.5">
    <div className="flex items-baseline gap-2">{label}<span className="num ml-auto text-[11.5px] text-muted-foreground">{cur.length} picked</span></div>
    {(f.options?.length ?? 0) > 8 && <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter…" className="h-8" aria-label={`Filter ${f.label}`} />}
    <div className="max-h-56 overflow-y-auto rounded-md border border-graphite-700 p-1">
      {opts.map((o) => {
      const on = cur.includes(o.value)
      return (
        <label key={o.value} className={cn("flex cursor-pointer items-center gap-2.5 rounded-sm px-2 py-1.5 text-[13px] hover:bg-graphite-850", on && "bg-graphite-850")}>
        <Checkbox checked={on} disabled={o.disabled} onCheckedChange={(v) => onChange(v ? [...cur, o.value] : cur.filter((x) => x !== o.value))} />
        <span className="truncate">{o.label}</span>
        </label>
      )
      })}
      {opts.length === 0 && <p className="px-2 py-1.5 text-[12.5px] text-muted-foreground">No match.</p>}
    </div>
    {help}
    </div>
  )
}
