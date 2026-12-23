// Native add / edit form for any admin model (`/:area/:resource/new`,
// `/:area/:resource/:pk/edit`). The shape comes from the ModelAdmin's own
// change form (console/changeform.py): fieldsets, widgets, choices, errors and
// inline formsets. Saving posts the same field names the classic form would,
// so validation and save hooks are the admin's.
import { useEffect, useMemo, useRef, useState } from "react"
import { Link, useNavigate, useParams, useSearchParams } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowUpRight, ChevronRight, Plus, Trash2, Undo2, X } from "lucide-react"
import { api, csrf, getSection } from "@/lib/api"
import { consoleRouteForClassic, resourceLabel, routes, useNav } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Checkbox } from "@/components/ui/checkbox"

// ── payload ──────────────────────────────────────────────────────────────────

type Rule =
  | { field: string; in: string[] }
  | { field: string; checked: boolean }
  | { self: "checked" }
  | { all: Rule[] }
  | { any: Rule[] }

type Option = { value: string; label: string; selected: boolean; disabled?: boolean; group?: string | null; data?: Record<string, string> }

export type FField = {
  name: string
  type: string
  label: string
  help: string
  required?: boolean
  errors: string[]
  attrs?: Record<string, string>
  disabled?: boolean
  value?: string | string[]
  checked?: boolean
  multiple?: boolean
  options?: Option[]
  truncated?: boolean
  parts?: { suffix: string; type: string; value: string }[]
  autocomplete?: { url: string; app_label: string; model_name: string; field_name: string }
  current?: string
  text?: string
  rule?: Rule
  option_filter?: { attr: string; field: string }
}
type Section = { title: string | null; description: string; collapsed?: boolean; rows: FField[][] }
type InlineRow = {
  prefix: string
  pk: string | null
  label: string | null
  sections: Section[]
  hidden: [string, string][]
  errors: string[]
  deleted: boolean
  can_delete: boolean
}
type Inline = {
  prefix: string
  title: string
  item: string
  tabular: boolean
  initial_forms: number
  min_num: number
  max_num: number
  can_add: boolean
  rows: InlineRow[]
  template: InlineRow | null
  errors: string[]
}
type FormPayload = {
  native: boolean
  classic: string
  title?: string
  add?: boolean
  can_save?: boolean
  key?: string
  pk?: string | null
  label?: string
  verbose_name?: string
  sections?: Section[]
  hidden?: [string, string][]
  errors?: string[]
  inlines?: Inline[]
  messages?: { level: string; text: string }[]
}
type Saved = { ok: true; pk: string; redirect?: string; messages: { level: string; text: string }[] }

// ── values ───────────────────────────────────────────────────────────────────

type Val = string | string[] | boolean | File[]
type Values = Record<string, Val>
type RowState = { uid: string; src: InlineRow; values: Values; deleted: boolean }
type InlineState = { meta: Inline; rows: RowState[] }

const fieldsOf = (sections: Section[]) => sections.flatMap((s) => s.rows.flat())

function initial(fields: FField[]): Values {
  const v: Values = {}
  for (const f of fields) {
    if (f.type === "readonly") continue
    const picked = (f.options ?? []).filter((o) => o.selected).map((o) => o.value)
    if (f.type === "checkbox") v[f.name] = !!f.checked
    else if (f.type === "checkboxes" || ((f.type === "select" || f.type === "autocomplete") && f.multiple)) v[f.name] = picked
    else if (f.type === "select") v[f.name] = picked[0] ?? f.options?.[0]?.value ?? ""
    else if (f.type === "radio" || f.type === "autocomplete") v[f.name] = picked[0] ?? ""
    else if (f.type === "split") for (const p of f.parts ?? []) v[f.name + p.suffix] = p.value
    else if (f.type === "file") v[f.name] = []
    else v[f.name] = typeof f.value === "string" ? f.value : ""
  }
  return v
}

function truthy(v: Val | undefined) {
  if (Array.isArray(v)) return v.length > 0
  return v === true || (typeof v === "string" && v !== "" && v !== "False")
}

function holds(rule: Rule, values: Values, self: string): boolean {
  if ("all" in rule) return rule.all.every((r) => holds(r, values, self))
  if ("any" in rule) return rule.any.some((r) => holds(r, values, self))
  if ("self" in rule) return truthy(values[self])
  if ("checked" in rule) return truthy(values[rule.field]) === rule.checked
  const cur = values[rule.field]
  const list = Array.isArray(cur) ? cur.map(String) : [String(cur ?? "")]
  return list.some((c) => rule.in.includes(c))
}

const shown = (f: FField, values: Values) => f.errors.length > 0 || !f.rule || holds(f.rule, values, f.name)

function optionShown(o: Option, f: FField, values: Values) {
  if (!f.option_filter) return true
  const tag = o.data?.[f.option_filter.attr]
  return !tag || tag === String(values[f.option_filter.field] ?? "")
}

/** A select whose options depend on another field falls back to its first visible option. */
function settle(values: Values, fields: FField[]): Values {
  let out = values
  for (const f of fields) {
    if (!f.option_filter || f.multiple) continue
    const cur = String(out[f.name] ?? "")
    const opts = f.options ?? []
    const curOpt = opts.find((o) => o.value === cur)
    if (curOpt && !optionShown(curOpt, f, out)) {
      const first = opts.find((o) => optionShown(o, f, out))
      if (first) out = { ...out, [f.name]: first.value }
    }
  }
  return out
}

let uidSeq = 0
const uid = () => `r${++uidSeq}`

function fromPayload(p: FormPayload) {
  const main = initial(fieldsOf(p.sections ?? []))
  const inlines: InlineState[] = (p.inlines ?? []).map((inl) => ({
    meta: inl,
    rows: inl.rows.map((r) => ({ uid: uid(), src: r, values: initial(fieldsOf(r.sections)), deleted: r.deleted })),
  }))
  return { main, inlines }
}

function append(fd: FormData, prefix: string, fields: FField[], values: Values) {
  for (const f of fields) {
    if (f.type === "readonly" || f.disabled) continue
    const name = prefix + f.name
    if (f.type === "split") {
      for (const p of f.parts ?? []) fd.append(name + p.suffix, String(values[f.name + p.suffix] ?? ""))
      continue
    }
    const v = values[f.name]
    if (f.type === "checkbox") { if (v) fd.append(name, "on") }
    else if (f.type === "file") (v as File[] | undefined)?.forEach((file) => fd.append(name, file))
    else if (Array.isArray(v)) (v as string[]).forEach((x) => fd.append(name, x))
    else if (v !== undefined) fd.append(name, String(v))
  }
}

// ── page ─────────────────────────────────────────────────────────────────────

export function ResourceFormPage() {
  const { area = "", resource = "", pk } = useParams()
  const [app, model] = resource.split(".")
  const [search] = useSearchParams()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const { data: areas } = useNav()
  const url = pk ? `/api/forms/${app}/${model}/${encodeURIComponent(pk)}` : `/api/forms/${app}/${model}/add`
  const query = search.toString()
  const { data, error, isLoading } = useQuery({
    queryKey: ["form", resource, pk ?? "+", query],
    queryFn: () => api.get<FormPayload>(`${url}${query ? `?${query}` : ""}`),
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  })

  const [form, setForm] = useState<FormPayload | null>(null)
  const [main, setMain] = useState<Values>({})
  const [inlines, setInlines] = useState<InlineState[]>([])
  const [busy, setBusy] = useState(false)
  const files = useRef<Values>({})

  function load(p: FormPayload) {
    const s = fromPayload(p)
    // Picked files can't come back from the server: keep them across a failed save.
    setMain({ ...s.main, ...files.current })
    setInlines(s.inlines)
    setForm(p)
  }
  useEffect(() => { if (data?.native) load(data) }, [data])
  useEffect(() => {
    if (data && !data.native) window.location.replace(data.classic)
  }, [data])

  const mainFields = useMemo(() => fieldsOf(form?.sections ?? []), [form])
  // What the main form's rules see: its own values, plus "<inline prefix>:<field>"
  // = that field over the inline's live rows (e.g. "models:arch").
  const mainView = useMemo(() => {
    const v: Values = { ...main }
    for (const inl of inlines) {
      const live = inl.rows.filter((r) => !r.deleted)
      for (const name of new Set(live.flatMap((r) => Object.keys(r.values)))) {
        v[`${inl.meta.prefix}:${name}`] = live.map((r) => String(r.values[name] ?? ""))
      }
    }
    return v
  }, [main, inlines])
  const areaLabel = areas?.find((a) => a.slug === area)?.label ?? ""
  const listLabel = resourceLabel(areas, resource) ?? model
  const errorCount = useMemo(() => {
    if (!form) return 0
    let n = (form.errors?.length ?? 0) + mainFields.filter((f) => f.errors.length).length
    for (const inl of form.inlines ?? []) {
      n += inl.errors.length
      for (const r of inl.rows) n += r.errors.length + fieldsOf(r.sections).filter((f) => f.errors.length).length
    }
    return n
  }, [form, mainFields])

  if (error) return <ErrorPanel message={(error as Error).message} />
  if (isLoading || !data || (data.native && !form)) return <TableSkeleton />
  if (!data.native || !form) {
    return <p className="text-[13.5px] text-muted-foreground">This form is a hand-built page. Opening the classic one…</p>
  }

  function setMainValue(name: string, v: Val) {
    if (Array.isArray(v) && v.length && v[0] instanceof File) files.current[name] = v
    setMain((cur) => settle({ ...cur, [name]: v }, mainFields))
  }
  function setRowValue(ii: number, ruid: string, name: string, v: Val) {
    setInlines((cur) => cur.map((inl, i) => i !== ii ? inl : {
      ...inl,
      rows: inl.rows.map((r) => r.uid !== ruid ? r : { ...r, values: settle({ ...r.values, [name]: v }, fieldsOf(r.src.sections)) }),
    }))
  }
  function addRow(ii: number) {
    setInlines((cur) => cur.map((inl, i) => {
      if (i !== ii || !inl.meta.template) return inl
      const t = inl.meta.template
      return { ...inl, rows: [...inl.rows, { uid: uid(), src: t, values: initial(fieldsOf(t.sections)), deleted: false }] }
    }))
  }
  function removeRow(ii: number, row: RowState) {
    setInlines((cur) => cur.map((inl, i) => i !== ii ? inl : {
      ...inl,
      // A saved row is marked for deletion; a new one simply goes.
      rows: row.src.pk ? inl.rows.map((r) => r.uid === row.uid ? { ...r, deleted: !r.deleted } : r) : inl.rows.filter((r) => r.uid !== row.uid),
    }))
  }

  async function save() {
    if (!form) return
    const fd = new FormData()
    for (const [k, v] of form.hidden ?? []) fd.append(k, v)
    append(fd, "", mainFields, main)
    for (const inl of inlines) {
      const p = inl.meta.prefix
      // Saved rows keep their positions (they are the formset's initial forms); new ones follow.
      const ordered = [...inl.rows.filter((r) => r.src.pk), ...inl.rows.filter((r) => !r.src.pk)]
      fd.append(`${p}-TOTAL_FORMS`, String(ordered.length))
      fd.append(`${p}-INITIAL_FORMS`, String(inl.meta.initial_forms))
      fd.append(`${p}-MIN_NUM_FORMS`, String(inl.meta.min_num))
      fd.append(`${p}-MAX_NUM_FORMS`, String(inl.meta.max_num))
      ordered.forEach((r, i) => {
        const rp = `${p}-${i}-`
        for (const [k, v] of r.src.hidden) fd.append(rp + k, v)
        append(fd, rp, fieldsOf(r.src.sections), r.values)
        if (r.deleted) fd.append(`${rp}DELETE`, "on")
      })
    }
    setBusy(true)
    try {
      const section = getSection()
      const res = await fetch(`${url}${query ? `?${query}` : ""}`, {
        method: "POST",
        body: fd,
        credentials: "same-origin",
        headers: { Accept: "application/json", "X-CSRFToken": csrf(), ...(section ? { "X-Section": section } : {}) },
      })
      const body = await res.json().catch(() => null) as (Saved | FormPayload | { error: string } | null)
      if (!res.ok || !body) throw new Error((body as { error?: string } | null)?.error ?? `The server answered ${res.status}.`)
      if ("ok" in body && body.ok) {
        for (const m of body.messages) (m.level === "error" ? toast.error : m.level === "warning" ? toast.warning : toast.success)(m.text)
        if (!body.messages.length) toast.success(pk ? "Saved." : `Created ${form.verbose_name}.`)
        files.current = {}
        qc.invalidateQueries()
        if (body.redirect) {
          const inApp = consoleRouteForClassic(body.redirect, areas)
          if (inApp) navigate(inApp)
          else window.location.href = body.redirect
          return
        }
        navigate(routes.detail(area, resource, body.pk))
        return
      }
      const again = body as FormPayload
      for (const m of again.messages ?? []) (m.level === "error" ? toast.error : toast.info)(m.text)
      load(again)
      toast.error("Not saved. Fix the marked fields.")
      requestAnimationFrame(() => document.querySelector("[data-invalid]")?.scrollIntoView({ block: "center", behavior: "smooth" }))
    } catch (e) {
      toast.error((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const cancelTo = pk ? routes.detail(area, resource, pk) : routes.list(area, resource)
  const title = pk ? `Edit ${form.label || form.verbose_name}` : `New ${form.verbose_name}`
  const readOnly = !form.can_save

  return (
    <>
      <PageHeader
        title={<span className="first-letter:uppercase">{title}</span>}
        crumbs={[
          { label: areaLabel, to: `/${area}` },
          { label: listLabel, to: routes.list(area, resource) },
          ...(pk ? [{ label: form.label || `#${pk}`, to: routes.detail(area, resource, pk) }] : []),
        ]}
        actions={
          <Button variant="ghost" size="sm" asChild>
            <a href={form.classic}>Classic form <ArrowUpRight className="size-3.5" /></a>
          </Button>
        }
      />
      <form
        className="flex flex-col gap-8 pb-24"
        onSubmit={(e) => { e.preventDefault(); if (!readOnly) save() }}
        noValidate
      >
        {(form.errors?.length ?? 0) > 0 && <ErrorList errors={form.errors!} />}

        {form.sections?.map((s, i) => (
          <FormSection key={i} section={s} values={mainView} add={!pk} onChange={setMainValue} idPrefix="f" />
        ))}

        {inlines.map((inl, ii) => (
          <section key={inl.meta.prefix} aria-label={inl.meta.title} className="flex flex-col gap-3">
            <h2 className="label flex items-baseline gap-2 text-[15px] font-bold uppercase tracking-[0.04em] text-graphite-200">
              <span className="first-letter:uppercase">{inl.meta.title}</span>
              <span className="num text-muted-foreground">{inl.rows.filter((r) => !r.deleted).length}</span>
            </h2>
            {inl.meta.errors.length > 0 && <ErrorList errors={inl.meta.errors} />}
            {inl.rows.length === 0 && <p className="text-[13px] text-muted-foreground">None yet.</p>}
            {inl.rows.map((r, ri) => (
              <div key={r.uid}
                className={cn("rounded-md border bg-graphite-900/40", r.deleted ? "border-state-err/40 opacity-60" : "border-graphite-800",
                  (r.src.errors.length > 0 || fieldsOf(r.src.sections).some((f) => f.errors.length)) && "border-state-err/60")}>
                <div className="flex items-center gap-2 border-b border-graphite-800 px-4 py-2">
                  <span className="text-[13px] font-medium first-letter:uppercase">
                    {r.src.label ?? `${inl.meta.item} ${ri + 1}`}
                    {!r.src.pk && <span className="ml-2 text-[11.5px] font-normal text-muted-foreground">new</span>}
                    {r.deleted && <span className="ml-2 text-[11.5px] font-normal text-state-err">deleted on save</span>}
                  </span>
                  {(r.src.can_delete || !r.src.pk) && !readOnly && (
                    <Button type="button" variant="ghost" size="sm" className="ml-auto h-7 px-2 text-muted-foreground"
                      onClick={() => removeRow(ii, r)} aria-label={r.deleted ? "Keep this row" : "Remove this row"}>
                      {r.deleted ? <><Undo2 className="size-3.5" /> Keep</> : r.src.pk ? <><Trash2 className="size-3.5" /> Delete</> : <><X className="size-3.5" /> Remove</>}
                    </Button>
                  )}
                </div>
                {!r.deleted && (
                  <div className="flex flex-col gap-4 px-4 py-3">
                    {r.src.errors.length > 0 && <ErrorList errors={r.src.errors} />}
                    {r.src.sections.map((s, si) => (
                      <FormSection key={si} section={s} values={r.values} add={!r.src.pk} dense
                        onChange={(name, v) => setRowValue(ii, r.uid, name, v)} idPrefix={r.uid} />
                    ))}
                  </div>
                )}
              </div>
            ))}
            {inl.meta.can_add && inl.meta.template && !readOnly && inl.rows.length < inl.meta.max_num && (
              <div>
                <Button type="button" variant="outline" size="sm" onClick={() => addRow(ii)}>
                  <Plus className="size-3.5" /> Add {inl.meta.item}
                </Button>
              </div>
            )}
          </section>
        ))}

        <div className="sticky bottom-0 z-10 -mx-4 flex flex-wrap items-center gap-3 border-t border-graphite-800 bg-background/95 px-4 py-3 backdrop-blur">
          {errorCount > 0 && <span className="text-[13px] text-state-err">{errorCount} {errorCount === 1 ? "problem" : "problems"} to fix</span>}
          <span className="ml-auto" />
          <Button type="button" variant="ghost" asChild><Link to={cancelTo}>Cancel</Link></Button>
          {!readOnly && <Button type="submit" disabled={busy}>{busy ? "Saving…" : pk ? "Save" : `Create ${form.verbose_name}`}</Button>}
        </div>
      </form>
    </>
  )
}

/** Help text stays two lines tall so the columns line up; a click shows the rest. */
function Help({ text }: { text: string }) {
  const [full, setFull] = useState(false)
  const long = text.length > 110
  if (!long) return <p className="text-[12px] leading-relaxed text-muted-foreground">{text}</p>
  return (
    <button type="button" onClick={() => setFull(!full)} aria-expanded={full} title={full ? undefined : text}
      className={cn("text-left text-[12px] leading-relaxed text-muted-foreground hover:text-graphite-200", !full && "line-clamp-2")}>
      {text}
    </button>
  )
}

function ErrorList({ errors }: { errors: string[] }) {
  return (
    <div data-invalid className="rounded-md border border-state-err/50 bg-state-err/10 px-4 py-2.5 text-[13px] text-state-err" role="alert">
      {errors.map((e, i) => <p key={i}>{e}</p>)}
    </div>
  )
}

function FormSection({ section, values, onChange, add, dense, idPrefix }: {
  section: Section; values: Values; onChange: (name: string, v: Val) => void; add: boolean; dense?: boolean; idPrefix: string
}) {
  // A new row has nothing to show in its read-only fields yet.
  const rows = section.rows
    .map((row) => row.filter((f) => shown(f, values) && !(add && f.type === "readonly")))
    .filter((row) => row.length)
  const [open, setOpen] = useState(!section.collapsed || section.rows.flat().some((f) => f.errors.length))
  if (!rows.length) return null
  const body = (
    <div className={cn("grid gap-x-6 gap-y-5", dense ? "grid-cols-[repeat(auto-fill,minmax(13rem,1fr))]" : "grid-cols-[repeat(auto-fill,minmax(17rem,1fr))]")}>
      {rows.map((row, i) => (
        <div key={i} className="contents">
          {row.map((f) => (
            <div key={f.name} className={cn((WIDE.has(f.type) || f.multiple) && "col-span-full max-w-3xl")}>
              <FieldView f={f} values={values} onChange={onChange} id={`${idPrefix}-${f.name}`} />
            </div>
          ))}
        </div>
      ))}
    </div>
  )
  if (!section.title) return dense ? body : <section className="flex flex-col gap-4">{body}</section>
  return (
    <section aria-label={section.title} className="flex flex-col gap-3">
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}
        className={cn("label flex items-center gap-1.5 text-left font-bold uppercase tracking-[0.04em] text-graphite-200", dense ? "text-[12px]" : "text-[15px]")}>
        <ChevronRight className={cn("size-4 transition-transform", open && "rotate-90")} aria-hidden />
        {section.title}
      </button>
      {open && (
        <div className={cn("flex flex-col gap-4", !dense && "border-t border-graphite-800 pt-4")}>
          {section.description && <p className="max-w-3xl text-[12.5px] leading-relaxed text-muted-foreground">{section.description}</p>}
          {body}
        </div>
      )}
    </section>
  )
}

// These need the full width of the form; everything else flows into columns.
const WIDE = new Set(["textarea", "autocomplete", "checkboxes", "radio", "file"])

const inputCls = "h-9 w-full rounded-md border border-graphite-700 bg-graphite-950 px-2.5 text-[13.5px] focus-visible:outline-2 focus-visible:outline-fluoro disabled:opacity-60"

function FieldView({ f, values, onChange, id }: { f: FField; values: Values; onChange: (name: string, v: Val) => void; id: string }) {
  const v = values[f.name]
  const set = (x: Val) => onChange(f.name, x)
  const invalid = f.errors.length > 0
  const label = (
    <label htmlFor={id} className="text-[13px] font-medium first-letter:uppercase">
      {f.label}{f.required && f.type !== "checkbox" && <span className="text-state-err"> *</span>}
    </label>
  )
  const foot = (
    <>
      {f.errors.map((e, i) => <p key={i} className="text-[12.5px] text-state-err">{e}</p>)}
      {f.help && <Help text={f.help} />}
    </>
  )
  const wrap = (control: React.ReactNode, top = label) => (
    <div className="flex flex-col gap-1.5" data-invalid={invalid || undefined}>{top}{control}{foot}</div>
  )

  if (f.type === "readonly") {
    return wrap(<p className="min-h-9 break-words py-2 text-[13.5px] text-graphite-200">{f.text || "—"}</p>, <span className="text-[13px] text-muted-foreground first-letter:uppercase">{f.label}</span>)
  }
  if (f.type === "checkbox") {
    return (
      <div className="flex items-start gap-3 py-1" data-invalid={invalid || undefined}>
        <Checkbox id={id} checked={!!v} disabled={f.disabled} onCheckedChange={(x) => set(!!x)} className="mt-0.5" aria-invalid={invalid} />
        <div className="flex flex-col gap-1">{label}{foot}</div>
      </div>
    )
  }
  if (f.type === "radio") {
    return wrap(
      <div role="radiogroup" aria-labelledby={id} className="grid gap-1.5 sm:grid-cols-2">
        {f.options?.map((o) => (
          <button type="button" key={o.value} role="radio" aria-checked={v === o.value} onClick={() => set(o.value)} disabled={f.disabled}
            className={cn("rounded-md px-3 py-2 text-left text-[13px]", v === o.value ? "band font-medium" : "bg-graphite-850 hover:bg-graphite-800")}>
            {o.label || o.value}
          </button>
        ))}
      </div>,
      <span id={id} className="text-[13px] font-medium first-letter:uppercase">{f.label}</span>,
    )
  }
  if (f.type === "checkboxes" || (f.type === "select" && f.multiple)) {
    return wrap(<MultiPick f={f} value={Array.isArray(v) ? v as string[] : []} onChange={set} />)
  }
  if (f.type === "select") {
    const opts = (f.options ?? []).filter((o) => optionShown(o, f, values))
    const groups = [...new Set(opts.map((o) => o.group ?? ""))]
    return wrap(
      <>
        <select id={id} value={String(v ?? "")} onChange={(e) => set(e.target.value)} disabled={f.disabled} aria-invalid={invalid}
          className={cn(inputCls, invalid && "border-state-err")}>
          {groups.map((g) => {
            const os = opts.filter((o) => (o.group ?? "") === g).map((o) => (
              <option key={o.value} value={o.value} disabled={o.disabled}>{o.label || "—"}</option>
            ))
            return g ? <optgroup key={g} label={g}>{os}</optgroup> : os
          })}
        </select>
        {f.truncated && <p className="text-[12px] text-state-warn">Only the first {f.options?.length} choices are listed. Use the classic form for the rest.</p>}
      </>,
    )
  }
  if (f.type === "autocomplete") {
    return wrap(<Autocomplete f={f} id={id} value={v} onChange={set} />)
  }
  if (f.type === "textarea") {
    const json = /^\s*[[{]/.test(String(v ?? ""))
    return wrap(
      <textarea id={id} value={String(v ?? "")} onChange={(e) => set(e.target.value)} disabled={f.disabled} aria-invalid={invalid}
        rows={Math.min(14, Math.max(Number(f.attrs?.rows) || 3, String(v ?? "").split("\n").length + 1))}
        className={cn("w-full rounded-md border border-graphite-700 bg-graphite-950 px-2.5 py-2 text-[13px] focus-visible:outline-2 focus-visible:outline-fluoro",
          json && "num text-[12.5px]", invalid && "border-state-err")} />,
    )
  }
  if (f.type === "split") {
    return wrap(
      <div className="flex gap-2">
        {f.parts?.map((p) => (
          <Input key={p.suffix} id={p.suffix === "_0" ? id : undefined} type={p.type === "date" || p.type === "time" ? p.type : "text"}
            value={String(values[f.name + p.suffix] ?? "")} onChange={(e) => onChange(f.name + p.suffix, e.target.value)}
            className="num h-9 max-w-48 text-[12.5px]" aria-label={`${f.label} ${p.suffix === "_0" ? "date" : "time"}`} />
        ))}
      </div>,
    )
  }
  if (f.type === "file") {
    const picked = (Array.isArray(v) ? v : []) as File[]
    return wrap(
      <div className="flex flex-col gap-1">
        {f.current && <p className="text-[12.5px] text-muted-foreground">Now: <span className="num">{f.current}</span></p>}
        <input id={id} type="file" multiple={f.multiple} onChange={(e) => set(Array.from(e.target.files ?? []))}
          className="text-[13px] file:mr-3 file:rounded-md file:border-0 file:bg-graphite-800 file:px-3 file:py-1.5 file:text-[13px] file:text-foreground hover:file:bg-graphite-700" />
        {picked.length > 0 && <p className="num text-[12px] text-muted-foreground">{picked.map((x) => `${x.name} (${(x.size / 1e6).toFixed(1)} MB)`).join(", ")}</p>}
      </div>,
    )
  }
  const type = ["number", "email", "url", "date", "datetime-local", "time", "password"].includes(f.type) ? f.type : "text"
  const mono = type === "number" || /path|dir|checkpoint|url|root|weights/i.test(f.name)
  return wrap(
    <Input id={id} type={type} value={String(v ?? "")} onChange={(e) => set(e.target.value)} disabled={f.disabled} aria-invalid={invalid}
      min={f.attrs?.min} max={f.attrs?.max} step={f.attrs?.step ?? (type === "number" ? "any" : undefined)} placeholder={f.attrs?.placeholder}
      maxLength={f.attrs?.maxlength ? Number(f.attrs.maxlength) : undefined}
      className={cn("h-9", mono && "num text-[12.5px]", invalid && "border-state-err")} />,
  )
}

function MultiPick({ f, value, onChange }: { f: FField; value: string[]; onChange: (v: string[]) => void }) {
  const [q, setQ] = useState("")
  const opts = (f.options ?? []).filter((o) => !q || o.label.toLowerCase().includes(q.toLowerCase()))
  return (
    <div className="flex max-w-2xl flex-col gap-1.5">
      {(f.options?.length ?? 0) > 8 && (
        <div className="flex items-center gap-2">
          <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter…" className="h-8" aria-label={`Filter ${f.label}`} />
          <span className="num shrink-0 text-[11.5px] text-muted-foreground">{value.length} picked</span>
        </div>
      )}
      <div className="max-h-56 overflow-y-auto rounded-md border border-graphite-700 p-1">
        {opts.map((o) => {
          const on = value.includes(o.value)
          return (
            <label key={o.value} className={cn("flex cursor-pointer items-center gap-2.5 rounded-sm px-2 py-1.5 text-[13px] hover:bg-graphite-850", on && "bg-graphite-850")}>
              <Checkbox checked={on} disabled={o.disabled || f.disabled} onCheckedChange={(x) => onChange(x ? [...value, o.value] : value.filter((y) => y !== o.value))} />
              <span className="truncate">{o.label}</span>
            </label>
          )
        })}
        {opts.length === 0 && <p className="px-2 py-1.5 text-[12.5px] text-muted-foreground">{f.options?.length ? "No match." : "Nothing to pick."}</p>}
      </div>
    </div>
  )
}

/** Search-as-you-type over the admin's own autocomplete endpoint (same rules as the classic select2). */
function Autocomplete({ f, id, value, onChange }: { f: FField; id: string; value: Val | undefined; onChange: (v: Val) => void }) {
  const ac = f.autocomplete!
  const picked = f.multiple ? (Array.isArray(value) ? value as string[] : []) : (value ? [String(value)] : [])
  const [labels, setLabels] = useState<Record<string, string>>(() => Object.fromEntries((f.options ?? []).map((o) => [o.value, o.label])))
  const [term, setTerm] = useState("")
  const [open, setOpen] = useState(false)
  const [results, setResults] = useState<{ id: string; text: string }[]>([])
  const [loading, setLoading] = useState(false)
  const [active, setActive] = useState(0)
  const box = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const ctl = new AbortController()
    const t = setTimeout(async () => {
      setLoading(true)
      try {
        const qs = new URLSearchParams({ term, app_label: ac.app_label, model_name: ac.model_name, field_name: ac.field_name })
        const res = await fetch(`${ac.url}?${qs}`, { credentials: "same-origin", signal: ctl.signal })
        const body = await res.json() as { results: { id: string | number; text: string }[] }
        setResults(body.results.map((r) => ({ id: String(r.id), text: r.text })))
        setActive(0)
      } catch { /* aborted or offline: keep the last list */ } finally { setLoading(false) }
    }, 180)
    return () => { clearTimeout(t); ctl.abort() }
  }, [term, open, ac.url, ac.app_label, ac.model_name, ac.field_name])

  useEffect(() => {
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false) }
    document.addEventListener("mousedown", close)
    return () => document.removeEventListener("mousedown", close)
  }, [])

  function pick(r: { id: string; text: string }) {
    setLabels((cur) => ({ ...cur, [r.id]: r.text }))
    if (f.multiple) onChange(picked.includes(r.id) ? picked : [...picked, r.id])
    else { onChange(r.id); setOpen(false) }
    setTerm("")
  }
  const unpick = (idv: string) => onChange(f.multiple ? picked.filter((x) => x !== idv) : "")

  return (
    <div ref={box} className="relative max-w-2xl">
      <div className={cn("flex min-h-9 flex-wrap items-center gap-1.5 rounded-md border border-graphite-700 bg-graphite-950 px-1.5 py-1 focus-within:outline-2 focus-within:outline-fluoro",
        f.errors.length && "border-state-err")}>
        {picked.map((p) => (
          <span key={p} className="inline-flex max-w-full items-center gap-1 rounded-sm bg-graphite-800 py-0.5 pl-2 pr-1 text-[13px]">
            <span className="truncate">{labels[p] ?? `#${p}`}</span>
            {!f.disabled && (
              <button type="button" onClick={() => unpick(p)} className="rounded-sm p-0.5 text-muted-foreground hover:bg-graphite-700 hover:text-foreground" aria-label={`Remove ${labels[p] ?? p}`}>
                <X className="size-3" />
              </button>
            )}
          </span>
        ))}
        {(f.multiple || !picked.length) && !f.disabled && (
          <input id={id} value={term} placeholder={picked.length ? "" : "Search…"} autoComplete="off"
            role="combobox" aria-expanded={open} aria-controls={`${id}-list`}
            onFocus={() => setOpen(true)} onChange={(e) => { setTerm(e.target.value); setOpen(true) }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") { e.preventDefault(); setActive((a) => Math.min(a + 1, results.length - 1)) }
              else if (e.key === "ArrowUp") { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)) }
              else if (e.key === "Enter" && open && results[active]) { e.preventDefault(); pick(results[active]) }
              else if (e.key === "Escape") setOpen(false)
              else if (e.key === "Backspace" && !term && picked.length) unpick(picked[picked.length - 1])
            }}
            className="h-7 min-w-32 flex-1 bg-transparent px-1 text-[13.5px] outline-none" />
        )}
        {!f.multiple && picked.length > 0 && !f.disabled && (
          <button type="button" onClick={() => { unpick(picked[0]); setOpen(true) }} className="ml-auto px-1.5 text-[12px] text-muted-foreground hover:text-foreground">Change</button>
        )}
      </div>
      {open && (
        <ul id={`${id}-list`} role="listbox" className="absolute left-0 right-0 top-full z-30 mt-1 max-h-64 overflow-y-auto rounded-md border border-graphite-700 bg-graphite-900 p-1 shadow-lg">
          {results.map((r, i) => (
            <li key={r.id} role="option" aria-selected={i === active}
              onMouseDown={(e) => { e.preventDefault(); pick(r) }} onMouseEnter={() => setActive(i)}
              className={cn("cursor-pointer truncate rounded-sm px-2 py-1.5 text-[13px]", i === active && "bg-graphite-800", picked.includes(r.id) && "text-muted-foreground")}>
              {r.text}
            </li>
          ))}
          {!results.length && <li className="px-2 py-1.5 text-[12.5px] text-muted-foreground">{loading ? "Searching…" : "No match."}</li>}
        </ul>
      )}
    </div>
  )
}
