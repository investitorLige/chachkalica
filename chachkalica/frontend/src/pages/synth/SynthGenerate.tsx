import { useEffect, useMemo, useRef, useState } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { Eye, Plus, Sparkles, Square, X } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { toastMessages } from "../reports/rpApi"
import { Note, PANEL } from "../reports/rpUi"
import { AREA, FIELD, Field, FormSection, NodePicker, NumberField, TextField } from "./launchUi"
import { PreviewImages } from "./PreviewImages"
import type { GenerateContext, Generator, JobDetail, Preview, PromptSpec } from "./synthApi"

const LIST = "/synthetic/synthgen.generationjob"
type Attr = { name: string; values: string }

const toRows = (a: Record<string, string[]>): Attr[] => Object.entries(a).map(([name, v]) => ({ name, values: v.join("\n") }))
const toAttrs = (rows: Attr[]) => Object.fromEntries(rows.filter((r) => r.name.trim()).map((r) => [r.name.trim(), r.values.split("\n").map((v) => v.trim()).filter(Boolean)]))
const slug = (s: string) => s.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 60) || "run"

/**
 * Launch a generation on the generation box: the run's identity, the generator
 * settings, and a prompt template whose {slots} are filled from attribute value
 * lists. Chackalica expands the template into one prompt per image (shown live on
 * the right) and the engineer's script on the box renders exactly those. The set
 * arrives unscored; scoring is its own step (Synthetic → Score).
 */
export function SynthGenerate() {
  const [params] = useSearchParams()
  const fromJob = params.get("from_job")
  const q = useQuery({
    queryKey: ["synth-launch", "generate", fromJob],
    queryFn: () => api.get<GenerateContext>(`/api/synth/launch?kind=generate${fromJob ? `&from_job=${fromJob}` : ""}`),
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return <GenerateForm ctx={q.data} key={fromJob ?? "new"} />
}

function GenerateForm({ ctx }: { ctx: GenerateContext }) {
  const navigate = useNavigate()
  const d = ctx.defaults
  const [node, setNode] = useState<number | null>(d.node)
  const [title, setTitle] = useState(d.run.title)
  const [folder, setFolder] = useState("")
  const [folderEdited, setFolderEdited] = useState(false)
  const [scenario, setScenario] = useState(d.run.scenario)
  const [round, setRound] = useState<number | null>(d.run.round)
  const [tags, setTags] = useState(d.run.tags.join(", "))
  const [parent, setParent] = useState(d.run.parent)
  const [summary, setSummary] = useState(d.run.summary)
  const [gen, setGen] = useState<Generator>(d.generator)
  const [template, setTemplate] = useState(d.prompt.template)
  const [negative, setNegative] = useState(d.prompt.negative)
  const [rows, setRows] = useState<Attr[]>(toRows(d.prompt.attributes))
  const [mode, setMode] = useState<PromptSpec["mode"]>(d.prompt.mode)
  const [repeats, setRepeats] = useState<number | null>(d.prompt.repeats ?? 1)
  const [count, setCount] = useState<number | null>(d.prompt.count ?? 100)
  const [seedMode, setSeedMode] = useState<PromptSpec["seed_mode"]>(d.prompt.seed_mode ?? "increment")
  const [shuffle, setShuffle] = useState(!!d.prompt.shuffle)
  const [extra, setExtra] = useState(Object.keys(d.extra).length ? JSON.stringify(d.extra, null, 2) : "")
  const templateRef = useRef<HTMLTextAreaElement>(null)

  const autoFolder = `${ctx.today}_${slug(title)}`
  const effectiveFolder = folderEdited ? folder : autoFolder
  const set = <K extends keyof Generator>(k: K) => (v: Generator[K]) => setGen((g) => ({ ...g, [k]: v }))

  const prompt = useMemo(() => ({
    template, negative, attributes: toAttrs(rows), mode, repeats: repeats ?? 1, count: count ?? 1, seed_mode: seedMode, shuffle,
  }), [template, negative, rows, mode, repeats, count, seedMode, shuffle])

  // The expansion, from the server (the same code that builds the job), debounced.
  const [preview, setPreview] = useState<Preview | null>(null)
  const [previewErr, setPreviewErr] = useState<string | null>(null)
  useEffect(() => {
    const t = setTimeout(() => {
      api.post<Preview>("/api/synth/launch/preview", { prompt, generator: gen })
        .then((p) => { setPreview(p); setPreviewErr(null) })
        .catch((e: Error) => setPreviewErr(e.message))
    }, 300)
    return () => clearTimeout(t)
  }, [prompt, gen])

  const extraErr = useMemo(() => {
    if (!extra.trim()) return null
    try { const v = JSON.parse(extra); return v && typeof v === "object" && !Array.isArray(v) ? null : "must be a JSON object" } catch (e) { return (e as Error).message }
  }, [extra])

  const body = () => ({
    kind: "generate", node, folder: effectiveFolder,
    run: { title, summary, scenario, round, tags: tags.split(",").map((t) => t.trim()).filter(Boolean), parent },
    generator: gen, prompt, extra: extra.trim() ? JSON.parse(extra) : {},
  })
  const launch = useMutation({
    mutationFn: () => api.post<JobDetail>("/api/synth/jobs", body()),
    onSuccess: (job) => { toastMessages(job.messages); navigate(`/synth/jobs/${job.pk}`) },
    onError: (e: Error) => toast.error(e.message),
  })

  // A preview renders a few of the frames (spread over the whole set) on the box,
  // into a throwaway folder, and shows them here before the real run is queued.
  const [previewCount, setPreviewCount] = useState(4)
  const [previewJob, setPreviewJob] = useState<number | null>(null)
  const startPreview = useMutation({
    mutationFn: () => api.post<JobDetail>("/api/synth/jobs", { ...body(), preview: previewCount }),
    onSuccess: (job) => { toastMessages(job.messages); setPreviewJob(job.pk) },
    onError: (e: Error) => toast.error(e.message),
  })

  const insertSlot = (name: string) => {
    const el = templateRef.current
    const token = `{${name}}`
    if (!el) return setTemplate((t) => t + token)
    const { selectionStart: a, selectionEnd: b } = el
    setTemplate((t) => t.slice(0, a) + token + t.slice(b))
    requestAnimationFrame(() => { el.focus(); el.setSelectionRange(a + token.length, a + token.length) })
  }

  const total = preview?.total ?? 0
  const previewBlocked = !node || !template.trim() || !!preview?.missing.length || !!extraErr || total < 1
  const blocked = !node || !title.trim() || !template.trim() || !!preview?.missing.length || !!extraErr || total < 1 || total > ctx.max_frames
  const nodeName = ctx.nodes.find((n) => n.pk === node)?.name ?? "the box"

  return (
    <>
      <PageHeader
        title="New generation"
        crumbs={[{ label: "Synthetic", to: "/synthetic" }, { label: "Generate", to: LIST }, { label: "New" }]}
        meta={<NodePicker nodes={ctx.nodes} value={node} onChange={setNode} kind="generate" />}
      />

      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_420px]">
        <div className="flex min-w-0 flex-col gap-4">
          <FormSection n={1} title="Run" note="where it lands and how it is filed">
            <div className="grid gap-3 md:grid-cols-2">
              <TextField label="Title" value={title} onChange={setTitle} placeholder="Aimed handguns, round 9" />
              <Field label="Folder" hint={folderEdited ? <button className="underline underline-offset-2" onClick={() => setFolderEdited(false)}>back to {autoFolder}</button> : "in the delivery folder; follows the title until you edit it"}>
                {(id) => <input id={id} value={effectiveFolder} onChange={(e) => { setFolder(e.target.value); setFolderEdited(true) }} className={cn(FIELD, "font-mono text-[12.5px]")} />}
              </Field>
              <div className="grid grid-cols-[1fr_110px] gap-3">
                <TextField label="Scenario" value={scenario} onChange={setScenario} placeholder="aimed" />
                <NumberField label="Round" value={round} onChange={setRound} min={0} />
              </div>
              <TextField label="Tags" value={tags} onChange={setTags} placeholder="handgun, cctv" hint="comma separated" />
              <Field label="Follows on from" hint="the run this one builds on, if any">
                {(id) => (
                  <select id={id} value={parent} onChange={(e) => setParent(e.target.value)} className={FIELD}>
                    <option value="">nothing</option>
                    {ctx.parents.map((p) => <option key={p.folder} value={p.folder}>{p.title} ({p.folder})</option>)}
                  </select>
                )}
              </Field>
              <Field label="Summary" className="md:col-span-2" hint="the recipe in a sentence or two; shown at the top of the run">
                {(id) => <textarea id={id} rows={2} value={summary} onChange={(e) => setSummary(e.target.value)} className={AREA} />}
              </Field>
            </div>
          </FormSection>

          <FormSection n={2} title="Generator">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <TextField label="Model" value={gen.model} onChange={set("model")} mono className="lg:col-span-2" />
              <TextField label="Label" value={gen.label} onChange={set("label")} placeholder="Z-Image Turbo" className="lg:col-span-2" />
              <TextField label="LoRA" value={gen.lora ?? ""} onChange={(v) => set("lora")(v || null)} placeholder="none" mono className="lg:col-span-3" />
              <NumberField label="LoRA scale" value={gen.lora_scale} onChange={(v) => set("lora_scale")(v ?? 1)} step={0.05} min={0} />
              <NumberField label="Steps" value={gen.steps} onChange={(v) => set("steps")(v ?? 8)} min={1} />
              <NumberField label="CFG" value={gen.cfg} onChange={(v) => set("cfg")(v ?? 1)} step={0.1} min={0} />
              <NumberField label="Width" value={gen.width} onChange={(v) => set("width")(v ?? 1024)} step={16} min={64} />
              <NumberField label="Height" value={gen.height} onChange={(v) => set("height")(v ?? 576)} step={16} min={64} />
              <NumberField label="Seed" value={gen.seed} onChange={(v) => set("seed")(v ?? 0)} min={0} hint={seedMode === "increment" ? "frame i gets seed + i" : "seeds drawn from this one"} />
              <TextField label="Sampler" value={gen.sampler} onChange={set("sampler")} placeholder="model default" mono />
              <Field label="Seeds" className="lg:col-span-2">
                {(id) => (
                  <select id={id} value={seedMode} onChange={(e) => setSeedMode(e.target.value as PromptSpec["seed_mode"])} className={FIELD}>
                    <option value="increment">consecutive (seed, seed + 1, …)</option>
                    <option value="random">random, from the seed</option>
                  </select>
                )}
              </Field>
            </div>
          </FormSection>

          <FormSection n={3} title="Prompt template" note="{slot}s are filled from the attributes below">
            <div className="flex flex-col gap-3">
              <Field label="Prompt" hint={rows.some((r) => r.name.trim()) && (
                <span className="flex flex-wrap items-center gap-1">insert:
                  {rows.filter((r) => r.name.trim()).map((r) => (
                    <button key={r.name} type="button" onClick={() => insertSlot(r.name.trim())}
                      className={cn("rounded-[3px] border px-1.5 font-mono text-[11.5px]", template.includes(`{${r.name.trim()}}`) ? "border-graphite-700 text-graphite-400" : "border-fluoro/60 text-foreground")}>
                      {`{${r.name.trim()}}`}
                    </button>
                  ))}
                </span>
              )}>
                {(id) => <textarea id={id} ref={templateRef} rows={4} value={template} onChange={(e) => setTemplate(e.target.value)} className={cn(AREA, "font-mono text-[12.5px]")} />}
              </Field>
              <Field label="Negative prompt" hint="slots work here too">
                {(id) => <textarea id={id} rows={2} value={negative} onChange={(e) => setNegative(e.target.value)} className={cn(AREA, "font-mono text-[12.5px]")} />}
              </Field>

              <div>
                <p className="mb-1.5 text-[12px] font-semibold uppercase tracking-[0.05em] text-muted-foreground">Attributes</p>
                <div className="grid gap-2 sm:grid-cols-2 2xl:grid-cols-3">
                  {rows.map((r, i) => {
                    const n = r.values.split("\n").filter((v) => v.trim()).length
                    const unused = r.name.trim() && preview?.unused.includes(r.name.trim())
                    return (
                      <div key={i} className={cn("flex flex-col gap-1.5 rounded-md border bg-graphite-950/40 p-2", unused ? "border-state-warn/50" : "border-graphite-800")}>
                        <div className="flex items-center gap-1.5">
                          <input value={r.name} onChange={(e) => setRows((rs) => rs.map((x, j) => j === i ? { ...x, name: e.target.value } : x))}
                            placeholder="name" aria-label={`Attribute ${i + 1} name`} className={cn(FIELD, "h-8 font-mono text-[12.5px]")} />
                          <span className="num shrink-0 text-[11.5px] text-muted-foreground">{n} value{n !== 1 && "s"}</span>
                          <Button variant="ghost" size="sm" aria-label={`Remove ${r.name || "attribute"}`} onClick={() => setRows((rs) => rs.filter((_, j) => j !== i))}><X className="size-3.5" /></Button>
                        </div>
                        <textarea rows={Math.min(6, Math.max(3, n + 1))} value={r.values} placeholder={"one value per line"}
                          onChange={(e) => setRows((rs) => rs.map((x, j) => j === i ? { ...x, values: e.target.value } : x))}
                          aria-label={`${r.name || "Attribute"} values`} className={cn(AREA, "text-[12.5px]")} />
                      </div>
                    )
                  })}
                  <button type="button" onClick={() => setRows((rs) => [...rs, { name: "", values: "" }])}
                    className="flex min-h-24 items-center justify-center gap-1.5 rounded-md border border-dashed border-graphite-700 text-[12.5px] text-muted-foreground hover:border-graphite-600 hover:text-foreground">
                    <Plus className="size-3.5" /> attribute
                  </button>
                </div>
              </div>

              <fieldset className="flex flex-wrap items-end gap-x-6 gap-y-3">
                <legend className="mb-1.5 text-[12px] font-semibold uppercase tracking-[0.05em] text-muted-foreground">How many</legend>
                <label className="flex items-center gap-2 text-[13px]">
                  <input type="radio" checked={mode === "grid"} onChange={() => setMode("grid")} /> every combination
                </label>
                {mode === "grid" && (
                  <label className="flex items-center gap-2 text-[13px]">
                    × <input type="number" min={1} value={repeats ?? ""} onChange={(e) => setRepeats(e.target.value === "" ? null : Number(e.target.value))} className={cn(FIELD, "num h-8 w-20")} aria-label="Repeats per combination" /> each
                  </label>
                )}
                <label className="flex items-center gap-2 text-[13px]">
                  <input type="radio" checked={mode === "random"} onChange={() => setMode("random")} /> random draws
                </label>
                {mode === "random" && (
                  <label className="flex items-center gap-2 text-[13px]">
                    <input type="number" min={1} value={count ?? ""} onChange={(e) => setCount(e.target.value === "" ? null : Number(e.target.value))} className={cn(FIELD, "num h-8 w-24")} aria-label="Images" /> images
                  </label>
                )}
                {mode === "grid" && (
                  <label className="flex items-center gap-2 text-[13px]">
                    <Checkbox checked={shuffle} onCheckedChange={(c) => setShuffle(!!c)} /> shuffle the order
                  </label>
                )}
              </fieldset>
            </div>
          </FormSection>

          <FormSection n={4} title="Extra params" note="optional; passed to the script as job[&quot;extra&quot;]">
            <textarea rows={3} value={extra} onChange={(e) => setExtra(e.target.value)} placeholder={'{"vae_tiling": true}'}
              aria-label="Extra params (JSON)" aria-invalid={!!extraErr} className={cn(AREA, "font-mono text-[12.5px]", extraErr && "border-state-err")} />
            {extraErr && <p className="mt-1 text-[12px] text-state-err">{extraErr}</p>}
          </FormSection>
        </div>

        <aside className="flex flex-col gap-3 xl:sticky xl:top-4">
          <div className={cn(PANEL, "px-4 py-3")}>
            <p className="text-[12px] font-semibold uppercase tracking-[0.05em] text-muted-foreground">This makes</p>
            <p className="mt-1 flex items-baseline gap-2">
              <span className={cn("num text-[34px] font-bold leading-none", total > ctx.max_frames ? "text-state-err" : "text-foreground")}>{total.toLocaleString()}</span>
              <span className="text-[13px] text-muted-foreground">image{total !== 1 && "s"}{preview && mode === "grid" && ` (${preview.combinations.toLocaleString()} combination${preview.combinations !== 1 ? "s" : ""})`}</span>
            </p>
            <p className="mt-1 font-mono text-[12px] text-graphite-200">{effectiveFolder}</p>
            {preview?.missing.length ? <p className="mt-2 text-[12.5px] text-state-err">No values for {preview.missing.map((m) => `{${m}}`).join(", ")}.</p> : null}
            {preview?.warnings.map((w) => <p key={w} className="mt-2 text-[12.5px] text-state-warn">{w}</p>)}
            {total > ctx.max_frames && <p className="mt-2 text-[12.5px] text-state-err">At most {ctx.max_frames.toLocaleString()} per run.</p>}
            {previewErr && <p className="mt-2 text-[12.5px] text-state-err">{previewErr}</p>}
            <Button className="mt-3 w-full" disabled={blocked || launch.isPending} onClick={() => launch.mutate()}>
              <Sparkles className="size-4" /> Queue {total.toLocaleString()} on {nodeName}
            </Button>
            <Note className="mt-2">Generated unscored. Score the set afterwards, from its run page or Synthetic → Score.</Note>
            <div className="mt-3 flex items-center gap-2 border-t border-graphite-800 pt-3">
              <Button variant="outline" className="flex-1" disabled={previewBlocked || startPreview.isPending} onClick={() => startPreview.mutate()}>
                <Eye className="size-4" /> Preview
              </Button>
              <select value={previewCount} onChange={(e) => setPreviewCount(Number(e.target.value))} aria-label="Images to preview" className={cn(FIELD, "h-9 w-auto")}>
                {[1, 2, 4, 8, 12].map((n) => <option key={n} value={n}>{n} image{n !== 1 && "s"}</option>)}
              </select>
            </div>
            <Note className="mt-1.5">Renders {Math.min(previewCount, total || previewCount)} of the {total.toLocaleString()} on {nodeName}, picked across the set, with the same model, prompts and seeds. They stay out of the runs.</Note>
          </div>

          {previewJob != null && <PreviewPanel pk={previewJob} onClose={() => setPreviewJob(null)} />}

          {!!preview?.sample.length && (
            <div className={cn(PANEL, "overflow-hidden")}>
              <p className="border-b border-graphite-800 px-4 py-2 text-[12px] font-semibold uppercase tracking-[0.05em] text-muted-foreground">
                First {preview.sample.length} prompts
              </p>
              <ol className="max-h-[60vh] divide-y divide-graphite-800 overflow-y-auto">
                {preview.sample.map((f) => (
                  <li key={f.id} className="px-4 py-2 text-[12.5px]">
                    <div className="mb-0.5 flex items-baseline gap-2 text-[11.5px] text-muted-foreground">
                      <span className="num text-graphite-200">{f.id}</span><span className="num">seed {f.seed}</span>
                    </div>
                    <p className="leading-snug text-graphite-200">{f.prompt}</p>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </aside>
      </div>
    </>
  )
}

const POLL_MS = 3000

/** The preview job in the form's sidebar: its progress while it runs, then the images. */
function PreviewPanel({ pk, onClose }: { pk: number; onClose: () => void }) {
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ["synth-job", String(pk)],
    queryFn: () => api.get<JobDetail>(`/api/synth/jobs/${pk}`),
    refetchInterval: (query) => {
      const st = query.state.data?.status
      return !st || st === "queued" || st === "running" ? POLL_MS : false
    },
  })
  const cancel = useMutation({
    mutationFn: () => api.post<JobDetail>(`/api/synth/jobs/${pk}`, { action: "cancel" }),
    onSuccess: (res) => { toastMessages(res.messages); qc.setQueryData(["synth-job", String(pk)], res) },
    onError: (e: Error) => toast.error(e.message),
  })
  const j = q.data
  const active = !j || j.status === "queued" || j.status === "running"
  const p = j?.progress
  const busyElsewhere = j?.status === "queued" && j.runner?.alive && j.runner.busy && j.runner.busy !== j.job_id
  return (
    <div className={cn(PANEL, "overflow-hidden")}>
      <div className="flex items-center gap-2 border-b border-graphite-800 px-4 py-2">
        <p className="text-[12px] font-semibold uppercase tracking-[0.05em] text-muted-foreground">Preview</p>
        <span className="num text-[12px] text-graphite-200">
          {!j ? "…" : j.status === "running" ? `${p?.done ?? 0} / ${p?.total ?? j.frame_count}` : j.status}
        </span>
        <span className="ml-auto flex items-center gap-1">
          {active && j && (
            <Button variant="ghost" size="sm" disabled={cancel.isPending || j.cancel_requested} onClick={() => cancel.mutate()}>
              <Square className="size-3" /> {j.cancel_requested ? "Stopping…" : "Stop"}
            </Button>
          )}
          <Button variant="ghost" size="sm" aria-label="Close the preview" onClick={onClose}><X className="size-3.5" /></Button>
        </span>
      </div>
      <div className="px-4 py-3">
        {q.error && <p className="text-[12.5px] text-state-err">{(q.error as Error).message}</p>}
        {active && (
          <p className="text-[12.5px] text-muted-foreground">
            {j?.status === "queued"
              ? busyElsewhere ? `Waiting: the runner is busy with ${j.runner?.busy}.` : j.runner && !j.runner.alive ? "Queued, but the runner on the box is not running." : "Queued; waiting for the runner…"
              : `Rendering${p?.message ? `: ${p.message}` : "…"}`}
          </p>
        )}
        {j?.error && <p className="whitespace-pre-line text-[12.5px] text-state-err">{j.error}</p>}
        {j?.status === "done" && <PreviewImages job={pk} />}
        {j && <a href={`/app/synth/jobs/${pk}`} target="_blank" rel="noreferrer" className="mt-2 block text-[12px] text-muted-foreground underline underline-offset-2">the job and its log</a>}
      </div>
    </div>
  )
}
