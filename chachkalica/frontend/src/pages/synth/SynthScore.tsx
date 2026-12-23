import { useMemo, useState } from "react"
import { Link, useNavigate, useSearchParams } from "react-router"
import { useMutation, useQuery } from "@tanstack/react-query"
import { toast } from "sonner"
import { Crosshair } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Note, PANEL } from "../reports/rpUi"
import { AREA, FIELD, Field, FormSection, NodePicker, NumberField, TextField } from "./launchUi"
import type { Band, Detector, JobDetail, ScoreContext } from "./synthApi"

const LIST = "/synthetic/synthgen.scoringjob"
const date = (iso: string | null) => (iso ? new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "")

/**
 * Score generated sets: run a detector over a set's images on the generation box
 * and record what it found. A set can be scored any number of times (another
 * detector, another threshold); each scoring replaces the current numbers and
 * the earlier ones are kept beside the run.
 */
export function SynthScore() {
  const [params] = useSearchParams()
  const run = params.get("run")
  const fromJob = params.get("from_job")
  const q = useQuery({
    queryKey: ["synth-launch", "score", run, fromJob],
    queryFn: () => api.get<ScoreContext>(`/api/synth/launch?kind=score${run ? `&run=${run}` : ""}${fromJob ? `&from_job=${fromJob}` : ""}`),
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return <ScoreForm ctx={q.data} />
}

function ScoreForm({ ctx }: { ctx: ScoreContext }) {
  const navigate = useNavigate()
  const d = ctx.defaults
  const firstNode = ctx.runs.find((r) => r.pk === d.run)?.node.pk ?? ctx.nodes.find((n) => n.can_launch)?.pk ?? ctx.nodes[0]?.pk ?? null
  const [node, setNode] = useState<number | null>(firstNode)
  const [picked, setPicked] = useState<Set<number>>(new Set(d.run ? [d.run] : []))
  const [det, setDet] = useState<Detector>(d.detector)
  const [classes, setClasses] = useState(d.detector.classes.join(", "))
  const [known, setKnown] = useState<number | null>(d.known_at)
  const [useBand, setUseBand] = useState(!!d.band)
  const [band, setBand] = useState<Band>(d.band ?? { metric: "target_height_pct", min: 20, max: 45, label: "target height", unit: "%" })
  const [only, setOnly] = useState(d.only)
  const [filter, setFilter] = useState<"all" | "unscored">(d.run ? "all" : "unscored")
  const [extra, setExtra] = useState(Object.keys(d.extra).length ? JSON.stringify(d.extra, null, 2) : "")
  const setD = <K extends keyof Detector>(k: K) => (v: Detector[K]) => setDet((x) => ({ ...x, [k]: v }))

  const runs = useMemo(() => ctx.runs.filter((r) => r.node.pk === node && (filter === "all" || !r.scored || r.unscored > 0)), [ctx.runs, node, filter])
  const extraErr = useMemo(() => {
    if (!extra.trim()) return null
    try { const v = JSON.parse(extra); return v && typeof v === "object" && !Array.isArray(v) ? null : "must be a JSON object" } catch (e) { return (e as Error).message }
  }, [extra])
  const chosen = ctx.runs.filter((r) => picked.has(r.pk))
  const frames = chosen.reduce((a, r) => a + r.frame_count, 0)

  const launch = useMutation({
    mutationFn: async () => {
      const jobs: JobDetail[] = []
      for (const r of chosen) {
        jobs.push(await api.post<JobDetail>("/api/synth/jobs", {
          kind: "score", run: r.pk,
          detector: { ...det, classes: classes.split(",").map((c) => c.trim()).filter(Boolean) },
          known_at: known, band: useBand ? band : null, only, extra: extra.trim() ? JSON.parse(extra) : {},
        }))
      }
      return jobs
    },
    onSuccess: (jobs) => {
      toast.success(`Queued ${jobs.length} scoring${jobs.length !== 1 ? "s" : ""}.`)
      navigate(jobs.length === 1 ? `/synth/jobs/${jobs[0].pk}` : LIST)
    },
    onError: (e: Error) => toast.error(e.message),
  })

  const thresholdBad = known != null && known < det.threshold
  const blocked = !chosen.length || !det.name.trim() || !det.weights.trim() || known == null || thresholdBad || !!extraErr
    || chosen.some((r) => r.busy || !r.launchable)

  return (
    <>
      <PageHeader
        title="Score generated sets"
        crumbs={[{ label: "Synthetic", to: "/synthetic" }, { label: "Score", to: LIST }, { label: "New" }]}
        meta={<NodePicker nodes={ctx.nodes} value={node} onChange={(pk) => { setNode(pk); setPicked(new Set()) }} kind="score" />}
      />
      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="flex min-w-0 flex-col gap-4">
          <FormSection n={1} title="Which sets" note={`${chosen.length} picked`}>
            <div className="mb-2 flex gap-1.5">
              {(["unscored", "all"] as const).map((f) => (
                <button key={f} onClick={() => setFilter(f)} aria-pressed={filter === f}
                  className={cn("rounded-[3px] border px-2 py-1 text-[12.5px]", filter === f ? "border-fluoro bg-fluoro/10 text-foreground" : "border-graphite-700 text-graphite-400 hover:text-foreground")}>
                  {f === "unscored" ? "not scored yet" : "every set"}
                </button>
              ))}
            </div>
            {runs.length ? (
              <div className="max-h-[420px] overflow-y-auto rounded-md border border-graphite-800">
                <table className="w-full text-[12.5px]">
                  <thead className="sticky top-0 bg-graphite-900">
                    <tr className="text-left text-[11px] uppercase tracking-[0.06em] text-muted-foreground">
                      <th className="w-8 px-2 py-1.5" /><th className="px-2 py-1.5 font-semibold">set</th>
                      <th className="px-2 py-1.5 font-semibold">made</th><th className="px-2 py-1.5 text-right font-semibold">frames</th>
                      <th className="px-2 py-1.5 font-semibold">scored by</th>
                    </tr>
                  </thead>
                  <tbody>
                    {runs.map((r) => {
                      const on = picked.has(r.pk)
                      const toggle = () => setPicked((cur) => { const n = new Set(cur); n.has(r.pk) ? n.delete(r.pk) : n.add(r.pk); return n })
                      return (
                        <tr key={r.pk} className={cn("border-t border-graphite-800/70", on && "bg-fluoro/10", r.busy && "opacity-60")}>
                          <td className="px-2 py-1.5"><Checkbox checked={on} onCheckedChange={toggle} disabled={r.busy || !r.launchable} aria-label={`Score ${r.title}`} /></td>
                          <td className="px-2 py-1.5">
                            <Link to={`/synth/runs/${r.pk}`} className="text-graphite-200 underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{r.title}</Link>
                            <span className="ml-2 font-mono text-[11.5px] text-muted-foreground">{r.folder}</span>
                            {r.busy && <span className="ml-2 text-[11.5px] text-state-warn">job running</span>}
                          </td>
                          <td className="whitespace-nowrap px-2 py-1.5 text-muted-foreground">{date(r.created_on)}</td>
                          <td className="num px-2 py-1.5 text-right">{r.frame_count}</td>
                          <td className="px-2 py-1.5">{r.scored && r.detector ? <span className="text-graphite-200">{r.detector}</span> : <span className="text-state-warn">not scored yet</span>}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            ) : <p className="text-[13px] text-muted-foreground">{filter === "unscored" ? "Every set on this box is scored." : "No sets on this box yet."}</p>}
          </FormSection>

          <FormSection n={2} title="Detector" note="as your scoring script knows it, on the box">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <TextField label="Name" value={det.name} onChange={setD("name")} placeholder="detector_a" />
              <TextField label="Weights" value={det.weights} onChange={setD("weights")} mono className="lg:col-span-2" hint="path on the generation box" />
              <TextField label="Script" value={det.script} onChange={setD("script")} mono placeholder="detector_a.py" />
              <NumberField label="Threshold" value={det.threshold} onChange={(v) => setD("threshold")(v ?? 0)} step={0.05} min={0} max={1} hint="a detection below it is a miss" />
              <NumberField label="Already known at" value={known} onChange={setKnown} step={0.05} min={0} max={1} hint="scores at or above it carry little signal" />
              <TextField label="Classes" value={classes} onChange={setClasses} placeholder="gun" hint="comma separated" />
              <TextField label="Target class" value={det.target_class ?? ""} onChange={(v) => setD("target_class")(v || null)} placeholder="gun" hint="the one that counts as a hit" />
            </div>
            {thresholdBad && <p className="mt-2 text-[12.5px] text-state-err">"Already known" must be at or above the threshold.</p>}
          </FormSection>

          <FormSection n={3} title="Band" note="the size window the frames should land in; frames outside it are counted">
            <label className="mb-3 flex items-center gap-2 text-[13px]"><Checkbox checked={useBand} onCheckedChange={(c) => setUseBand(!!c)} /> measure a band</label>
            {useBand && (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                <TextField label="Metric" value={band.metric} onChange={(v) => setBand((b) => ({ ...b, metric: v }))} mono className="lg:col-span-2" />
                <NumberField label="Min" value={band.min} onChange={(v) => setBand((b) => ({ ...b, min: v ?? 0 }))} />
                <NumberField label="Max" value={band.max} onChange={(v) => setBand((b) => ({ ...b, max: v ?? 0 }))} />
                <TextField label="Unit" value={band.unit} onChange={(v) => setBand((b) => ({ ...b, unit: v }))} />
                <TextField label="Label" value={band.label} onChange={(v) => setBand((b) => ({ ...b, label: v }))} className="lg:col-span-2" />
              </div>
            )}
          </FormSection>

          <FormSection n={4} title="Extra params" note="optional; passed to the script as job[&quot;extra&quot;]">
            <textarea rows={3} value={extra} onChange={(e) => setExtra(e.target.value)} placeholder={'{"imgsz": 1280}'}
              aria-label="Extra params (JSON)" className={cn(AREA, "font-mono text-[12.5px]", extraErr && "border-state-err")} />
            {extraErr && <p className="mt-1 text-[12px] text-state-err">{extraErr}</p>}
          </FormSection>
        </div>

        <aside className={cn(PANEL, "flex flex-col gap-3 px-4 py-3 xl:sticky xl:top-4")}>
          <p className="text-[12px] font-semibold uppercase tracking-[0.05em] text-muted-foreground">This scores</p>
          <p className="flex items-baseline gap-2">
            <span className="num text-[34px] font-bold leading-none">{frames.toLocaleString()}</span>
            <span className="text-[13px] text-muted-foreground">frames in {chosen.length} set{chosen.length !== 1 && "s"}</span>
          </p>
          <Field label="Frames">
            {(id) => (
              <select id={id} value={only} onChange={(e) => setOnly(e.target.value as "all" | "unscored")} className={FIELD}>
                <option value="all">all of them (re-score)</option>
                <option value="unscored">only those with no detections yet</option>
              </select>
            )}
          </Field>
          <Button disabled={blocked || launch.isPending} onClick={() => launch.mutate()}>
            <Crosshair className="size-4" /> Score {chosen.length > 1 ? `${chosen.length} sets` : "this set"} with {det.name || "…"}
          </Button>
          <Note>One job per set, run one after another on the box. The run's numbers update when each one ends; earlier scorings are kept under the run's scorings/ folder.</Note>
        </aside>
      </div>
    </>
  )
}
