import { useEffect, useRef } from "react"
import { Link, useParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ArrowRight, Crosshair, RefreshCw, RotateCcw, Square } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { toastMessages } from "../reports/rpApi"
import { Note, PANEL, ProgressLine, Section, Strip } from "../reports/rpUi"
import { runnerLine } from "./launchUi"
import { PreviewImages } from "./PreviewImages"
import type { JobDetail } from "./synthApi"

const POLL_MS = 3000
const when = (iso: string | null) => (iso ? new Date(iso).toLocaleString() : "")
function took(a: string | null, b: string | null) {
  if (!a) return null
  const s = ((b ? new Date(b) : new Date()).getTime() - new Date(a).getTime()) / 1000
  return s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`
}

/** One launched generation or scoring: its progress, its log, and what came of it. */
export function SynthJob() {
  const { pk = "" } = useParams()
  const qc = useQueryClient()
  const key = ["synth-job", pk]
  const q = useQuery({ queryKey: key, queryFn: () => api.get<JobDetail>(`/api/synth/jobs/${pk}`) })
  const j = q.data
  const active = j?.status === "queued" || j?.status === "running"
  useEffect(() => {
    if (!active) return
    const t = setInterval(() => qc.invalidateQueries({ queryKey: key }), POLL_MS)
    return () => clearInterval(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, pk])
  const act = useMutation({
    mutationFn: (action: string) => api.post<JobDetail>(`/api/synth/jobs/${pk}`, { action }),
    onSuccess: (res) => { toastMessages(res.messages); qc.setQueryData(key, res) },
    onError: (e: Error) => toast.error(e.message),
  })

  const logRef = useRef<HTMLPreElement>(null)
  const stick = useRef(true)
  useEffect(() => {
    const el = logRef.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [j?.log])

  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!j) return <TableSkeleton />

  const gen = j.kind === "generate"
  const list = gen ? "/synthetic/synthgen.generationjob" : "/synthetic/synthgen.scoringjob"
  const p = j.progress
  const pct = p.total ? (100 * (p.done ?? 0)) / p.total : null
  const params = j.params as Record<string, any>
  const runner = runnerLine(j.runner)
  const again = gen ? `/synth/generate?from_job=${j.pk}` : `/synth/score?from_job=${j.pk}${j.run ? `&run=${j.run.pk}` : ""}`

  return (
    <>
      <PageHeader
        title={j.title}
        crumbs={[{ label: "Synthetic", to: "/synthetic" }, { label: gen ? "Generate" : "Score", to: list }, { label: j.job_id }]}
        meta={
          <>
            <StatusBadge status={j.status} />
            <span>{gen ? "generation" : `scoring with ${j.detector ?? "?"}`}</span>
            <span className="font-mono text-[12px]">{j.folder}</span>
            <span>on <Link to={`/bundles/training.buildnode/${j.node.pk}`} className="underline decoration-graphite-600 underline-offset-4 hover:decoration-fluoro">{j.node.name}</Link></span>
            {j.started_at && <span>{active ? "running for" : "took"} {took(j.started_at, j.finished_at)}</span>}
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" disabled={act.isPending} onClick={() => act.mutate("refresh")}>
              <RefreshCw className={cn("size-3.5", act.isPending && "animate-spin")} /> Refresh
            </Button>
            {active && (
              <Button variant="ghost" size="sm" disabled={act.isPending || j.cancel_requested} onClick={() => act.mutate("cancel")}>
                <Square className="size-3.5" /> {j.cancel_requested ? "Stopping…" : "Cancel"}
              </Button>
            )}
            <Button variant="ghost" size="sm" asChild><Link to={again}><RotateCcw className="size-3.5" /> {gen ? "Generate again" : "Score again"}</Link></Button>
            {j.run && gen && j.status === "done" && (
              <Button variant="ghost" size="sm" asChild><Link to={`/synth/score?run=${j.run.pk}`}><Crosshair className="size-3.5" /> Score this set</Link></Button>
            )}
            {j.run && <Button size="sm" asChild><Link to={`/synth/runs/${j.run.pk}`}>Open the run <ArrowRight className="size-3.5" /></Link></Button>}
          </>
        }
      />

      <div className="flex flex-col gap-8">
        {active && (
          <p className={cn("flex items-center gap-1.5 text-[13px]", runner.tone === "ok" ? "text-state-ok" : runner.tone === "warn" ? "text-state-warn" : "text-state-err")}>
            <span className={cn("size-1.5 rounded-full", runner.tone === "ok" ? "bg-state-ok" : runner.tone === "warn" ? "bg-state-warn" : "bg-state-err")} aria-hidden />
            {j.status === "queued" && j.runner?.alive && j.runner.busy && j.runner.busy !== j.job_id ? `waiting: the runner is busy with ${j.runner.busy}` : runner.text}
          </p>
        )}
        {j.error && (
          <div role="alert" className="rounded-md border border-state-err/50 bg-state-err/5 px-3.5 py-2.5 text-[13px] text-graphite-200 whitespace-pre-line">{j.error}</div>
        )}

        <Section title="Progress" note={p.message ? `last: ${p.message}` : undefined}>
          <Strip cols="sm:grid-cols-4" cells={[
            { v: <>{p.done ?? 0}<span className="text-muted-foreground"> / {p.total ?? j.frame_count}</span></>, l: gen ? "images made" : "frames scored" },
            { v: pct == null ? "—" : `${pct.toFixed(0)}%`, l: "done" },
            { v: when(j.created_at), l: "queued" },
            { v: j.finished_at ? when(j.finished_at) : j.started_at ? when(j.started_at) : "—", l: j.finished_at ? "ended" : "started" },
          ]} />
          {pct != null && <ProgressLine value={pct / 100} className="mt-3" />}
          {j.status === "done" && !j.run && gen && !j.preview && <Note>Finished. The run appears once the next sync picks it up; Refresh pulls it now.</Note>}
        </Section>

        {gen && j.preview && j.status === "done" && (
          <Section title="Preview images" note="rendered into a throwaway folder; not a run">
            <PreviewImages job={j.pk} cols="grid-cols-2 md:grid-cols-3 xl:grid-cols-4" />
          </Section>
        )}

        <Section title="Log" note={j.log ? "the script's output, newest at the bottom" : undefined}>
          <pre ref={logRef} onScroll={(e) => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40 }}
            className={cn(PANEL, "max-h-[440px] overflow-auto px-3 py-2 font-mono text-[12px] leading-relaxed text-graphite-200")}>
            {j.log || (j.status === "queued" ? "Waiting for the runner to start it…" : "No output.")}
          </pre>
        </Section>

        <Section title="What was sent" note="params.json, as the script reads it">
          {gen && params.prompt && (
            <div className={cn(PANEL, "mb-3 px-3 py-2.5 text-[12.5px]")}>
              <p className="mb-1 text-[11px] uppercase tracking-[0.06em] text-muted-foreground">template</p>
              <p className="font-mono text-graphite-200">{params.prompt.template}</p>
              <p className="mt-2 text-muted-foreground">
                {Object.entries(params.prompt.attributes ?? {}).map(([k, v]) => `${k} × ${(v as string[]).length}`).join(" · ")}
                {" · "}{params.prompt.mode === "grid" ? `every combination × ${params.prompt.repeats}` : `${params.prompt.count} random draws`}
                {" · "}{(params.frames ?? []).length} images
              </p>
            </div>
          )}
          <pre className={cn(PANEL, "max-h-[360px] overflow-auto px-3 py-2 font-mono text-[11.5px] leading-relaxed text-graphite-400")}>
            {JSON.stringify(gen ? { ...params, frames: `[${(params.frames ?? []).length} entries]` } : params, null, 2)}
          </pre>
        </Section>
      </div>
    </>
  )
}
