import { useEffect, useRef, useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { Square } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import type { Msg, VlmProgress, VlmRow, VlmRun } from "./rpApi"
import { toastMessages } from "./rpApi"
import { ClassicLink, Dash, Note, PANEL, ProgressLine, Section, Strip } from "./rpUi"
import { fmtT, VlmConfidence } from "./VlmConfidence"

export const VLM_RUNS = "/more/vlm.vlmdatasetrun"
const POLL_MS = 2000

/**
 * A VLM dataset run's report: what it ran with, its progress, how well the
 * answers matched the labels (per class and as a confusion matrix), the alias
 * table it was graded with (editable, re-grading is free), and every answer.
 * While the run is live the answers stream in from the classic progress poll;
 * when it finishes the whole report is fetched once more, as the classic page
 * reloads.
 */
export function VlmRunReport() {
  const { pk = "" } = useParams()
  const [params, setParams] = useSearchParams()
  const only = params.get("only") === "mismatches"
  const key = ["vlm-run", pk, only]
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: key,
    queryFn: () => api.get<VlmRun>(`/api/vlm/runs/${pk}${only ? "?only=mismatches" : ""}`),
    // Each fetch remounts the report (fresh rows, fresh poll): not on focus, or alias edits would be lost.
    refetchOnWindowFocus: false,
  })
  const act = useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<VlmRun & { messages: Msg[] }>(`/api/vlm/runs/${pk}`, body),
    onSuccess: (res) => {
      toastMessages(res.messages)
      qc.invalidateQueries({ queryKey: ["vlm-run", pk] })
      qc.invalidateQueries({ queryKey: ["resource", "vlm.vlmdatasetrun"] })
    },
    onError: (e: Error) => toast.error(e.message),
  })

  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return (
    <Report
      key={`${q.data.pk}-${q.dataUpdatedAt}`}
      run={q.data}
      only={only}
      setOnly={(v) => setParams((p) => { const n = new URLSearchParams(p); if (v) n.set("only", "mismatches"); else n.delete("only"); return n })}
      onTerminal={() => qc.invalidateQueries({ queryKey: ["vlm-run", pk] })}
      act={(body) => act.mutate(body)}
      busy={act.isPending}
    />
  )
}

type Live = VlmProgress["run"]

function Report({ run, only, setOnly, onTerminal, act, busy }: {
  run: VlmRun; only: boolean; setOnly: (v: boolean) => void; onTerminal: () => void
  act: (body: Record<string, unknown>) => void; busy: boolean
}) {
  const [rows, setRows] = useState<VlmRow[]>(run.rows)
  const [live, setLive] = useState<Live | null>(null)
  const lastSeq = useRef(run.last_seq)

  // The live poll: answers since the last seq, plus counters. Not a heartbeat;
  // the run keeps going whether or not this page is open.
  useEffect(() => {
    if (run.is_terminal) return
    let stop = false
    let timer: ReturnType<typeof setTimeout>
    const poll = async () => {
      try {
        const data = await api.get<VlmProgress>(`${classicUrl(run.urls.progress)}&after=${lastSeq.current}`)
        if (stop) return
        if (data.results.length) {
          lastSeq.current = Math.max(lastSeq.current, ...data.results.map((r) => r.seq))
          if (run.live_append) setRows((cur) => cur.length >= run.row_limit ? cur : [...cur, ...data.results].slice(0, run.row_limit))
        }
        setLive(data.run)
        if (data.run.terminal) { onTerminal(); return }
        timer = setTimeout(poll, POLL_MS)
      } catch {
        if (!stop) timer = setTimeout(poll, POLL_MS * 3) // a transient failure must not end the live view
      }
    }
    poll()
    return () => { stop = true; clearTimeout(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const status = live?.status ?? run.status
  const processed = live?.images_processed ?? run.images_processed
  const total = live?.images_total ?? run.images_total
  const errors = live?.errors_count ?? run.errors_count
  const lastError = live?.last_error ?? run.last_error
  const terminal = live?.terminal ?? run.is_terminal
  const m = run.metrics ?? {}
  const accuracy = live?.exact_match_accuracy ?? m.exact_match_accuracy

  return (
    <>
      <PageHeader
        title={<>VLM on {run.dataset || "dataset"}</>}
        crumbs={[{ label: "More", to: "/more" }, { label: "VLM dataset runs", to: VLM_RUNS }, { label: `#${run.pk}`, to: `${VLM_RUNS}/${run.pk}` }, { label: "Report" }]}
        meta={
          <>
            <StatusBadge status={status} />
            <span className="text-graphite-200">{run.model_label || "VLM"}</span>
            <span>{run.image_limit ? <>capped at <span className="num">{run.image_limit}</span> image(s)</> : "all images"}</span>
            <span>{run.grade ? "graded" : "not graded"}</span>
            {run.scored && <span>confidence-scored @ <span className="num">{fmtT(run.score_threshold)}</span></span>}
            {run.dataset_pk && <Link to={`/datasets/fleet.dataset/${run.dataset_pk}`} className="underline decoration-graphite-600 underline-offset-4 hover:text-foreground">dataset</Link>}
          </>
        }
        actions={
          <>
            <ClassicLink href={run.urls.classic} />
            {!terminal && (
              <Button size="sm" variant="outline" className="border-state-err/50 text-state-err hover:text-state-err" disabled={busy || status === "cancel_requested"} onClick={() => act({ action: "cancel" })}>
                <Square className="size-3.5" /> Stop this run
              </Button>
            )}
          </>
        }
      />

      <div className="flex flex-col gap-8">
        <div className={cn(PANEL, "px-4 py-3")}>
          <div className="flex flex-wrap items-baseline gap-x-5 gap-y-1 text-[13px]">
            <span>answered <span className="num text-graphite-50">{processed}{total ? `/${total}` : ""}</span> image(s)</span>
            <span><span className={cn("num", errors ? "text-state-err" : "text-graphite-50")}>{errors}</span> failure(s)</span>
          </div>
          {total ? <ProgressLine value={processed / total} className="mt-2" /> : null}
          <p className="label mt-3 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{run.scored ? "Yes/no question, asked once per class" : "Prompt"}</p>
          <pre className="mt-1 max-w-[90ch] whitespace-pre-wrap font-mono text-[12.5px] text-graphite-50">{run.prompt}</pre>
          {lastError && <p className="mt-2 whitespace-pre-wrap text-[13px] text-state-err">{lastError}</p>}
        </div>

        {run.grade && (
          <Section title="Analytics">
            {m.graded_images ? (
              <Analytics run={run} accuracy={accuracy} act={act} busy={busy} />
            ) : (
              <div role="status" className="rounded-md border border-state-warn/40 bg-state-warn/5 px-4 py-3 text-[13px] text-graphite-200">
                Nothing has been graded yet.{" "}
                {terminal ? "None of this run's images had a label file, so there was nothing to compare the answers against." : "Scores appear as images are answered."}
              </div>
            )}
          </Section>
        )}

        <Answers run={run} rows={rows} only={only} setOnly={setOnly} terminal={terminal} />
      </div>
    </>
  )
}

function f3(v: number | null | undefined) {
  return v == null ? "—" : v.toFixed(3)
}

function Analytics({ run, accuracy, act, busy }: { run: VlmRun; accuracy: number | null | undefined; act: (b: Record<string, unknown>) => void; busy: boolean }) {
  const m = run.metrics
  const cells = [
    { v: f3(accuracy), l: "exact match", tone: accuracy == null ? "dim" as const : undefined, info: "Share of graded images whose answer named exactly the labeled classes." },
    { v: String(m.exact_matches ?? 0), l: "successes" },
    { v: String(m.graded_images ?? 0), l: "graded images" },
    { v: f3(m.micro?.f1), l: "micro F1", tone: m.micro?.f1 == null ? "dim" as const : undefined },
    { v: f3(m.macro?.f1), l: "macro F1", tone: m.macro?.f1 == null ? "dim" as const : undefined },
    ...(m.unlabeled_images ? [{ v: String(m.unlabeled_images), l: run.unlabeled_as_negative ? "unlabeled, as negatives" : "unlabeled, skipped" }] : []),
  ]
  const regrade = (extra: Record<string, unknown>) => act({
    action: "regrade",
    aliases: Object.fromEntries(run.alias_rows.map((a) => [a.name, a.aliases])),
    negation_aware: run.negation_aware,
    unlabeled_as_negative: run.unlabeled_as_negative,
    score_threshold: run.score_threshold,
    ...extra,
  })
  return (
    <div className="flex flex-col gap-6">
      {run.scored && m.confidence && (
        <VlmConfidence conf={m.confidence} busy={busy} onThreshold={(t) => regrade({ score_threshold: t })} />
      )}
      <div>
        <Strip cells={cells} cols={cells.length > 5 ? "sm:grid-cols-3 xl:grid-cols-6" : "sm:grid-cols-5"} />
        <Note>
          An image is an <em>exact match</em> when the answer names every class its label file annotates and no class it does not — so a right answer
          with an extra claim still counts as a miss, and the per-class table below is what says which half went wrong.{" "}
          {run.unlabeled_as_negative ? "Images with no label file are scored as negatives (nothing present)" : "Images with no label file are not scored at all"};
          images whose call failed are left out too and counted as failures instead.
        </Note>
      </div>

      <div className="grid gap-8 xl:grid-cols-2">
        <div>
          <h3 className="label mb-2 text-[13px] font-bold uppercase tracking-[0.05em] text-graphite-200">Per class</h3>
          <div className="overflow-x-auto rounded-md border border-graphite-800">
            <table className="w-full min-w-[520px] border-collapse text-[13px]">
              <thead className="bg-graphite-900">
                <tr className="label text-[12.5px] font-semibold uppercase tracking-[0.04em] text-graphite-400">
                  <th className="px-3 py-2 text-left font-semibold">Class</th>
                  {["Precision", "Recall", "F1", "TP", "FP", "FN", "Labeled in"].map((h) => <th key={h} className="px-3 py-2 text-right font-semibold">{h}</th>)}
                </tr>
              </thead>
              <tbody>
                {(m.per_class ?? []).map((r) => (
                  <tr key={r.name} className="border-t border-graphite-850 hover:bg-graphite-900">
                    <td className="px-3 py-1.5 font-medium">{r.name}</td>
                    {[r.precision, r.recall, r.f1].map((v, i) => <td key={i} className={cn("num px-3 py-1.5 text-right", v == null && "text-graphite-600")}>{f3(v)}</td>)}
                    {[r.tp, r.fp, r.fn, r.support].map((v, i) => <td key={i} className="num px-3 py-1.5 text-right text-graphite-200">{v}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Note>
            A class the model claimed that the labels never annotate is a false positive (FP); one the labels annotate that the model never claimed is a
            false negative (FN). A class with no labels and no claims is left out of the macro average rather than scored zero.
          </Note>
        </div>

        {run.confusion && (
          <div>
            <h3 className="label mb-2 text-[13px] font-bold uppercase tracking-[0.05em] text-graphite-200">Confusion</h3>
            <div className="overflow-x-auto rounded-md border border-graphite-800">
              <table className="border-collapse text-[13px]">
                <thead className="bg-graphite-900">
                  <tr>
                    <th className="px-3 py-2 text-left text-[11.5px] font-normal text-graphite-400">labeled ＼ answered</th>
                    {run.confusion.columns.map((c) => <th key={c} className="label px-3 py-2 text-center text-[12.5px] font-semibold text-graphite-200">{c}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {run.confusion.rows.map((r) => (
                    <tr key={r.actual} className="border-t border-graphite-850">
                      <th className="label bg-graphite-900 px-3 py-1.5 text-left text-[12.5px] font-semibold text-graphite-200">{r.actual}</th>
                      {r.cells.map((c, i) => (
                        <td key={i} title={`${c.value} of ${r.total} (${(c.intensity * 100).toFixed(0)}%)`}
                          className="num border-l border-graphite-850 px-3 py-1.5 text-center"
                          style={{
                            background: `color-mix(in oklch, var(${c.is_diagonal ? "--state-ok" : "--state-err"}) ${Math.round(c.intensity * (c.is_diagonal ? 70 : 60))}%, transparent)`,
                            color: c.value ? "var(--graphite-50)" : "var(--graphite-600)",
                          }}>
                          {c.value}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Note>
              Only the <span className="num">{run.confusion.total}</span> image(s) whose label file annotates <em>exactly one</em> class — the one case
              where a wrong answer has a single meaning. Rows are the labeled class, columns are what the answer named, so the diagonal is correct.
              Shading is the share of the row. <em>(none)</em> means the answer named no class at all, <em>(multiple)</em> that it named several.
            </Note>
          </div>
        )}
      </div>

      <Regrade run={run} act={act} busy={busy} />
    </div>
  )
}

function Regrade({ run, act, busy }: { run: VlmRun; act: (b: Record<string, unknown>) => void; busy: boolean }) {
  const [aliases, setAliases] = useState<Record<string, string>>(() => Object.fromEntries(run.alias_rows.map((a) => [a.name, a.aliases])))
  const [negation, setNegation] = useState(run.negation_aware)
  const [unlabeledNeg, setUnlabeledNeg] = useState(run.unlabeled_as_negative)
  const [threshold, setThreshold] = useState(String(run.score_threshold))
  return (
    <form
      className={cn(PANEL, "max-w-3xl px-4 py-3")}
      onSubmit={(e) => {
        e.preventDefault()
        act({ action: "regrade", aliases, negation_aware: negation, unlabeled_as_negative: unlabeledNeg, ...(run.scored ? { score_threshold: Number(threshold) } : {}) })
      }}
    >
      <h3 className="label text-[13px] font-bold uppercase tracking-[0.05em] text-graphite-200">Grading configuration</h3>
      <Note className="mt-1">
        The answers are already paid for, so re-scoring them is free: add the words this model actually uses for each class and re-grade. The class's
        own name is always matched, separators and simple plurals are flexible (<span className="num">hard_hat</span> finds “hard hat”, “hard-hats”,
        “hardhat”), and a comma separates terms.
      </Note>
      <div className="mt-3 grid grid-cols-[max-content_1fr] items-center gap-x-3 gap-y-1.5">
        {run.alias_rows.map((a) => (
          <div key={a.name} className="contents">
            <label htmlFor={`alias-${a.name}`} className="whitespace-nowrap text-[13px] font-medium">{a.name}</label>
            <input
              id={`alias-${a.name}`}
              value={aliases[a.name] ?? ""}
              onChange={(e) => setAliases((cur) => ({ ...cur, [a.name]: e.target.value }))}
              placeholder="extra terms, comma separated"
              className="h-8 w-full rounded-md border border-graphite-700 bg-transparent px-3 text-[13px] outline-none focus-visible:border-fluoro focus-visible:ring-[3px] focus-visible:ring-fluoro/50"
            />
          </div>
        ))}
      </div>
      <label className="mt-3 flex items-center gap-2 text-[13px]">
        <Checkbox checked={negation} onCheckedChange={(v) => setNegation(v === true)} />
        Read negated mentions (“no helmet”) as absent
      </label>
      <label className="mt-2 flex items-center gap-2 text-[13px]">
        <Checkbox checked={unlabeledNeg} onCheckedChange={(v) => setUnlabeledNeg(v === true)} />
        Score images with no label file as negatives
      </label>
      {run.scored && (
        <label className="mt-2 flex items-center gap-2 text-[13px]">
          Confidence threshold
          <input type="number" min={0} max={1} step="any" value={threshold} onChange={(e) => setThreshold(e.target.value)}
            className="num h-8 w-24 rounded-md border border-graphite-700 bg-transparent px-2 text-[13px] outline-none focus-visible:border-fluoro focus-visible:ring-[3px] focus-visible:ring-fluoro/50" />
        </label>
      )}
      <Button type="submit" size="sm" className="mt-3" disabled={busy}>Re-grade</Button>
    </form>
  )
}

function Chips({ names, gt }: { names: string[]; gt?: boolean }) {
  if (!names.length) return <Dash />
  return (
    <span className="flex flex-wrap gap-1">
      {names.map((n) => (
        <span key={n} className={cn("rounded-[3px] px-1.5 text-[12px]", gt ? "bg-state-ok/15 text-state-ok" : "bg-chart-2/15 text-chart-2")}>{n}</span>
      ))}
    </span>
  )
}

function Answers({ run, rows, only, setOnly, terminal }: { run: VlmRun; rows: VlmRow[]; only: boolean; setOnly: (v: boolean) => void; terminal: boolean }) {
  const image = classicUrl(run.urls.image)
  return (
    <Section
      title="Answers"
      note={only
        ? <>mismatches only{run.total_rows > run.shown ? <> — first <span className="num">{run.shown}</span> of <span className="num">{run.total_rows}</span></> : <> (<span className="num">{run.shown}</span>)</>}</>
        : <>showing <span className="num">{rows.length}</span>{run.total_rows > run.shown ? <> of <span className="num">{run.total_rows}</span> (first {run.row_limit})</> : null}</>}
      aside={run.grade && (
        <span className="inline-flex overflow-hidden rounded-md border border-graphite-700 text-[12.5px]">
          {([[false, "All answers"], [true, "Mismatches only"]] as const).map(([v, l]) => (
            <button key={l} type="button" onClick={() => setOnly(v)}
              className={cn("px-2.5 py-1", only === v ? "bg-graphite-850 text-foreground" : "text-graphite-400 hover:text-foreground")}>{l}</button>
          ))}
        </span>
      )}
    >
      <Note className="mb-2 mt-0">Click an image to open it full size with its ground-truth boxes drawn on — the label file's own geometry, not anything the model produced.</Note>
      {rows.length === 0 ? (
        <div className="rounded-md border border-dashed border-graphite-700 px-4 py-6 text-center text-[13px] text-muted-foreground">
          {terminal ? "No answers to show." : "Waiting for the first image…"}
        </div>
      ) : (
        <div className="overflow-x-auto rounded-md border border-graphite-800">
          <table className="w-full min-w-[760px] border-collapse text-[13px]">
            <thead className="bg-graphite-900">
              <tr className="label text-left text-[12.5px] font-semibold uppercase tracking-[0.04em] text-graphite-400">
                <th className="px-3 py-2 text-right font-semibold">#</th>
                <th className="px-3 py-2 font-semibold">Image</th>
                <th className="px-3 py-2 font-semibold">File</th>
                {run.grade && <><th className="px-3 py-2 font-semibold">Labeled</th><th className="px-3 py-2 font-semibold">Answered</th><th className="px-3 py-2 font-semibold">OK</th></>}
                <th className="px-3 py-2 font-semibold">Answer</th>
                <th className="px-3 py-2 text-right font-semibold">ms</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.pk} className="border-t border-graphite-850 align-top hover:bg-graphite-900">
                  <td className="num px-3 py-2 text-right text-graphite-400">{r.seq}</td>
                  <td className="px-3 py-2">
                    {/* The thumbnail is the plain file; the click-through asks for the annotated copy. */}
                    <a href={`${image}?result=${r.pk}&labels=1`} target="_blank" rel="noreferrer"
                      title={r.has_label ? "Open with its labels drawn on" : "No label file — opens the plain image"}>
                      <img loading="lazy" src={`${image}?result=${r.pk}`} alt={r.image} className="h-[54px] w-[72px] rounded-[3px] bg-graphite-850 object-cover hover:ring-2 hover:ring-fluoro" />
                    </a>
                  </td>
                  <td className="num max-w-[28ch] break-all px-3 py-2 text-[12.5px] text-graphite-200">{r.image}</td>
                  {run.grade && (
                    <>
                      <td className="px-3 py-2">{!r.has_label ? <span className="text-graphite-400">unlabeled</span> : !r.gt.length ? <span className="text-graphite-400">nothing</span> : <Chips names={r.gt} gt />}</td>
                      <td className="px-3 py-2"><Chips names={r.predicted} /></td>
                      <td className="px-3 py-2 font-bold">{r.matched == null ? <Dash /> : r.matched ? <span className="text-state-ok" aria-label="match">✓</span> : <span className="text-state-err" aria-label="mismatch">✗</span>}</td>
                    </>
                  )}
                  <td className="max-w-[60ch] px-3 py-2">
                    <span className="whitespace-pre-wrap">{r.text}</span>
                    {r.error && <div className="mt-1 whitespace-pre-wrap text-[12px] text-state-err">{r.error}</div>}
                  </td>
                  <td className="num px-3 py-2 text-right text-graphite-200">{r.latency_ms ?? <Dash />}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Section>
  )
}
