import { Link, useParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { Download } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { stamp, duration } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import type { BenchReport, BenchResult, Cell, KernelRow } from "./rpApi"
import { ClassicLink, Dash, fx, mem, Note, PANEL, Pill, Section, ShareBar } from "./rpUi"

export const BENCH_LIST = "/bundles/benchmarks.bundlebenchmark"

/**
 * One bundle benchmark run, drawn from its stored result JSON exactly as the
 * classic report does: caveats first, then the headline sweep, the four timing
 * instruments, where the frame budget goes, the Nsight kernel profile, failed
 * cells, and how to read it all. Stage rows come from the data, never a fixed
 * list, because a bundle may declare its own stage set.
 */
export function BenchmarkReport() {
  const { pk = "" } = useParams()
  const q = useQuery({
    queryKey: ["benchmark-report", pk],
    queryFn: () => api.get<BenchReport>(`/api/benchmarks/${pk}/report`),
    // A queued or running row has no result yet: watch it land.
    refetchInterval: (query) => (["queued", "running"].includes(query.state.data?.status ?? "") ? 5_000 : false),
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const b = q.data
  const name = b.bundle_name || b.bundle_path
  return (
    <>
      <PageHeader
        title={<>Benchmark <span className="num text-graphite-400">#{b.pk}</span> <span className="text-graphite-400">·</span> {name}</>}
        crumbs={[{ label: "Bundles", to: "/bundles" }, { label: "Benchmarks", to: BENCH_LIST }, { label: `#${b.pk}`, to: `${BENCH_LIST}/${b.pk}` }, { label: "Report" }]}
        meta={
          <>
            <StatusBadge status={b.status} />
            {b.fmt && <span className="num text-graphite-200">{b.fmt}</span>}
            <span>sweep <span className="num text-graphite-200">b{b.batch_sizes} × x{b.concurrency}</span></span>
            {b.finished_at && <span title={stamp(b.finished_at)}>finished {stamp(b.finished_at)} · took <span className="num">{duration(b.started_at, b.finished_at)}</span></span>}
            {b.contended && <Pill tone="warn" title="another process was on the GPU during this run">contended</Pill>}
          </>
        }
        actions={
          <>
            <ClassicLink href={b.classic} />
            <Button variant="outline" size="sm" asChild>
              <Link to={BENCH_LIST}>All runs</Link>
            </Button>
            {b.nsys_url && (
              <Button size="sm" asChild>
                <a href={classicUrl(b.nsys_url)}><Download className="size-3.5" /> Nsight report</a>
              </Button>
            )}
          </>
        }
      />
      {!b.result || !b.result.cells ? (
        <div role="status" className={cn(PANEL, "px-4 py-3 text-[13.5px] text-graphite-200")}>
          <p>This run stored no result. If it failed, the reason is on the row itself (<span className="num">last_error</span>); the trainer also keeps its own log under <span className="num">logs/benchmark/</span>.</p>
          {b.last_error && <p className="mt-2 whitespace-pre-wrap text-state-err">{b.last_error}</p>}
        </div>
      ) : (
        <Report data={b.result} nsysUrl={b.nsys_url} />
      )}
    </>
  )
}

const cellLabel = (c: Cell) => `batch ${c.batch}${c.concurrency > 1 ? ` × ${c.concurrency} streams` : ""}`

type Row<C> = { group: string } | { label: string; title?: string; indent?: number; value: (c: C) => React.ReactNode }

/** Metrics down the side, sweep cells across: the classic report's table shape. */
export function MatrixTable<C>({ rows, columns, head, corner = "" }: {
  rows: Row<C>[]; columns: C[]; head: (c: C, i: number) => React.ReactNode; corner?: string
}) {
  return (
    <div className="overflow-x-auto rounded-md border border-graphite-800">
      <table className="w-full min-w-[520px] border-collapse text-[13px]">
        <thead className="bg-graphite-900">
          <tr>
            <th className="label sticky left-0 z-[1] bg-graphite-900 px-3 py-2 text-left text-[12.5px] font-semibold uppercase tracking-[0.04em] text-graphite-400">{corner}</th>
            {columns.map((c, i) => (
              <th key={i} className="label whitespace-nowrap px-3 py-2 text-right text-[12.5px] font-semibold tracking-[0.04em] text-graphite-200">{head(c, i)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => "group" in row ? (
            <tr key={i} className="border-t border-graphite-800">
              <td colSpan={columns.length + 1} className="label bg-graphite-950 px-3 pb-1 pt-3 text-[12px] font-bold uppercase tracking-[0.08em] text-graphite-400">{row.group}</td>
            </tr>
          ) : (
            <tr key={i} className="border-t border-graphite-850 hover:bg-graphite-900">
              <td title={row.title} className={cn("sticky left-0 z-[1] whitespace-nowrap bg-graphite-950 px-3 py-1.5 text-left text-graphite-200", row.title && "cursor-help underline decoration-graphite-700 decoration-dotted underline-offset-4")}
                style={row.indent ? { paddingLeft: 12 + row.indent * 16 } : undefined}>
                {row.label}
              </td>
              {columns.map((c, j) => <td key={j} className="num whitespace-nowrap px-3 py-1.5 text-right align-top">{row.value(c)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Report({ data, nsysUrl }: { data: BenchResult; nsysUrl: string }) {
  const cells = data.cells ?? []
  const ok = cells.filter((c) => !c.error)
  const failed = cells.filter((c) => c.error)
  const bundle = data.bundle ?? {}, env = data.env ?? {}, cfg = data.config ?? {}
  const classNames = Object.values(bundle.classes ?? {})
  const facts: [string, unknown][] = ([
    ["format", bundle.fmt],
    ["pipeline", bundle.pipeline],
    ["classes", classNames.length ? classNames.join(", ") : null],
    ["batch ceiling", bundle.max_batch == null ? "uncapped" : bundle.max_batch],
    ["bundle size", bundle.size_mb == null ? null : `${bundle.size_mb} MB`],
    ["device", env.device],
    ["gpu", env.gpu],
    ["driver", env.driver],
    ["torch", env.torch],
    ["tensorrt", env.tensorrt],
    ["onnxruntime", env.onnxruntime],
    ["providers", (env.onnx_providers ?? []).join(", ") || null],
    ["frames", cfg.image_count],
    ["warmup", cfg.warmup],
    ["timed calls", cfg.calls],
    ["images", cfg.images],
    ["measured", data.generated],
    ["took", data.duration_s == null ? null : `${data.duration_s} s`],
  ] as [string, unknown][]).filter(([, v]) => v !== null && v !== undefined && v !== "")

  const p = (c: Cell, k: keyof NonNullable<Cell["latency_ms"]>) => c.latency_ms?.[k]
  const HEADLINE: Row<Cell>[] = [
    { group: "latency (device-side, per frame)" },
    { label: "p50", value: (c) => fx(p(c, "p50"), 2, "ms") },
    { label: "p90", value: (c) => fx(p(c, "p90"), 2, "ms") },
    { label: "p99", value: (c) => fx(p(c, "p99"), 2, "ms") },
    { label: "mean ± sd", value: (c) => p(c, "mean") == null ? <Dash /> : <>{fx(p(c, "mean"), 2)} ± {fx(p(c, "std"), 2, "ms")}</> },
    { label: "samples", title: "inference calls the percentiles are drawn from", value: (c) => p(c, "samples") ?? <Dash /> },
    { label: "source", title: "CUDA events where available, else host wall clock", value: (c) => c.latency_source || <Dash /> },
    { group: "throughput (unsynchronized loop)" },
    { label: "fps", value: (c) => fx(c.fps, 1, "fps") },
    { label: "fps / stream", title: "flat across streams means the runtime serializes", value: (c) => fx(c.fps_per_stream, 1, "fps") },
    { label: "frames timed", value: (c) => c.frames ?? <Dash /> },
    { label: "detections / frame", title: "NMS cost scales with this", value: (c) => fx(c.detections_mean, 1) },
    { group: "gpu" },
    { label: "busy", title: "CUPTI per-process kernel time over the loop wall time",
      value: (c) => c.gpu_busy_pct == null ? <Dash /> : <>{fx(c.gpu_busy_pct, 1, "%")} {c.util_method && <Pill>{c.util_method}</Pill>}</> },
    { label: "Δmem at load", title: "NVML per-process growth while the bundle loaded", value: (c) => mem(c.mem?.load_delta_mb) },
    { label: "torch peak", title: "partial: the torch allocator cannot see TensorRT or onnxruntime arenas", value: (c) => mem(c.mem?.torch_peak_mb) },
    { label: "device peak", title: "whole-device NVML peak — a ceiling, not this process", value: (c) => mem(c.mem?.nvml_peak_mb) },
    { label: "host RSS peak", value: (c) => mem(c.mem?.host_rss_peak_mb) },
    { label: "power", value: (c) => c.power?.mean_w == null ? <Dash /> : <>{fx(c.power.mean_w, 0)} / {fx(c.power.peak_w, 0, "W")}</> },
    { label: "sm clock", value: (c) => fx(c.power?.mean_sm_clock_mhz, 0, "MHz") },
    { label: "throttling", value: (c) => {
      const reasons = c.power?.throttle_reasons ?? []
      return reasons.length ? <Pill tone="warn">{reasons.join(", ")}</Pill> : <Pill tone="ok">none</Pill>
    } },
    { group: "cold start" },
    { label: "build runtime", title: "loading every artifact and assembling the pipeline", value: (c) => fx(c.coldstart?.build_runtime_ms, 0, "ms") },
    { label: "· detector", value: (c) => fx(c.coldstart?.detector_load_ms, 0, "ms") },
    { label: "· model", value: (c) => fx(c.coldstart?.model_load_ms, 0, "ms") },
    { label: "first call", title: "why warmup is not optional", value: (c) => fx(c.coldstart?.first_call_ms, 0, "ms") },
  ]

  const inst = (c: Cell) => c.instruments ?? {}
  const INSTRUMENTS: Row<Cell>[] = [
    { label: "T1 wall clock", title: "host time around the call, synchronized", value: (c) => fx(inst(c).t1_wall_ms, 2, "ms") },
    { label: "T2 CUDA events", title: "the device’s own elapsed time", value: (c) => fx(inst(c).t2_cuda_event_ms, 2, "ms") },
    { label: "T3 CUPTI kernels", title: "device time actually spent in kernels", value: (c) => fx(inst(c).t3_cupti_device_ms, 2, "ms") },
    { label: "T4 bare model", title: "the artifact alone, outside this harness", value: (c) => fx(inst(c).t4_bare_model_ms, 2, "ms") },
    { label: "model calls / frame", title: "tiles or person crops per frame — T4 is compared per call", value: (c) => c.model_calls_per_frame ?? <Dash /> },
    { label: "spread", value: (c) => {
      const s = inst(c).spread_pct
      return s == null ? <Dash /> : <Pill tone={inst(c).disagree ? "warn" : "ok"}>{s.toFixed(0)}%</Pill>
    } },
  ]

  // Stages: rows from the data, in the order they first appear.
  const staged = ok.filter((c) => (c.stages ?? []).length)
  const seen: { id: string; label: string; depth: number }[] = []
  staged.forEach((c) => (c.stages ?? []).forEach((s) => {
    if (!seen.some((r) => r.id === s.id)) seen.push({ id: s.id, label: s.label, depth: s.depth ?? 0 })
  }))
  const STAGES: Row<Cell>[] = [
    ...seen.map((row): Row<Cell> => ({
      label: row.label,
      indent: row.depth,
      value: (c) => {
        const s = (c.stages ?? []).find((x) => x.id === row.id)
        if (!s || s.ms == null) return <Pill>{s ? s.coverage : "absent"}</Pill>
        const calls = s.calls_per_frame && s.calls_per_frame !== 1 ? ` ×${s.calls_per_frame}` : ""
        return (
          <span className="inline-block min-w-28">
            {fx(s.ms, 2, "ms")} <span className="text-graphite-400">{s.pct == null ? "" : `${s.pct.toFixed(1)}%`}{calls}</span>
            <ShareBar pct={s.pct} muted={s.coverage === "residual"} />
          </span>
        )
      },
    })),
    { label: "stage-pass total", value: (c) => fx(c.stage_pass_total_ms, 2, "ms") },
    { label: "instrumentation overhead", title: "the synchronizes the stage pass adds; the headline latency above does not pay it", value: (c) => fx(c.instrumentation_overhead_ms, 2, "ms") },
  ]
  const diag = staged[0]?.stage_diagnostics ?? {}
  const nsys = data.nsys ?? {}
  const warnings = data.warnings ?? []

  return (
    <div className="flex flex-col gap-8">
      <dl className="flex flex-wrap gap-1.5">
        {facts.map(([k, v]) => (
          <div key={k} className="flex items-baseline gap-1.5 rounded-[3px] border border-graphite-800 bg-graphite-900 px-2 py-1 text-[12.5px]">
            <dt className="label text-[11.5px] font-bold uppercase tracking-[0.06em] text-graphite-400">{k}</dt>
            <dd className="num text-graphite-50">{String(v)}</dd>
          </div>
        ))}
      </dl>

      {/* Caveats first: a contended run or a CPU fallback changes how every number below reads. */}
      {warnings.length > 0 && (
        <div role="note" className="rounded-md border border-state-warn/50 bg-state-warn/5 px-4 py-3 text-[13px]">
          <p className="label text-[13px] font-bold uppercase tracking-[0.05em] text-state-warn">Read these first</p>
          <ul className="mt-1.5 list-disc space-y-1 pl-5 text-graphite-50">{warnings.map((w) => <li key={w}>{w}</li>)}</ul>
        </div>
      )}

      <Section title="Results" note="one column per sweep cell">
        {ok.length ? <MatrixTable rows={HEADLINE} columns={ok} head={(c) => cellLabel(c)} /> : <Note className="mt-0">Every cell failed. See the messages below.</Note>}
      </Section>

      {ok.length > 0 && (
        <Section title="Four instruments, and what they disagree about">
          <MatrixTable rows={INSTRUMENTS} columns={ok} head={(c) => cellLabel(c)} />
          {data.bare_model?.error && <Note>T4 unavailable ({data.bare_model.tool}): {data.bare_model.error}</Note>}
          {ok.map((c) => (c.instruments?.notes ?? []).length ? (
            <Note key={cellLabel(c)}><b className="text-graphite-200">{cellLabel(c)}</b> — {(c.instruments?.notes ?? []).join(" · ")}</Note>
          ) : null)}
        </Section>
      )}

      {staged.length > 0 && (
        <Section title="Where the frame budget goes">
          <MatrixTable rows={STAGES} columns={staged} head={(c) => cellLabel(c)} corner="stage" />
          <Note>
            Stage plan: <b className="text-graphite-200">{diag.plan_source || "?"}</b>
            {diag.probes_absent?.length ? <> · not present in this bundle: {diag.probes_absent.join(", ")}</> : null}
          </Note>
        </Section>
      )}

      {(nsys.available || (nsys.reason && nsys.reason !== "not requested")) && (
        <Section title="Kernel profile" note="Nsight Systems">
          {nsys.available ? (
            <div className="flex flex-col gap-3">
              <Note className="mt-0">
                Captured on batch <span className="num">{nsys.profiled_cell?.batch}</span> over <span className="num">{nsys.profiled_cell?.calls}</span> call(s),
                in a separate child process after every timed pass, so it perturbs nothing above. <span className="num">{nsys.kernel_count}</span> distinct
                kernels, <span className="num">{fx(nsys.kernel_total_ms, 2, "ms")}</span> of device time in total.
              </Note>
              {nsysUrl && (
                <Note className="mt-0">
                  Full timeline: <a className="text-fluoro underline-offset-4 hover:underline" href={classicUrl(nsysUrl)}>download {nsys.report_file}</a> and open it in the
                  Nsight Systems GUI. The per-kernel CSVs sit beside it in <span className="num">{nsys.directory}</span>.
                </Note>
              )}
              {(nsys.kernels ?? []).length > 0 && <KernelTable rows={nsys.kernels!} unit="kernel" />}
              {(nsys.memory ?? []).length > 0 && <><Note className="mt-1">Host↔device transfers:</Note><KernelTable rows={nsys.memory!} unit="operation" /></>}
              {(nsys.api ?? []).length > 0 && (
                <>
                  <Note className="mt-1">CUDA API calls (host side — a large <span className="num">cudaMemcpy</span> or <span className="num">cudaStreamSynchronize</span> share is the same story the stage table tells):</Note>
                  <KernelTable rows={nsys.api!} unit="call" />
                </>
              )}
              {nsys.counters && <Note className="mt-0">{nsys.counters}</Note>}
              {nsys.version && <Note className="mt-0 num">{nsys.version}</Note>}
            </div>
          ) : (
            <Note className="mt-0">Not captured: {nsys.reason}</Note>
          )}
        </Section>
      )}

      {failed.length > 0 && (
        <Section title="Cells that failed" note={`${failed.length}`}>
          <ul className="flex flex-col gap-1.5 text-[13px]">
            {failed.map((c, i) => (
              <li key={i} className="rounded-md border border-state-err/40 bg-state-err/5 px-3 py-2">
                <span className="num text-graphite-200">batch {c.batch} × {c.concurrency}</span>: <span className="whitespace-pre-wrap text-state-err">{c.error}</span>
              </li>
            ))}
          </ul>
        </Section>
      )}

      <div className="grid gap-8 xl:grid-cols-2">
        <Section title="Reading this page">
          <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-2 text-[13px]">
            {READING.map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="num text-graphite-50">{k}</dt>
                <dd className="text-muted-foreground">{v}</dd>
              </div>
            ))}
          </dl>
        </Section>
        <Section title="Known limitations">
          <ul className="flex list-disc flex-col gap-1.5 pl-5 text-[13px] text-muted-foreground marker:text-graphite-600">
            {LIMITS.map((l, i) => <li key={i}>{l}</li>)}
          </ul>
        </Section>
      </div>
    </div>
  )
}

function KernelTable({ rows, unit }: { rows: KernelRow[]; unit: string }) {
  return (
    <div className="overflow-x-auto rounded-md border border-graphite-800">
      <table className="w-full min-w-[620px] border-collapse text-[13px]">
        <thead className="bg-graphite-900">
          <tr className="label text-[12.5px] font-semibold uppercase tracking-[0.04em] text-graphite-400">
            <th className="px-3 py-2 text-left font-semibold">{unit}</th>
            <th className="w-40 px-3 py-2 text-right font-semibold">share</th>
            <th className="px-3 py-2 text-right font-semibold">total</th>
            <th className="px-3 py-2 text-right font-semibold">count</th>
            <th className="px-3 py-2 text-right font-semibold">avg</th>
            <th className="px-3 py-2 text-right font-semibold">median</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-t border-graphite-850 hover:bg-graphite-900">
              <td title={r.full_name} className="max-w-[42ch] truncate px-3 py-1.5 font-mono text-[12.5px] text-graphite-200">{r.name}</td>
              <td className="num px-3 py-1.5 text-right">{fx(r.time_pct, 1, "%")}<ShareBar pct={r.time_pct} /></td>
              <td className="num px-3 py-1.5 text-right">{fx(r.total_ms, 2, "ms")}</td>
              <td className="num px-3 py-1.5 text-right">{r.instances ?? <Dash />}</td>
              <td className="num px-3 py-1.5 text-right">{fx(r.avg_us, 1, "µs")}</td>
              <td className="num px-3 py-1.5 text-right">{fx(r.med_us, 1, "µs")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const READING: [string, React.ReactNode][] = [
  ["latency vs throughput", "Two separate loops. Latency synchronizes every call, which is what makes a sample mean anything; throughput does not, because the synchronize destroys the pipelining that sets it. They are not convertible into each other."],
  ["T1 ≈ T2", "GPU-bound: the host adds nothing."],
  ["T1 ≫ T2", "Host-bound. The stage table names the stage."],
  ["T3 ≪ T2", "The device is idle inside the call — launch overhead, sync bubbles, or a swarm of tiny kernels."],
  ["T4", "The model artifact timed by a separate harness (polygraphy for an engine, a bare onnxruntime session for ONNX), compared per model call so a tiling pipeline does not read as wrapper overhead."],
  ["kernel profile", <>Opt-in. A separate child process re-runs one cell under Nsight Systems, so it costs an extra capture and perturbs none of the numbers above. It answers <i>which kernels</i>, where the stage table answers <i>which stage</i>.</>],
  ["coverage", <><span className="num text-graphite-200">direct</span> a wrapped call; <span className="num text-graphite-200">residual</span> a parent minus its measured children; <span className="num text-graphite-200">unavailable</span> this bundle’s vendored runtime has no such call — not zero, unknown.</>],
  ["Δmem at load", <>What holding this bundle costs. Per-process, from NVML. <span className="num text-graphite-200">torch peak</span> beside it is partial by construction.</>],
]

const LIMITS: React.ReactNode[] = [
  "GPU utilization is per-process kernel time, not SM or tensor-core occupancy. Occupancy needs GPU performance counters, which need CAP_SYS_ADMIN — the trainer container is unprivileged, so the Nsight pass captures a trace (which it can) and never asks for counters (which would fail the whole capture).",
  <>With the Nsight pass this page says which stage <i>and</i> which kernel. It still does not say why a kernel is slow inside itself — that is Nsight Compute (<span className="num">ncu</span>), and out of scope here.</>,
  "The Nsight pass runs once per benchmark, on the first cell, not once per cell — a capture is expensive and the kernel mix does not vary much with batch size. The profiled cell is named above the table.",
  "Device peak memory is whole-device and so includes any co-tenant; the per-process figure is the load delta.",
  <>The stage pass synchronizes at each boundary, so its total exceeds the headline latency. Read stage <i>shares</i>, not stage absolutes.</>,
  "Concurrency loads one full copy of the bundle per stream, so the memory cost is real and linear; it is not a shared-context measurement.",
  "An ONNX bundle runs one image per session call regardless of batch size, so on ONNX a larger batch only ever moves the person detector.",
]
