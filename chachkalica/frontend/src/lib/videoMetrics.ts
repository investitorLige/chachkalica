import { api } from "@/lib/api"

/**
 * `/api/video-evals/<pk>/metrics` never scores in the web process: a run not
 * scored yet answers `{pending: true}` (202) while the metrics worker scores
 * it — one at a time, since a big test set needs >12 GB. Poll until it lands.
 */
export type Pending = { pending: true; reason?: string }

export const isPending = (d: unknown): d is Pending =>
  !!d && typeof d === "object" && (d as Pending).pending === true

/** Not scored, and not asked to be: scoring reads every prediction file of the run off the data machine. */
export type Unscored = { unscored: true }

export const isUnscored = (d: unknown): d is Unscored =>
  !!d && typeof d === "object" && (d as Unscored).unscored === true

/** Ask the metrics worker to score ``pk`` (the matrix's "Score" button). */
export const scoreVideoEval = (pk: number | string) => api.get<unknown>(`/api/video-evals/${pk}/metrics?score=1`)

/** ``score: false`` (the matrix): read stored scores only, never queue scoring. */
export function videoMetricsQuery<T>(pk: number | string, { score = true }: { score?: boolean } = {}) {
  return {
    queryKey: ["video-eval-metrics", typeof pk === "string" ? Number(pk) : pk, score ? "score" : "stored"],
    queryFn: () => api.get<T | Pending | Unscored>(`/api/video-evals/${pk}/metrics${score ? "" : "?score=0"}`),
    staleTime: 5 * 60_000,
    // Pending: the whole run is being scored. alert_by_conf_pending: its scores
    // are served while the worker adds the per-confidence alert rules.
    refetchInterval: (q: { state: { data?: unknown } }) =>
      isPending(q.state.data) ? 15_000
        : (q.state.data as { alert_by_conf_pending?: boolean } | undefined)?.alert_by_conf_pending ? 30_000
        : false,
  }
}
