import { useQuery } from "@tanstack/react-query"
import { api, getSection } from "./api"
import type { Me, NavArea } from "./types"

export function useMe() {
  return useQuery({ queryKey: ["me", getSection()], queryFn: () => api.get<Me>("/api/me"), staleTime: 60_000 })
}

export function useNav() {
  return useQuery({
    queryKey: ["nav", getSection()],
    queryFn: () => api.get<{ areas: NavArea[] }>("/api/nav").then((d) => d.areas),
    staleTime: 5 * 60_000,
  })
}

export function areaFor(areas: NavArea[] | undefined, key: string): string | null {
  if (!areas) return null
  for (const a of areas) if (a.resources.some((r) => r.key === key)) return a.slug
  return null
}

export function resourceLabel(areas: NavArea[] | undefined, key: string): string | null {
  if (!areas) return null
  for (const a of areas) {
    const r = a.resources.find((x) => x.key === key)
    if (r) return r.label
  }
  return null
}

export const routes = {
  list: (area: string, key: string) => `/${area}/${key}`,
  detail: (area: string, key: string, pk: string | number) => `/${area}/${key}/${encodeURIComponent(String(pk))}`,
  add: (area: string, key: string) => `/${area}/${key}/new`,
  edit: (area: string, key: string, pk: string | number) => `/${area}/${key}/${encodeURIComponent(String(pk))}/edit`,
}

/** Map a classic admin URL to its console route when the console has one. */
export function consoleRouteForClassic(href: string, areas: NavArea[] | undefined): string | null {
  // Tag analytics has its own console page; every eval list links to it.
  const ta = href.match(/^\/admin\/(?:s\/[^/]+\/)?eval_pipelines\/combinedeval\/tag-analytics\/\?(.*)$/)
  if (ta) return `/tag-analytics?${ta[1]}`
  const dr = href.match(/^\/admin\/(?:s\/[^/]+\/)?eval_pipelines\/combinedeval\/tag-analytics\/drivers\/\?(.*)$/)
  if (dr) return `/drivers?${dr[1]}`
  // The dataset label viewer (and its per-dataset entry) have console pages too.
  const pv = href.match(/^\/admin\/(?:s\/[^/]+\/)?fleet\/dataset\/dataset-preview\/\?(.*)$/)
  if (pv) {
    const q = new URLSearchParams(pv[1])
    const ds = q.get("dataset")
    q.delete("dataset")
    if (ds) return `/datasets/labels/${ds}${q.toString() ? `?${q}` : ""}`
  }
  // Video eval alerts & false alarms.
  const va = href.match(/^\/admin\/(?:s\/[^/]+\/)?videos\/videoevalrun\/(\d+)\/analytics\/(\?.*)?$/)
  if (va) return `/video-evals/${va[1]}${va[2] ?? ""}`
  const vw = href.match(/^\/admin\/(?:s\/[^/]+\/)?videos\/videoevalrun\/(\d+)\/watch\/(?:\?.*)?$/)
  if (vw) return `/video-evals/${vw[1]}/watch`
  // A dataset's duplicates verdict (the Duplicates badge on the Datasets list).
  const dp = href.match(/^\/admin\/(?:s\/[^/]+\/)?fleet\/dataset\/(\d+)\/duplicates\/(?:\?.*)?$/)
  if (dp) return `/datasets/duplicates/${dp[1]}`
  const cs = href.match(/^\/admin\/(?:s\/[^/]+\/)?fleet\/dataset\/(\d+)\/consensus\/(?:\?.*)?$/)
  if (cs) return `/datasets/consensus/${cs[1]}`
  const lb = href.match(/^\/admin\/(?:s\/[^/]+\/)?fleet\/dataset\/(\d+)\/label-backups\/(?:\?.*)?$/)
  if (lb) return `/datasets/label-backups/${lb[1]}`
  // Video, inference and VLM players, segments, camera live, video eval compare.
  const vp = href.match(/^\/admin\/(?:s\/[^/]+\/)?videos\/video\/play\/\?(?:.*&)?video=(\d+)/)
  if (vp) return `/play/video/${vp[1]}`
  const ip = href.match(/^\/admin\/(?:s\/[^/]+\/)?videos\/(?:inferencejob|marketingvideo)\/play\/\?(?:.*&)?job=(\d+)/)
  if (ip) return `/play/inference/${ip[1]}`
  const lp = href.match(/^\/admin\/(?:s\/[^/]+\/)?vlm\/vlmvideo\/play\/\?(?:.*&)?video=(\d+)/)
  if (lp) return `/play/vlm/${lp[1]}`
  const sg = href.match(/^\/admin\/(?:s\/[^/]+\/)?videos\/video\/(\d+)\/segments\/(?:\?.*)?$/)
  if (sg) return `/video-segments/${sg[1]}`
  const bx = href.match(/^\/admin\/(?:s\/[^/]+\/)?videos\/video\/(\d+)\/boxes\/(?:\?.*)?$/)
  if (bx) return `/video-boxes/${bx[1]}`
  const plb = href.match(/^\/admin\/(?:s\/[^/]+\/)?fleet\/project\/(\d+)\/label\/(?:\?.*)?$/)
  if (plb) return `/label/${plb[1]}`
  const cl = href.match(/^\/admin\/(?:s\/[^/]+\/)?cameras\/camera\/live\/\?(.*)$/)
  if (cl) { const q = new URLSearchParams(cl[1]); const c = q.get("camera"); if (c) return `/camera-live/${c}${q.get("annotated") === "1" ? "?annotated=1" : ""}` }
  const cmp = href.match(/^\/admin\/(?:s\/[^/]+\/)?videos\/videoevalrun\/compare\/\?(.*)$/)
  if (cmp) return `/video-evals/compare?${cmp[1]}`
  // Model preview, hard images, head to head.
  const mp = href.match(/^\/admin\/(?:s\/[^/]+\/)?training\/trainedmodel\/preview\/\?(.*)$/)
  if (mp) return `/models/preview?${mp[1]}`
  const hi = href.match(/^\/admin\/(?:s\/[^/]+\/)?(?:training\/trainedmodel|eval_pipelines\/combinedeval)\/hard-images\/\?(.*)$/)
  if (hi) return `/hard-images?${hi[1]}`
  const hh = href.match(/^\/admin\/(?:s\/[^/]+\/)?eval_pipelines\/combinedeval\/compare-two\/\?(.*)$/)
  if (hh) return `/evals/head-to-head?${hh[1]}`
  // Benchmark reports, VLM run report / review, GenAug build report.
  const bb = href.match(/^\/admin\/(?:s\/[^/]+\/)?benchmarks\/bundlebenchmark\/report\/\?(?:.*&)?run=(\d+)/)
  if (bb) return `/benchmarks/report/${bb[1]}`
  const bc = href.match(/^\/admin\/(?:s\/[^/]+\/)?benchmarks\/bundlebenchmark\/compare\/\?(.*)$/)
  if (bc) return `/benchmarks/compare?${bc[1]}`
  const vr = href.match(/^\/admin\/(?:s\/[^/]+\/)?vlm\/vlmdatasetrun\/report\/\?(.*)$/)
  if (vr) { const q = new URLSearchParams(vr[1]); const run = q.get("run"); if (run) return `/vlm/runs/${run}${q.get("only") === "mismatches" ? "?only=mismatches" : ""}` }
  const vc = href.match(/^\/admin\/(?:s\/[^/]+\/)?vlm\/vlmcorrectionrun\/review\/\?(?:.*&)?run=(\d+)/)
  if (vc) return `/vlm/reviews/${vc[1]}`
  const gb = href.match(/^\/admin\/(?:s\/[^/]+\/)?genaug\/augbuild\/report\/\?(?:.*&)?build=(\d+)/)
  if (gb) return `/genaug/builds/${gb[1]}`
  // A synthetic run's report (the Synthetic area's run list links here).
  const sr = href.match(/^\/admin\/(?:s\/[^/]+\/)?synthgen\/synthrun\/report\/(\d+)\/?$/)
  if (sr) return `/synth/runs/${sr[1]}`
  // A launched generation or scoring (the Generate / Score lists link here).
  const sj = href.match(/^\/admin\/(?:s\/[^/]+\/)?synthgen\/(?:generationjob|scoringjob)\/job\/(\d+)\/?$/)
  if (sj) return `/synth/jobs/${sj[1]}`
  // Training run report, crop review, dataset inference report (classic ?run=N pages).
  const lr = href.match(/^\/admin\/(?:s\/[^/]+\/)?training\/(?:trainingrun|finetuningrun)\/report\/\?(.*)$/)
  if (lr) { const q = new URLSearchParams(lr[1]); const r = q.get("run"); if (r) return `/training/report/${r}` }
  const cr = href.match(/^\/admin\/(?:s\/[^/]+\/)?training\/(?:trainingrun|finetuningrun)\/crop-review\/\?(.*)$/)
  if (cr) { const q = new URLSearchParams(cr[1]); const r = q.get("run"); q.delete("run"); if (r) return `/training/crops/${r}${q.toString() ? `?${q}` : ""}` }
  const ir = href.match(/^\/admin\/(?:s\/[^/]+\/)?fleet\/datasetinferencerun\/report\/\?(.*)$/)
  if (ir) { const q = new URLSearchParams(ir[1]); const r = q.get("run"); q.delete("run"); if (r) return `/datasets/inference/${r}${q.toString() ? `?${q}` : ""}` }
  const pl = href.match(/^\/admin\/(?:s\/[^/]+\/)?fleet\/dataset\/(\d+)\/preview-labels\/$/)
  if (pl) return `/datasets/labels/${pl[1]}`
  // Add forms (e.g. "add another" links on the classic pages) open the native form.
  const ad = href.match(/^\/admin\/(?:s\/[^/]+\/)?([a-z_]+)\/([a-z_]+)\/add\/(\?.*)?$/)
  if (ad) {
    const area = areaFor(areas, `${ad[1]}.${ad[2]}`)
    if (area) return `${routes.add(area, `${ad[1]}.${ad[2]}`)}${ad[3] ?? ""}`
  }
  const m = href.match(/^\/admin\/(?:s\/[^/]+\/)?([a-z_]+)\/([a-z_]+)\/(?:([^/]+)\/change\/)?(?:\?.*)?$/)
  if (!m) return null
  const [, app, model, pk] = m
  const key = `${app}.${model}`
  const area = areaFor(areas, key)
  if (!area) return null
  return pk ? routes.detail(area, key, decodeURIComponent(pk)) : routes.list(area, key)
}

/**
 * Actions the console answers with its own page instead of running them:
 * they only open a viewer, so there is nothing to submit.
 */
export function nativeActionRoute(resourceKey: string, action: string, ids: (string | number)[]): string | null {
  if (resourceKey.startsWith("eval_pipelines.") && action === "analyze_selected" && ids.length)
    return `/evals/compare?resource=${resourceKey}&ids=${ids.map((i) => encodeURIComponent(String(i))).join(",")}`
  if (ids.length === 1) {
    if ((resourceKey === "videos.video" || resourceKey === "vlm.vlmvideo") && action === "play_video")
      return resourceKey === "videos.video" ? `/play/video/${ids[0]}` : `/play/vlm/${ids[0]}`
    if (resourceKey === "cameras.camera" && action === "view_live_stream") return `/camera-live/${ids[0]}`
    if (resourceKey === "videos.videoevalrun" && action === "watch_predictions") return `/video-evals/${ids[0]}/watch`
  }
  if (resourceKey === "videos.videoevalrun" && action === "compare_two_runs" && ids.length === 2)
    return `/video-evals/compare?ids=${ids.join(",")}`
  if (resourceKey === "training.runresult" && action === "show_best_epoch_stats" && ids.length === 1) return `/training/best-epoch/${ids[0]}`
  if ((resourceKey === "training.trainingrun" || resourceKey === "training.finetuningrun") && ids.length === 1) {
    if (action === "live_training_report") return `/training/report/${ids[0]}`
    if (action === "review_crops") return `/training/crops/${ids[0]}`
  }
  if (resourceKey !== "fleet.dataset" || !ids.length) return null
  if (action === "preview_labels" && ids.length === 1) return `/datasets/labels/${ids[0]}`
  if (action === "analyze_selected") return `/datasets/analytics?ids=${ids.join(",")}`
  if (action === "check_duplicate_images") return `/datasets/duplicates-review?ids=${ids.join(",")}`
  if (action === "check_overlapping_images" && ids.length >= 2) return `/datasets/overlaps?ids=${ids.join(",")}`
  if (action === "merge_selected" && ids.length >= 2) return `/datasets/merge?ids=${ids.join(",")}`
  if (action === "label_backups" && ids.length === 1) return `/datasets/label-backups/${ids[0]}`
  return null
}
