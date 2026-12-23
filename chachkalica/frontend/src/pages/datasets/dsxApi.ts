// Types and helpers for the dataset viewers (console/datasets_viewers.py):
// duplicate review, overlap resolve, consensus report, label backups.

import type { QueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { classicUrl } from "@/lib/api"

export type Msg = { level: string; text: string }
export type ViewerDataset = { pk: number; name: string; keep: boolean; local: boolean }
export type ViewerUrls = { image: string; changelist: string }

/** duplicate_levels(): groups at every whole number of differing bits. */
export type PairData = {
  names: string[]
  bits: number
  levels: Record<string, {
    pairs: number
    /** [lo_bits, hi_bits, keeper, duplicate, ...] as indices into names. */
    groups: number[][]
    /** Up to 200 pairs exactly this many bits apart. */
    sample: [number, number][]
  }>
}

export type DupReport = {
  dataset: ViewerDataset
  image_count: number
  duplicate_extra: number
  group_count: number
  has_pairs: boolean
  pair_data: PairData
}

export type DupReview = {
  reports: DupReport[]
  min_similarity: number
  default_similarity: number
  thumb_width: number
  urls: ViewerUrls
  messages: Msg[]
}

export type OverlapItem = { dataset: number; name: string; token: string }
export type OverlapGroup = { number: number; kind: "exact" | "near"; items: OverlapItem[] }

export type OverlapReview = {
  datasets: ViewerDataset[]
  pairs: {
    left: number; right: number; left_count: number; right_count: number
    exact_count: number; near_count: number; match_count: number
    matches: [string, string, "exact" | "near"][]
  }[]
  per_dataset: { pk: number; image_count: number; overlapping: number }[]
  group_count: number
  exact_group_count: number
  near_group_count: number
  copy_count: number
  extra_count: number
  groups: OverlapGroup[]
  hidden_group_count: number
  max_cards: number
  thumb_width: number
  origin: string
  match_rows: number
  urls: ViewerUrls
  messages: Msg[]
}

export type ConsensusRow = {
  image: string; index: number; contested: boolean; voters: number; agreement: number
  kept: number; dropped: number; ties: number; class_conflicts: number; group_boxes: number; tag_conflicts: number
}

export type ConsensusReport = {
  status: "running" | "error" | "done" | string
  participants?: string[]
  error?: string
  iou_threshold?: number
  generated_at?: string
  totals?: Partial<Record<"images" | "contested" | "kept" | "dropped" | "ties" | "class_conflicts" | "group_boxes" | "tag_conflicts" | "unlabeled", number>>
  pairs?: { a: string; b: string; both: number; agree: number; a_only: number; b_only: number; f1: number | null }[]
}

export type ConsensusCtx = {
  dataset: { pk: number; name: string }
  report: ConsensusReport | null
  contested: ConsensusRow[]
  contested_total: number
  label_files: number
  consensus_dir: string
  urls: { classic: string }
}

export type LabelBackup = { id: string; path: string; created: string; reason: string; label_files: number; has_tags: boolean }
export type BackupsCtx = { dataset: { pk: number; name: string }; backups: LabelBackup[]; urls: { classic: string } }

export function showMessages(messages: Msg[] | undefined, fallback?: string) {
  for (const m of messages ?? []) {
    if (m.level === "error") toast.error(m.text)
    else if (m.level === "warning") toast.warning(m.text)
    else toast.success(m.text)
  }
  if (!messages?.length && fallback) toast.success(fallback)
}

/** True when any message is a success/info (the classic handler queued something). */
export const anyOk = (messages: Msg[] | undefined) => (messages ?? []).some((m) => m.level !== "error" && m.level !== "warning")

/** After a prune: the duplicates verdict pages and the Datasets list are out of date. */
export function invalidateAfterPrune(qc: QueryClient, pks: (number | string)[]) {
  for (const pk of pks) qc.invalidateQueries({ queryKey: ["dataset-duplicates", String(pk)] })
  qc.invalidateQueries({ queryKey: ["resource", "fleet.dataset"] })
}

export function datasetImage(urls: ViewerUrls, dataset: number, name: string, width?: number) {
  const q = new URLSearchParams({ dataset: String(dataset), name })
  if (width) q.set("w", String(width))
  return `${classicUrl(urls.image)}?${q}`
}

/** The label previewer on an explicit labels folder (consensus output, a backup). */
export function explicitPreview(pk: number, dir: string, start?: number) {
  const q = new URLSearchParams({ label_source: "explicit", explicit_labels_path: dir })
  if (start !== undefined) q.set("start", String(start))
  return `/datasets/labels/${pk}?${q}`
}

export function parseIds(raw: string | null): string[] {
  return (raw ?? "").split(",").map((s) => s.trim()).filter((s) => /^\d+$/.test(s))
}

export const plural = (n: number, one = "", many = "s") => (n === 1 ? one : many)
