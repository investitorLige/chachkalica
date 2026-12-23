// Types and URL helpers for the dataset pages (label previewer, analytics).

export type LabelsContext = {
  dataset: { pk: number; name: string }
  label_source: string
  annotator: number | null
  explicit_labels_path: string
  sources: { value: string; label: string }[]
  annotators: { pk: number; username: string; labels: number }[]
  has_source_labels: boolean
  has_labels: boolean
  label_dir: string
  problem: string
  classes: string[]
  tag_sets: string[]
  tag_names: string[]
  images: string[]
  /** Objects per image; 0 = empty label file (background), -1 = no label file. */
  counts: number[]
  urls: { data: string; image: string; classic: string }
}

export type Shape = {
  class_id: number
  class_name: string
  kind: "box" | "polygon"
  bbox: { cx: number; cy: number; w: number; h: number }
  polygon: number[]
  tags?: Record<string, unknown>
}

export type Frame = {
  shapes: Shape[]
  frame_tags: Record<string, unknown>
  image: string
  width: number | null
  height: number | null
  index: number
  count: number
}

export type AnalyticsReport = {
  dataset: { pk: number; name: string }
  summary: {
    image_count: number
    labeled_images: number
    unlabeled_images: number
    labeled_pct: number
    total_regions: number
    class_count: number
    unused_classes: string[]
    avg_regions_per_labeled_image: number
    median_regions_per_labeled_image: number
    max_regions_per_image: number
    crowded_images: number
    crowded_min: number
    empty_images: number
    bbox_regions: number
    polygon_regions: number
  }
  rows: { name: string; color: string; region_count: number; region_pct: number; image_count: number; image_pct: number; avg_size_pct: number }[]
  size_dist: { label: string; count: number; pct: number; color: string }[]
  image_size_dist: { label: string; count: number; pct: number }[]
  readable_images: number
  unreadable_images: number
  quality: {
    orphan_label_files: number
    orphan_examples: string[]
    empty_label_files: number
    invalid_class_regions: number
    out_of_bounds_boxes: number
    zero_area_boxes: number
    issue_total: number
  }
}

export type Analytics = { reports: AnalyticsReport[]; skipped: string[]; errors: string[]; fix_url: string }

/**
 * Class colours, by class index. The same twelve the analytics report and the
 * classic donut use (fleet/services/analytics.py _PALETTE), so a class keeps
 * its colour between the previewer and the analytics page.
 */
export const CLASS_PALETTE = [
  "#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2",
  "#db2777", "#65a30d", "#ea580c", "#0d9488", "#4f46e5", "#9333ea",
]
export const classColor = (id: number) => CLASS_PALETTE[((id % CLASS_PALETTE.length) + CLASS_PALETTE.length) % CLASS_PALETTE.length]

/** The query that picks the label source, shared by the shell and the per-image data. */
export function sourceQuery(p: URLSearchParams): URLSearchParams {
  const q = new URLSearchParams()
  for (const k of ["label_source", "annotator", "explicit_labels_path"]) {
    const v = p.get(k)
    if (v) q.set(k, v)
  }
  return q
}

export function imageUrl(ctx: LabelsContext, name: string, width?: number) {
  const q = new URLSearchParams({ dataset: String(ctx.dataset.pk), name })
  if (width) q.set("w", String(width))
  return `${ctx.urls.image}?${q}`
}

export function formatAnswer(v: unknown): string {
  if (Array.isArray(v)) return v.join(", ")
  if (v === null || v === undefined || v === "") return "—"
  return String(v)
}
