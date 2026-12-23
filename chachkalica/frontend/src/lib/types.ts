export type Me = {
  username: string
  is_superuser: boolean
  sections: { slug: string; name: string }[]
  section: string | null
  classic: string
}

export type NavResource = { key: string; label: string; group: string | null }
export type NavArea = { slug: string; label: string; resources: NavResource[]; links: { label: string; href: string }[] }

export type Ref = { label: string; ref: string; pk: string | number }
export type Cell = {
  value?: unknown
  text?: string | null
  href?: string | null
  status?: string | null
  ref?: Ref
}
export type ColumnKind = "text" | "bool" | "number" | "datetime" | "ref" | "status"
export type Column = {
  name: string; label: string; kind: ColumnKind; sortable?: boolean; order_index?: number
  /** A button the admin puts in this column's header, e.g. "Re-check" over Duplicates. */
  header_action?: { action: string; label: string; title: string; all_when_none: boolean }
}
export type Row = { pk: string | number; label: string; cells: Record<string, Cell> }

export type ResourceList = {
  key: string
  verbose_name: string
  verbose_name_plural: string
  columns: Column[]
  rows: Row[]
  count: number
  total: number
  page: number
  pages: number
  per_page: number
  search_enabled: boolean
  filters: { title: string; choices: { label: string; selected: boolean; query: string }[] }[]
  folders: null | {
    current: number | null
    showing_all: boolean
    searching_all: boolean
    searching_subtree: boolean
    /** Breadcrumb: top-level folder first, the open folder last. */
    path: { id: number; name: string }[]
    /** Subfolders of the open folder (top-level folders at the root). */
    items: { id: number; name: string; count: number }[]
    /** Every folder, depth-first, for move pickers. */
    tree: {
      id: number; name: string; parent: number | null; depth: number; label: string; count: number
      can_hold_current: boolean
    }[]
  }
  actions: { name: string; label: string; group?: string }[]
  can_add: boolean
  native_form?: boolean
  classic: string
  query: { q: string; o: string; p: string; folder: string }
}

export type ResourceDetail = {
  key: string
  pk: string | number
  label: string
  verbose_name: string
  status: string | null
  fieldsets: { title: string | null; fields: (Column & { cell: Cell })[] }[]
  inlines: { title: string; columns: Column[]; rows: Row[] }[]
  actions: { name: string; label: string; group?: string }[]
  classic: string
  classic_list: string
  can_change?: boolean
  native_form?: boolean
}

export type Job = {
  key: string
  route_key: string
  route_pk: string | number
  pk: string | number
  area: string
  kind: string
  label: string
  status: string | null
  done: number | null
  total: number | null
  error: string
  error_summary: string
  created_at: string | null
  started_at: string | null
  finished_at: string | null
}

export type Overview = {
  generated_at: string
  live: Job[]
  failed: Job[]
  finished: Job[]
  counts: Record<string, { kind: string; area: string; live: number; failed_7d: number; done_7d: number }>
  timeline: { kind: string; area: string; route_key: string; route_pk: string | number; label: string; status: string; at: string; seconds: number | null }[]
  daily: { day: string; done: number; failed: number }[]
  infra: { key: string; area: string; label: string; items: { pk: number; label: string; status: string }[] }[]
}

export type Epoch = Record<string, number | string | boolean | null> & { epoch: number }
export type TrainingLive = {
  pk: number
  label: string
  status: string
  total_epochs: number | null
  experiment: string | null
  experiment_pk: number | null
  created_at: string | null
  started_at: string | null
  finished_at: string | null
  last_error: string
  runs: { run_name: string; epochs: Epoch[]; has_hard_images: boolean; hard_image_count: number; query: string }[]
  results: {
    pk: number
    run_name: string
    arch: string
    dataset: string
    best_epoch: number | null
    best_loss: number | null
    error: string
    val: Record<string, unknown>
    test: Record<string, unknown>
  }[]
  classic_report: string
  classic: string
}

export type ActionResult = {
  ok: boolean
  messages?: { level: string; text: string }[]
  redirect?: string
  /** A console page that answers this action itself (see nativeActionRoute). */
  native?: string
  /** Open the console's delete dialog instead (DeleteDialog). */
  delete?: boolean
  classic_form?: { url: string; action: string; ids: string[] }
  form?: import("@/components/data/ActionForm").ParsedForm
}

export type SummaryPoint = { pk: string | number; label: string; value: number; status: string | null }
export type EvalCell = {
  model: string; dataset: string; pk: string | number; status: string | null
  map50: number | null; map50_95: number | null; precision: number | null; recall: number | null; runs: number
  /** The eval's own console page (base eval / pipeline run), when the row is a combined-eval row. */
  to?: string
  /** The rest of console/eval_metrics.py dataset_metrics (f1, p_at_r95, fppi, …). */
  [metric: string]: unknown
}
export type VideoCell = {
  model: string; dataset: string; pk: number; status: string | null; runs: number; has_results: boolean
}
export type VlmCell = {
  model: string; dataset: string; pk: number; status: string | null; runs: number; to: string
  values: Record<string, number | null>
}
export type SummaryView =
  | { type: "eval_matrix"; cells: EvalCell[]; parts?: Record<string, string[]> }
  | { type: "vlm_matrix"; cells: VlmCell[]; parts?: Record<string, string[]> }
  | { type: "video_matrix"; cells: VideoCell[]; parts?: Record<string, string[]> }
  | { type: "model_stages"; lanes: { stage: string; models: { pk: number; label: string; arch: string; map50: number | null; map50_95: number | null; created_at: string }[] }[] }
  | { type: "run_timeline"; runs: { pk: number; label: string; status: string; created_at: string; started_at: string | null; finished_at: string | null }[] }
  | { type: "dataset_sizes"; datasets: { pk: number; label: string; images: number | null; has_labels: boolean; dup_status: string }[] }
  | { type: "gpu_pool"; paused: boolean; use_local_gpu: boolean; slots: GpuSlot[]; queue: GpuPoolJob[]; waiting: number }

export type GpuPoolJob = {
  id: number; kind: string; label: string; status: string; row_status: string | null; resets: number
  priority: number; position: number | null; pin: string | null; min_vram_gb: number | null
  created_at: string | null; started_at: string | null
}
export type GpuSlot = {
  key: string; name: string; gpu_name: string; vram_mb: number | null; usable: boolean; reason: string
  external_busy: boolean; local: boolean; job: GpuPoolJob | null
}

export type Summary = {
  total: number
  status: null | { column: string; label: string; counts: { status: string; count: number }[]; derived: boolean }
  activity: null | { field: string; since: string; days: number; window_start?: string | null; series: { day: string; counts: Record<string, number> }[] }
  /** Set when the pictures are narrowed to a ``_since`` window. */
  window?: null | { since: string; count: number }
  facets: { name: string; label: string; items: { label: string; count: number; param: string; value: string }[] }[]
  metrics: { name: string; label: string; points: SummaryPoint[] }[]
  view: SummaryView | null
  /** Eval lists only: whether "stale" is being worked out (``?_stale=1``). Off by default: it walks every dataset on the data machine. */
  stale_check?: "on" | "off"
  /** Eval lists: the datasets checked one by one (``?_stale=<dataset>``) while not all are. */
  stale_datasets?: string[]
}
