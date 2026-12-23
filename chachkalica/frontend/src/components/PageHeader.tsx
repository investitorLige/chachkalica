import { Link } from "react-router"
import { ChevronRight } from "lucide-react"

export function PageHeader({
  title, crumbs, meta, actions,
}: {
  title: React.ReactNode
  crumbs?: { label: string; to?: string }[]
  meta?: React.ReactNode
  actions?: React.ReactNode
}) {
  return (
    <div className="mb-5 flex flex-wrap items-end gap-x-6 gap-y-3">
      <div className="min-w-0 flex-1">
        {/* A one-item trail with no link would be a label over the heading, not navigation. */}
        {crumbs && crumbs.some((c) => c.to) && (
          <nav aria-label="Breadcrumb" className="mb-1.5 flex items-center gap-1 text-[13px] text-muted-foreground">
            {crumbs.map((c, i) => (
              <span key={i} className="flex items-center gap-1">
                {i > 0 && <ChevronRight className="size-3.5" aria-hidden />}
                {c.to ? <Link to={c.to} className="hover:text-foreground">{c.label}</Link> : <span>{c.label}</span>}
              </span>
            ))}
          </nav>
        )}
        <h1 className="label text-balance text-[26px] font-bold leading-tight tracking-[-0.005em]">{title}</h1>
        {meta && <div className="mt-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[13px] text-muted-foreground">{meta}</div>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  )
}
