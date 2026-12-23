// Small pieces shared by the dataset viewers (duplicate review, overlap resolve).

import { useState } from "react"
import { ArrowUpRight, ChevronDown, ChevronRight } from "lucide-react"
import { cn } from "@/lib/utils"
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"

export function SectionTitle({ children, sub, className }: { children: React.ReactNode; sub?: React.ReactNode; className?: string }) {
  return (
    <h2 className={cn("label mb-3 text-[14px] font-bold uppercase tracking-[0.05em]", className)}>
      {children}
      {sub !== undefined && <span className="ml-2 text-[12px] font-normal normal-case tracking-normal text-muted-foreground">{sub}</span>}
    </h2>
  )
}

export const Note = ({ children, className }: { children: React.ReactNode; className?: string }) => (
  <p className={cn("mt-2 max-w-[78ch] text-[12.5px] text-muted-foreground", className)}>{children}</p>
)

/** A section that opens and closes, its header carrying the count. */
export function Disclosure({ title, count, defaultOpen = false, children }: {
  title: string; count?: React.ReactNode; defaultOpen?: boolean; children: React.ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className="border-t border-graphite-800">
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}
        className="flex w-full items-center gap-2 py-2.5 text-left text-[13px] text-graphite-200 hover:text-foreground">
        {open ? <ChevronDown className="size-4" /> : <ChevronRight className="size-4" />}
        <span className="label font-semibold uppercase tracking-[0.04em]">{title}</span>
        {count !== undefined && <span className="num text-muted-foreground">{count}</span>}
      </button>
      {open && <div className="pb-4">{children}</div>}
    </div>
  )
}

/** One dataset image as a thumbnail; click opens it full size. */
export function Thumb({ src, full, name, size, keep, dim, caption = true, onOpen }: {
  src: string; full: string; name: string; size: number; keep?: boolean; dim?: boolean; caption?: boolean
  onOpen: (img: { src: string; name: string }) => void
}) {
  return (
    <figure className="m-0" style={{ width: size }}>
      <button type="button" onClick={() => onOpen({ src: full, name })} title={`Open ${name} full size`}
        className={cn("block overflow-hidden rounded-[3px] border bg-black outline-none focus-visible:ring-2 focus-visible:ring-ring",
          keep ? "border-state-ok" : "border-graphite-800 hover:border-graphite-400", dim && "opacity-35")}
        style={{ width: size, height: size }}>
        <img loading="lazy" alt={name} src={src} className="size-full object-contain" />
      </button>
      {caption && <figcaption className="num mt-1 break-all text-[11px] leading-snug text-muted-foreground">{name}</figcaption>}
    </figure>
  )
}

export function Lightbox({ img, onClose }: { img: { src: string; name: string } | null; onClose: () => void }) {
  return (
    <Dialog open={!!img} onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="max-w-[min(96vw,1400px)] gap-2 p-3 sm:max-w-[min(96vw,1400px)]">
        <DialogTitle className="num truncate pr-8 text-[13px] font-normal">{img?.name}</DialogTitle>
        <DialogDescription className="sr-only">The image at full size.</DialogDescription>
        {img && <img src={img.src} alt={img.name} className="max-h-[80vh] w-full rounded-[3px] bg-black object-contain" />}
        {img && (
          <a href={img.src} target="_blank" rel="noopener" className="flex w-fit items-center gap-1 text-[12.5px] text-muted-foreground hover:text-foreground">
            Open the file <ArrowUpRight className="size-3.5" />
          </a>
        )}
      </DialogContent>
    </Dialog>
  )
}

export function Banner({ tone = "info", children }: { tone?: "info" | "warn" | "err"; children: React.ReactNode }) {
  return (
    <div className={cn("mb-4 rounded-md border bg-graphite-900 px-4 py-3 text-[13px]",
      tone === "err" ? "border-state-err/40 text-state-err" : tone === "warn" ? "border-state-warn/40 text-state-warn" : "border-graphite-800 text-graphite-200")}>
      {children}
    </div>
  )
}
