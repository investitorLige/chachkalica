import { toast } from "sonner"
import { cn } from "@/lib/utils"
import type { NBox } from "./trApi"

export function SectionTitle({ children, sub, className }: { children: React.ReactNode; sub?: React.ReactNode; className?: string }) {
  return (
    <h2 className={cn("label mb-3 text-[14px] font-bold uppercase tracking-[0.05em]", className)}>
      {children}
      {sub != null && <span className="ml-2 text-[12px] font-normal normal-case tracking-normal text-muted-foreground">{sub}</span>}
    </h2>
  )
}

export const Note = ({ children, className }: { children: React.ReactNode; className?: string }) => (
  <p className={cn("mt-2 max-w-[820px] text-[12.5px] text-muted-foreground", className)}>{children}</p>
)

/** One cell of a hairline-seamed tile strip; `muted` greys out a missing value. */
export function Tile({ value, label, headline, muted }: { value: React.ReactNode; label: React.ReactNode; headline?: boolean; muted?: boolean }) {
  return (
    <div className="bg-graphite-900 px-4 py-3">
      <div className={cn("num leading-none", headline ? "text-[24px]" : "text-[20px]", muted && "text-graphite-600")}>{value}</div>
      <div className="label mt-1.5 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{label}</div>
    </div>
  )
}

export function TileStrip({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={cn("grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-3", className)}>
      {children}
    </div>
  )
}

/** Normalized boxes drawn as percentage-positioned outlines over an image, so they track its size. */
export function BoxOverlay({ boxes, color, dashed }: { boxes: (NBox & { label?: string })[]; color: string; dashed?: boolean }) {
  return (
    <>
      {boxes.map((b, i) => (
        <div
          key={i}
          aria-hidden
          className="pointer-events-none absolute box-border"
          style={{
            left: `${(b.cx - b.w / 2) * 100}%`, top: `${(b.cy - b.h / 2) * 100}%`,
            width: `${b.w * 100}%`, height: `${b.h * 100}%`,
            border: `2px ${dashed ? "dashed" : "solid"} ${color}`,
          }}
        >
          {b.label && (
            <span
              className="num absolute -left-[2px] bottom-full whitespace-nowrap px-1 text-[10.5px] leading-[15px] text-white"
              style={{ background: color }}
            >
              {b.label}
            </span>
          )}
        </div>
      ))}
    </>
  )
}

export function toastMessages(msgs: { level: string; text: string }[] | undefined) {
  for (const m of msgs ?? []) {
    if (m.level === "error") toast.error(m.text)
    else if (m.level === "warning") toast.warning(m.text)
    else toast.success(m.text)
  }
}
