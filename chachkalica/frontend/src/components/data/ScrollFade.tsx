import { useEffect, useRef, useState } from "react"
import { ChevronRight } from "lucide-react"
import { cn } from "@/lib/utils"

/** Horizontal scroller that shows, at its edge, that there is more to the right. */
export function ScrollFade({ className, children }: { className?: string; children: React.ReactNode }) {
  const ref = useRef<HTMLDivElement>(null)
  const [more, setMore] = useState(false)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const check = () => setMore(el.scrollWidth - el.clientWidth - el.scrollLeft > 4)
    check()
    el.addEventListener("scroll", check, { passive: true })
    const ro = new ResizeObserver(check)
    ro.observe(el)
    return () => {
      el.removeEventListener("scroll", check)
      ro.disconnect()
    }
  }, [children])
  return (
    <div className={cn("relative", className)}>
      <div ref={ref} className="overflow-x-auto">{children}</div>
      {more && (
        <div aria-hidden className="pointer-events-none absolute inset-y-0 right-0 flex w-12 items-start justify-end bg-gradient-to-l from-graphite-950 to-transparent pr-1 pt-2.5">
          <ChevronRight className="size-4 text-graphite-400" />
        </div>
      )}
    </div>
  )
}
