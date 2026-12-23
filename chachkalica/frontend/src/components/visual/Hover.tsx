import { createContext, useCallback, useContext, useState } from "react"

/** One floating tooltip per page, positioned at the pointer. Hit targets stay bigger than marks. */
type Tip = { x: number; y: number; content: React.ReactNode } | null
const Ctx = createContext<{ show: (e: React.MouseEvent, c: React.ReactNode) => void; hide: () => void }>({ show: () => {}, hide: () => {} })

export function HoverLayer({ children }: { children: React.ReactNode }) {
  const [tip, setTip] = useState<Tip>(null)
  const show = useCallback((e: React.MouseEvent, content: React.ReactNode) => setTip({ x: e.clientX, y: e.clientY, content }), [])
  const hide = useCallback(() => setTip(null), [])
  return (
    <Ctx.Provider value={{ show, hide }}>
      {children}
      {tip && (
        <div
          role="tooltip"
          className="pointer-events-none fixed z-50 max-w-72 rounded-md border border-graphite-700 bg-graphite-850 px-2.5 py-1.5 text-[12.5px] shadow-lg shadow-black/40"
          style={{ left: Math.min(tip.x + 14, window.innerWidth - 300), top: tip.y + 14 }}
        >
          {tip.content}
        </div>
      )}
    </Ctx.Provider>
  )
}

export function useHover() {
  return useContext(Ctx)
}
