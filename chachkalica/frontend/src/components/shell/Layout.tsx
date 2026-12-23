import { Outlet, useParams } from "react-router"
import { useEffect, useState } from "react"
import { TopBar } from "./TopBar"
import { ActiveStrip } from "./ActiveStrip"
import { SubNav, SubNavRow } from "./SubNav"
import { CommandPalette } from "./CommandPalette"
import { ActionFormHost } from "@/components/data/ActionForm"
import { DeleteDialogHost } from "@/components/data/DeleteDialog"
import { useNav } from "@/lib/nav"
import { DataMachineGate } from "./DataMachineGate"

export function Layout() {
  const [palette, setPalette] = useState(false)
  const { area: areaSlug } = useParams()
  const { data: areas } = useNav()
  const area = areas?.find((a) => a.slug === areaSlug)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault()
        setPalette((o) => !o)
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-fluoro focus:px-3 focus:py-1 focus:text-fluoro-ink">
        Skip to content
      </a>
      <TopBar onSearch={() => setPalette(true)} />
      <ActiveStrip />
      <div className="flex">
        {area && <SubNav area={area} />}
        <main id="main" className="min-w-0 flex-1 px-4 pb-16 pt-4 md:px-6 md:pt-5">
          {area && <SubNavRow area={area} />}
          <Outlet />
        </main>
      </div>
      <CommandPalette open={palette} onOpenChange={setPalette} />
      <ActionFormHost />
      <DeleteDialogHost />
      <DataMachineGate />
    </div>
  )
}
