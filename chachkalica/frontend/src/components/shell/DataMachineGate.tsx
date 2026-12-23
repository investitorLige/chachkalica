import { useState } from "react"
import { useLocation, useNavigate } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { api } from "@/lib/api"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { ProjectGate } from "./ProjectGate"

const LATER_KEY = "chk.datamachine.later"

/**
 * Asks to attach a data machine when this front has none (once per browser
 * session, administrators only: nobody else can do it). The project question
 * comes after it, so there is only ever one dialog.
 */
export function DataMachineGate() {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const [later, setLater] = useState(() => sessionStorage.getItem(LATER_KEY) === "1")
  const { data, isLoading } = useQuery({
    queryKey: ["data-machine", "brief"],
    queryFn: () => api.get<{ attached: boolean; configured: boolean; can_attach: boolean }>("/api/data-machine/brief"),
    staleTime: 60_000,
  })
  if (isLoading) return null
  const onPage = pathname.endsWith("/data-machine")
  if (onPage) return null
  if (!data || data.attached || !data.can_attach || later) return <ProjectGate />

  function dismiss() {
    sessionStorage.setItem(LATER_KEY, "1")
    setLater(true)
  }

  return (
    <Dialog open onOpenChange={(open) => { if (!open) dismiss() }}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>{data.configured ? "Finish attaching the data machine" : "Attach a data machine"}</DialogTitle>
          <DialogDescription>
            This front keeps its data on its own disk. Attached to a data machine, it uses the projects, datasets,
            videos and evals stored there, the same as every other front.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button variant="ghost" onClick={dismiss}>Use this front's own data</Button>
          <Button autoFocus onClick={() => { dismiss(); navigate("/settings/data-machine") }}>
            {data.configured ? "Continue" : "Attach a data machine"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
