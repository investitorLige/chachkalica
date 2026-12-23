import { Link, useParams, useSearchParams } from "react-router"
import { ArrowUpRight, Plus } from "lucide-react"
import { PageHeader } from "@/components/PageHeader"
import { ResourceTable, useResourceList } from "@/components/data/ResourceTable"
import { ListSummary } from "@/components/visual/ListSummary"
import { FolderBar } from "@/components/data/FolderBar"
import { Button } from "@/components/ui/button"
import { resourceLabel, routes, useNav } from "@/lib/nav"
import { classicUrl } from "@/lib/api"

export function ResourceListPage() {
  const { area = "", resource = "" } = useParams()
  const { data: areas } = useNav()
  const [app, model] = resource.split(".")
  const areaLabel = areas?.find((a) => a.slug === area)?.label ?? ""
  const label = resourceLabel(areas, resource) ?? model
  // Same query as the table (deduped by key), so the header re-renders when it lands.
  const { data: cached } = useResourceList(resource)
  const [params, setParams] = useSearchParams()
  function openFolder(folder: string | null) {
    const next = new URLSearchParams(params)
    if (folder === null) next.delete("folder")
    else next.set("folder", folder)
    next.delete("p")
    next.delete("_status")
    setParams(next)
  }
  const classic = cached?.classic ?? classicUrl(`/admin/${app}/${model}/`)
  // Added from inside a folder, the new row lands in that folder (the admin's save_model reads this).
  const folder = cached?.query.folder
  const addQuery = folder && folder !== "all" ? `?_changelist_filters=${encodeURIComponent(`folder=${folder}`)}` : ""

  return (
    <>
      <PageHeader
        title={label}
        crumbs={[{ label: "Overview", to: "/" }, { label: areaLabel, to: `/${area}` }]}
        actions={
          <>
            <Button variant="ghost" size="sm" asChild>
              <a href={classic}>Classic view <ArrowUpRight className="size-3.5" /></a>
            </Button>
            {cached?.can_add && (
              <Button size="sm" asChild>
                {cached.native_form === false
                  ? <a href={`${classic}add/${addQuery}`}><Plus className="size-4" /> New {cached.verbose_name}</a>
                  : <Link to={`${routes.add(area, resource)}${addQuery}`}><Plus className="size-4" /> New {cached.verbose_name}</Link>}
              </Button>
            )}
          </>
        }
      />
      <div className="flex flex-col gap-5">
        {/* Folders first: they scope everything below, the pictures included. */}
        {cached?.folders && (
          <div className="flex flex-col gap-2">
            <FolderBar folders={cached.folders} resourceKey={resource} totalLabel={cached.verbose_name_plural} onOpen={openFolder} />
          </div>
        )}
        <ListSummary key={`s-${resource}`} area={area} resourceKey={resource} noun={cached?.verbose_name_plural ?? label} />
        <ResourceTable key={resource} area={area} resourceKey={resource} />
      </div>
    </>
  )
}
