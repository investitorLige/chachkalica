import { Navigate, useParams } from "react-router"
import { useNav, routes } from "@/lib/nav"
import { TableSkeleton } from "@/components/data/ResourceTable"
import { NotFound } from "./NotFound"

export function AreaIndex() {
  const { area = "" } = useParams()
  const { data: areas, isLoading } = useNav()
  if (isLoading) return <TableSkeleton />
  const a = areas?.find((x) => x.slug === area)
  if (!a || !a.resources.length) return <NotFound />
  return <Navigate to={routes.list(a.slug, a.resources[0].key)} replace />
}
