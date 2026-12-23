import { useEffect } from "react"
import { Link, useRouteError } from "react-router"
import { isChunkLoadError, reloadOnce } from "@/lib/chunkReload"

export function RouteError() {
  const error = useRouteError()
  const stale = isChunkLoadError(error)

  useEffect(() => {
    if (stale) reloadOnce()
  }, [stale])

  const message = error instanceof Error ? error.message : String(error ?? "")

  return (
    <div className="mx-auto max-w-lg px-4 py-16">
      <h1 className="label text-[26px] font-bold">
        {stale ? "The console was updated." : "Something went wrong on this page."}
      </h1>
      <p className="mt-2 text-graphite-200">
        {stale
          ? "This tab was opened before the latest build. Reload to load the new version."
          : message}
      </p>
      <div className="mt-4 flex gap-4 text-[14px]">
        <button
          type="button"
          onClick={() => window.location.reload()}
          className="text-fluoro underline underline-offset-4"
        >
          Reload
        </button>
        <Link to="/" reloadDocument className="text-graphite-200 underline underline-offset-4">
          Back to the overview
        </Link>
      </div>
    </div>
  )
}
