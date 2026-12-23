// Every `npm run build` replaces the hashed chunks in static/console/app/, so a
// tab opened before a rebuild asks for chunk files that no longer exist when
// it lazy-loads a page. Reloading fetches the new index.html and its chunks.
// A short sessionStorage guard stops a reload loop if the chunk is really gone.

const KEY = "console:chunk-reload-at"
const WINDOW_MS = 10_000

export function isChunkLoadError(error: unknown): boolean {
  const msg = error instanceof Error ? error.message : String(error ?? "")
  return /dynamically imported module|Importing a module script failed|Unable to preload CSS/i.test(msg)
}

/** Reloads the page unless it already did so in the last few seconds. */
export function reloadOnce(): boolean {
  try {
    const last = Number(sessionStorage.getItem(KEY) || 0)
    if (Date.now() - last < WINDOW_MS) return false
    sessionStorage.setItem(KEY, String(Date.now()))
  } catch {
    // Storage blocked: reload anyway, the browser will show the error if it repeats.
  }
  window.location.reload()
  return true
}

export function installChunkReload() {
  window.addEventListener("vite:preloadError", (event) => {
    if (reloadOnce()) event.preventDefault()
  })
}
