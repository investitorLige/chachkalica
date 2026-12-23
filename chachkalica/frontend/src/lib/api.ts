// Same-origin JSON client for the Django console API (/api/...).
// Session cookie auth, CSRF from Django's renamed cookie, section via header.

const SECTION_KEY = "chk.section"

export function getSection(): string {
  try {
    return localStorage.getItem(SECTION_KEY) ?? ""
  } catch {
    return ""
  }
}

export function setSection(slug: string) {
  try {
    if (slug) localStorage.setItem(SECTION_KEY, slug)
    else localStorage.removeItem(SECTION_KEY)
  } catch {
    /* storage unavailable: section lives for this page only */
  }
}

// Opening the console asks for the project once per browser session (tab):
// work made under "All projects" belongs to none, so it should be a choice.
const CHOSEN_KEY = "chk.section.chosen"

export function sectionChosen(): boolean {
  try {
    return sessionStorage.getItem(CHOSEN_KEY) === "1"
  } catch {
    return true
  }
}

export function markSectionChosen() {
  try {
    sessionStorage.setItem(CHOSEN_KEY, "1")
  } catch {
    /* storage unavailable: nothing to remember */
  }
}

export function csrf(): string {
  const m = document.cookie.match(/(?:^|;\s*)chackalica_csrftoken=([^;]+)/)
  return m ? decodeURIComponent(m[1]) : ""
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const section = getSection()
  const res = await fetch(path, {
    credentials: "same-origin",
    ...init,
    headers: {
      Accept: "application/json",
      ...(section ? { "X-Section": section } : {}),
      ...(init.body ? { "Content-Type": "application/json", "X-CSRFToken": csrf() } : {}),
      ...init.headers,
    },
  })
  if (res.status === 401) {
    window.location.href = `/admin/login/?next=${encodeURIComponent(window.location.pathname + window.location.search)}`
    throw new ApiError(401, "Signed out")
  }
  let data: unknown = null
  try {
    data = await res.json()
  } catch {
    throw new ApiError(res.status, `The server answered ${res.status} without JSON.`)
  }
  if (!res.ok) {
    const msg = (data as { error?: string })?.error ?? `Request failed (${res.status})`
    throw new ApiError(res.status, msg)
  }
  return data as T
}

export const api = {
  get: <T,>(path: string) => request<T>(path),
  post: <T,>(path: string, body: unknown) => request<T>(path, { method: "POST", body: JSON.stringify(body) }),
}

/** Prefix a classic-admin path with the current section, the way the server does. */
export function classicUrl(path: string): string {
  const s = getSection()
  if (!s || !path.startsWith("/admin/") || path.startsWith("/admin/s/")) return path
  return `/admin/s/${s}/${path.slice("/admin/".length)}`
}

/** Submit a real form POST to the classic changelist (intermediate action pages). */
export function submitClassicAction(url: string, action: string, ids: (string | number)[]) {
  const form = document.createElement("form")
  form.method = "POST"
  form.action = url
  const add = (name: string, value: string) => {
    const input = document.createElement("input")
    input.type = "hidden"
    input.name = name
    input.value = value
    form.appendChild(input)
  }
  add("csrfmiddlewaretoken", csrf())
  add("action", action)
  add("index", "0")
  ids.forEach((id) => add("_selected_action", String(id)))
  document.body.appendChild(form)
  form.submit()
}
