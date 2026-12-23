import { useEffect, useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Check, Copy, Loader2, TriangleAlert } from "lucide-react"
import { csrf } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Progress } from "@/components/ui/progress"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"

type Config = { host: string; port: number; username: string; root_path: string }
type Work = {
  state: "running" | "done" | "error" | "stopped"
  error?: string; warning?: string; mode?: string
  percent?: number; speed?: string; left?: string; files_left?: number; files?: number
  steps?: { text: string; at: number }[]
  progress?: { percent: number; speed: string; left: string }
}
type Status = {
  config: Config; configured: boolean; attached: boolean
  front_id: string; suggested_front_id: string; public_key: string
  connection: { status: "" | "ok" | "error"; error: string; checked_at: string | null; host_key_saved: boolean
    report: { free?: string; size?: string; prepared?: string; docker?: string; status?: string } }
  local: { users: number | null; datasets: number | null }
  mount: { mounted: boolean; cache_max_age_days: number; cache_min_free_percent: number
    cache: { files: number; bytes: number; uploads: number; failed: number; full: boolean } | null }
  organized: boolean
  organize: { state: Work["state"]; error?: string; finished_at?: number; moved?: number; filed?: number; waiting?: string[]; problems?: string[] } | null
  copy: Work | null; switch: Work | null; problem: string
}

const CODE_KEY = "chk.setup-code"

class AccessError extends Error {
  access: string
  constructor(access: string, message: string) { super(message); this.access = access }
}

// Not lib/api: this page must work with no session, so a 401 is an answer here
// and not a reason to leave for the login page.
async function call(path: string, body?: unknown): Promise<Status> {
  const res = await fetch(`/api/data-machine${path}`, {
    method: body === undefined ? "GET" : "POST",
    credentials: "same-origin",
    headers: {
      Accept: "application/json",
      "X-Setup-Code": sessionStorage.getItem(CODE_KEY) ?? "",
      ...(body === undefined ? {} : { "Content-Type": "application/json", "X-CSRFToken": csrf() }),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const data = await res.json().catch(() => null)
  if (data?.access) throw new AccessError(data.access, data.error)
  if (!res.ok || !data) throw new Error(data?.error ?? `The server answered ${res.status}.`)
  return data
}

const gb = (bytes?: string | number) => {
  const n = Number(bytes ?? 0) / 1e9
  return n >= 1000 ? `${(n / 1000).toFixed(1)} TB` : `${n.toFixed(n < 10 ? 1 : 0)} GB`
}

export function Setup() {
  return (
    <main className="mx-auto min-h-screen max-w-4xl px-4 py-10">
      <DataMachine standalone />
    </main>
  )
}

export function DataMachine({ standalone = false }: { standalone?: boolean }) {
  const qc = useQueryClient()
  const { data, error, isLoading } = useQuery({
    queryKey: ["data-machine"],
    queryFn: () => call(""),
    retry: false,
    // The app restarts at the end of a switch: keep asking through the gap.
    refetchInterval: (q) => {
      const s = q.state.data
      if (s?.switch?.state === "running" || s?.copy?.state === "running" || s?.organize?.state === "running") return 2500
      return q.state.error && !(q.state.error instanceof AccessError) ? 3000 : false
    },
  })
  const act = useMutation({
    mutationFn: ({ path, body }: { path: string; body?: unknown }) => call(path, body ?? {}),
    onSuccess: (s) => {
      qc.setQueryData(["data-machine"], s)
      void qc.invalidateQueries({ queryKey: ["data-machine", "brief"] })
    },
    onError: () => void qc.invalidateQueries({ queryKey: ["data-machine"], exact: true }),
  })

  // After a switch everything on screen came from the other database.
  const finished = data?.switch?.state === "done"
  useEffect(() => {
    if (finished && !standalone) void qc.invalidateQueries({ predicate: (q) => q.queryKey[0] !== "data-machine" })
  }, [finished, standalone, qc])

  const moving = data?.switch?.state === "running"
  const meta = !data ? null : data.attached
    ? <span>Attached to <span className="num">{data.config.host}:{data.config.root_path}</span> as {data.front_id}</span>
    : <span>Not attached. This front uses the data on its own disk.</span>

  return (
    <div className="max-w-4xl">
      <PageHeader title="Data machine" meta={meta} />
      {error instanceof AccessError
        ? <NoAccess access={error.access} message={error.message} onCode={() => void qc.invalidateQueries({ queryKey: ["data-machine"] })} />
        : error && !data
          ? <Note tone="warn">This front does not answer yet. Trying again… ({error.message})</Note>
          : null}
      {isLoading && <Loader2 className="size-5 animate-spin text-muted-foreground" aria-label="Loading" />}
      {data && !(error instanceof AccessError) && (
        <div className="flex flex-col gap-8">
          {error && moving && <Note>The app is restarting. This page continues by itself.</Note>}
          {data.problem === "unmounted" && <Note tone="warn">The data machine is attached but not connected right now. It reconnects by itself once it is reachable; until then this front shows no data.</Note>}
          {act.error && <Note tone="err">{act.error.message}</Note>}
          {data.switch && <SwitchProgress work={data.switch} standalone={standalone} />}
          {!moving && (
            data.attached
              ? <><Attached data={data} act={act} /><Folders data={data} act={act} /></>
              : <>
                  <Connect key={data.config.root_path} data={data} act={act} />
                  {data.connection.status === "ok" && <Next data={data} act={act} />}
                  {data.local.users === 0 && <FirstAccount act={act} />}
                </>
          )}
        </div>
      )}
    </div>
  )
}

type Act = { mutate: (v: { path: string; body?: unknown }) => void; isPending: boolean; variables?: { path: string } }
const busy = (act: Act, path: string) => act.isPending && act.variables?.path === path

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-3 border-t border-graphite-800 pt-5">
      <h2 className="label text-[15px] font-bold tracking-[0.02em]">{title}</h2>
      {children}
    </section>
  )
}

function Note({ tone = "info", children }: { tone?: "info" | "warn" | "err"; children: React.ReactNode }) {
  return (
    <p role={tone === "err" ? "alert" : "status"} className={cn(
      "flex max-w-[75ch] items-start gap-2 rounded-md border px-3 py-2 text-[13.5px]",
      tone === "info" && "border-graphite-700",
      tone === "warn" && "border-state-warn/60",
      tone === "err" && "border-state-err/60",
    )}>
      {tone !== "info" && <TriangleAlert className={cn("mt-0.5 size-4 shrink-0", tone === "warn" ? "text-state-warn" : "text-state-err")} aria-hidden />}
      <span>{children}</span>
    </p>
  )
}

function Busy({ on, children }: { on: boolean; children: React.ReactNode }) {
  return <>{on && <Loader2 className="animate-spin" aria-hidden />}{children}</>
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="flex flex-col gap-1.5 text-[13px] font-medium">
      {label}
      {children}
      {hint && <span className="font-normal text-muted-foreground">{hint}</span>}
    </label>
  )
}

function Connect({ data, act }: { data: Status; act: Act }) {
  const [form, setForm] = useState<Config>(data.config)
  const set = (k: keyof Config) => (e: React.ChangeEvent<HTMLInputElement>) => setForm({ ...form, [k]: e.target.value })
  const { connection: c } = data
  return (
    <Section title="Connection">
      <p className="max-w-[75ch] text-[13.5px] text-muted-foreground">
        This front logs in over SSH with its own key. Add the key to <code className="num">~/.ssh/authorized_keys</code> of
        the user below on the data machine, then save.
      </p>
      <PublicKey value={data.public_key} />
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); act.mutate({ path: "/save", body: form }) }}>
        <div className="grid gap-4 sm:grid-cols-[2fr_1fr_1.5fr]">
          <Field label="Address"><Input required value={form.host} onChange={set("host")} placeholder="192.0.2.50" autoComplete="off" spellCheck={false} /></Field>
          <Field label="SSH port"><Input required type="number" min={1} max={65535} value={form.port} onChange={set("port")} /></Field>
          <Field label="SSH user"><Input required value={form.username} onChange={set("username")} autoComplete="off" spellCheck={false} /></Field>
        </div>
        <Field label="Data folder" hint="Chackalica uses a folder named chachkalica inside it, and creates it if it is missing.">
          <Input required value={form.root_path} onChange={set("root_path")} autoComplete="off" spellCheck={false} className="num" />
        </Field>
        <div className="flex flex-wrap items-center gap-3">
          <Button type="submit" size="sm" disabled={act.isPending}><Busy on={busy(act, "/save")}>Save and test</Busy></Button>
          {c.host_key_saved && c.status === "error" && (
            <Button type="button" size="sm" variant="outline" disabled={act.isPending} onClick={() => act.mutate({ path: "/forget-key" })}>Forget the saved host key</Button>
          )}
          {c.status === "ok" && (
            <span role="status" className="flex items-center gap-1.5 text-[13.5px]">
              <Check className="size-4 text-state-ok" aria-hidden /> Connected, {gb(c.report.free)} free of {gb(c.report.size)}
            </span>
          )}
        </div>
        {c.status === "error" && <Note tone="err">{c.error}</Note>}
      </form>
    </Section>
  )
}

function PublicKey({ value }: { value: string }) {
  const [copied, setCopied] = useState(false)
  async function copy() {
    try {
      await navigator.clipboard.writeText(value)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      /* no clipboard over plain http: the text can still be selected */
    }
  }
  return (
    <div className="flex items-start gap-2 rounded-md border border-graphite-700 bg-graphite-900 p-3">
      <code className="num min-w-0 flex-1 select-all break-all text-[12.5px]">{value}</code>
      {window.isSecureContext && (
        <Button type="button" size="xs" variant="ghost" onClick={copy}>
          {copied ? <Check aria-hidden /> : <Copy aria-hidden />} {copied ? "Copied" : "Copy"}
        </Button>
      )}
    </div>
  )
}

/** What to do once connected: set the machine up, move data to it, or attach. */
function Next({ data, act }: { data: Status; act: Act }) {
  const { report } = data.connection
  if (report.status === "ready") return <Attach data={data} act={act} />
  if (report.status === "empty") return <Move data={data} act={act} />
  return (
    <Section title="Set up this machine">
      <p className="max-w-[75ch] text-[13.5px] text-muted-foreground">
        Nothing from Chackalica is there yet. Setting it up creates the folders and starts the shared database and job
        queue. The first time this downloads about 200 MB.
      </p>
      {report.docker !== "yes" && <Note tone="warn">User {data.config.username} cannot run Docker there. Run this there once, then save and test again: <code className="num">sudo usermod -aG docker {data.config.username}</code></Note>}
      <div><Button size="sm" disabled={act.isPending || report.docker !== "yes"} onClick={() => act.mutate({ path: "/prepare" })}>
        <Busy on={busy(act, "/prepare")}>{busy(act, "/prepare") ? "Setting up…" : "Set up this machine"}</Busy>
      </Button></div>
    </Section>
  )
}

function Move({ data, act }: { data: Status; act: Act }) {
  const [limit, setLimit] = useState("")
  const [asking, setAsking] = useState(false)
  const { copy } = data
  const running = copy?.state === "running"
  const name = data.suggested_front_id
  return (
    <Section title="Move this front's data">
      <p className="max-w-[75ch] text-[13.5px] text-muted-foreground">
        The data machine is ready and empty. First copy the files: everything keeps working meanwhile, and you can stop
        and continue any time. Then switch over, which copies what changed and the database.
      </p>
      {running ? (
        <div className="flex max-w-xl flex-col gap-2">
          <Progress value={copy.percent ?? 0} aria-label="Files copied" />
          <p className="num text-[13px] text-muted-foreground">
            {copy.percent === undefined ? "Listing the files…" : <>{copy.percent}% · {copy.speed} · {copy.left} left{copy.files ? ` · ${(copy.files - (copy.files_left ?? 0)).toLocaleString()} of ${copy.files.toLocaleString()} files` : ""}</>}
          </p>
        </div>
      ) : (
        <div className="max-w-xs">
          <Field label="Speed limit (MB/s)" hint="Leave empty for full speed.">
            <Input type="number" min={0} value={limit} onChange={(e) => setLimit(e.target.value)} />
          </Field>
        </div>
      )}
      {copy?.state === "error" && <Note tone="err">The copy stopped: {copy.error}</Note>}
      {copy?.state === "done" && <Note>The files are copied. Changes made since then are copied during the switch.</Note>}
      <div className="flex flex-wrap gap-3">
        {running
          ? <Button size="sm" variant="outline" disabled={act.isPending} onClick={() => act.mutate({ path: "/copy/stop" })}>Stop copying</Button>
          : <Button size="sm" variant={copy?.state === "done" ? "outline" : "default"} disabled={act.isPending} onClick={() => act.mutate({ path: "/copy", body: { limit_mb: Number(limit) || 0 } })}>
              <Busy on={busy(act, "/copy")}>{copy ? "Copy again" : "Start copying"}</Busy>
            </Button>}
        {copy?.state === "done" && <Button size="sm" disabled={act.isPending} onClick={() => setAsking(true)}>Switch over…</Button>}
      </div>
      <Confirm open={asking} onClose={() => setAsking(false)} title="Switch over to the data machine?" action="Switch over"
        onConfirm={() => act.mutate({ path: "/switch", body: { mode: "migrate", front_id: name } })}>
        Chackalica and Label Studio stop until it is done. Every file is compared and every table counted first, and if
        anything differs this front starts again on its own data. The files here are kept as data.local.
      </Confirm>
    </Section>
  )
}

function Attach({ data, act }: { data: Status; act: Act }) {
  const [name, setName] = useState(data.suggested_front_id)
  const [asking, setAsking] = useState(false)
  const own = data.local.datasets ?? 0
  return (
    <Section title="Attach this front">
      <p className="max-w-[75ch] text-[13.5px] text-muted-foreground">
        This data machine holds Chackalica data. Once attached, this front shows every project on it, and you sign in with
        the accounts stored there.
      </p>
      <div className="max-w-xs"><Field label="Name of this front" hint="Lowercase letters, digits and dashes.">
        <Input value={name} onChange={(e) => setName(e.target.value)} spellCheck={false} autoComplete="off" />
      </Field></div>
      {own > 0 && <Note tone="warn">This front has {own} dataset{own === 1 ? "" : "s"} of its own. They are not added to the data machine: they are set aside, and come back if you detach.</Note>}
      <div><Button size="sm" disabled={act.isPending || !name.trim()} onClick={() => setAsking(true)}>Attach…</Button></div>
      <Confirm open={asking} onClose={() => setAsking(false)} title="Attach this front?" action="Attach"
        onConfirm={() => act.mutate({ path: "/switch", body: { mode: "attach", front_id: name.trim() } })}>
        The app restarts, which takes a few minutes.
      </Confirm>
    </Section>
  )
}

function Attached({ data, act }: { data: Status; act: Act }) {
  const [asking, setAsking] = useState(false)
  const { mount: m, connection: c } = data
  const rows: [string, React.ReactNode][] = [
    ["Connection", m.mounted ? "Connected" : "Not connected"],
    ["SSH", `${data.config.username}@${data.config.host}, port ${data.config.port}`],
    ["Data folder", data.config.root_path],
    ["Free space there", c.report.free ? `${gb(c.report.free)} of ${gb(c.report.size)}` : "unknown"],
    ["Cached here", m.cache ? `${gb(m.cache.bytes)} in ${m.cache.files.toLocaleString()} files` : "unknown"],
    ["Waiting to upload", m.cache ? (m.cache.uploads ? `${m.cache.uploads} files` : "nothing") : "unknown"],
  ]
  return (
    <Section title="Status">
      <dl className="grid max-w-2xl grid-cols-[max-content_1fr] gap-x-8 gap-y-2 text-[13.5px]">
        {rows.map(([k, v]) => <div key={k} className="contents"><dt className="text-muted-foreground">{k}</dt><dd className="num break-all">{v}</dd></div>)}
      </dl>
      {m.cache?.failed ? <Note tone="warn">{m.cache.failed} file(s) could not be cached or uploaded yet. They are tried again.</Note> : null}
      <p className="max-w-[75ch] text-[13.5px] text-muted-foreground">
        What you open is cached on this front. Files unused for {m.cache_max_age_days} days are removed, and the cache always
        leaves {m.cache_min_free_percent}% of this disk free.
      </p>
      <div className="flex flex-wrap gap-3">
        <Button size="sm" variant="outline" disabled={act.isPending} onClick={() => act.mutate({ path: "/test" })}><Busy on={busy(act, "/test")}>Test the connection</Busy></Button>
        <Button size="sm" variant="outline" disabled={act.isPending} onClick={() => setAsking(true)}>Detach…</Button>
      </div>
      <Confirm open={asking} onClose={() => setAsking(false)} title="Detach from the data machine?" action="Detach"
        onConfirm={() => act.mutate({ path: "/switch", body: { mode: "detach" } })}>
        This front goes back to the files and database it had before it was attached. Work done since then stays on the data
        machine and is not copied back. The app restarts.
      </Confirm>
    </Section>
  )
}

/** Sorting the files on the data machine into a folder per project. */
function Folders({ data, act }: { data: Status; act: Act }) {
  const o = data.organize
  const running = o?.state === "running"
  return (
    <Section title="Project folders">
      <p className="max-w-[75ch] text-[13.5px] text-muted-foreground">
        {data.organized
          ? "The files are kept in a folder per project. New items are sorted every 15 minutes, by the projects they are tagged with."
          : "The files still have their old folders. Sorting gives each project its own folder, puts what several projects use in shared, and leaves a link at every old name so nothing breaks."}
      </p>
      {o?.state === "error" && <Note tone="err">Sorting stopped: {o.error}</Note>}
      {o?.state === "done" && data.organized && (
        <p className="num text-[13px] text-muted-foreground">
          {(o.filed ?? 0).toLocaleString()} items sorted{o.waiting?.length ? `, ${o.waiting.length} changed recently and wait for the next run` : ""}
        </p>
      )}
      {o?.problems?.length ? <Note tone="warn">{o.problems.length} item(s) could not be sorted, such as {o.problems[0]}</Note> : null}
      <div><Button size="sm" variant={data.organized ? "outline" : "default"} disabled={act.isPending || running} onClick={() => act.mutate({ path: "/organize" })}>
        <Busy on={running}>{running ? "Sorting…" : data.organized ? "Sort now" : "Sort into project folders"}</Busy>
      </Button></div>
    </Section>
  )
}

function Confirm({ open, onClose, title, action, onConfirm, children }: {
  open: boolean; onClose: () => void; title: string; action: string; onConfirm: () => void; children: React.ReactNode
}) {
  return (
    <Dialog open={open} onOpenChange={(o) => { if (!o) onClose() }}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader><DialogTitle>{title}</DialogTitle><DialogDescription>{children}</DialogDescription></DialogHeader>
        <DialogFooter>
          <Button variant="ghost" onClick={onClose}>Cancel</Button>
          <Button onClick={() => { onClose(); onConfirm() }}>{action}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

const DONE: Record<string, string> = {
  migrate: "Done. This front now works from the data machine.",
  attach: "Attached. This front now works from the data machine.",
  detach: "Detached. This front uses its own data again.",
}

function SwitchProgress({ work, standalone }: { work: Work; standalone: boolean }) {
  if (work.state === "done") return (
    <Note>{DONE[work.mode ?? ""]} {work.warning} {standalone && <a href="/app/" className="underline underline-offset-2">Open Chackalica</a>}</Note>
  )
  const steps = work.steps ?? []
  return (
    <Section title={work.state === "running" ? "Switching over" : "The last switch did not finish"}>
      {work.state === "error" && <Note tone="err">{work.error}</Note>}
      {work.warning && <Note tone="warn">{work.warning}</Note>}
      <ol className="flex flex-col gap-1.5 text-[13.5px]" aria-live="polite">
        {steps.map((s, i) => {
          const last = i === steps.length - 1
          return (
            <li key={s.at} className={cn("flex items-center gap-2", !last && "text-muted-foreground")}>
              {!last ? <Check className="size-4 text-state-ok" aria-hidden />
                : work.state === "running" ? <Loader2 className="size-4 animate-spin" aria-hidden />
                : <TriangleAlert className="size-4 text-state-err" aria-hidden />}
              {s.text}
              {last && work.progress && <span className="num text-muted-foreground">{work.progress.percent}% · {work.progress.speed}</span>}
            </li>
          )
        })}
      </ol>
    </Section>
  )
}

function FirstAccount({ act }: { act: Act }) {
  const [username, setUsername] = useState("")
  const [password, setPassword] = useState("")
  return (
    <Section title="Or start without a data machine">
      <p className="max-w-[75ch] text-[13.5px] text-muted-foreground">
        This front has no accounts. Create an administrator if you want to use it with its own data, or if the data machine
        is new and has no accounts either.
      </p>
      <form className="grid max-w-xl gap-4 sm:grid-cols-2" onSubmit={(e) => { e.preventDefault(); act.mutate({ path: "/account", body: { username, password } }) }}>
        <Field label="User name"><Input required value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" /></Field>
        <Field label="Password"><Input required type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="new-password" /></Field>
        <div><Button type="submit" size="sm" variant="outline" disabled={act.isPending}>Create administrator</Button></div>
      </form>
    </Section>
  )
}

function NoAccess({ access, message, onCode }: { access: string; message: string; onCode: () => void }) {
  const [code, setCode] = useState("")
  const tried = !!sessionStorage.getItem(CODE_KEY)
  if (access === "login") return <Note tone="warn">{message} <a className="underline underline-offset-2" href={`/admin/login/?next=${encodeURIComponent(window.location.pathname)}`}>Sign in</a></Note>
  if (access !== "code") return <Note tone="warn">{message}</Note>
  return (
    <form className="flex max-w-md flex-col gap-4" onSubmit={(e) => { e.preventDefault(); sessionStorage.setItem(CODE_KEY, code.trim()); onCode() }}>
      <Field label="Setup code" hint="It is in this machine's log: docker compose logs web">
        <Input required autoFocus value={code} onChange={(e) => setCode(e.target.value)} autoComplete="off" spellCheck={false} className="num" />
      </Field>
      {tried && <Note tone="err">That code is not right.</Note>}
      <div><Button type="submit" size="sm">Continue</Button></div>
    </form>
  )
}
