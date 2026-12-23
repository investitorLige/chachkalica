"""Run the generation and scoring jobs Chackalica queues on this machine. Standard library only.

Chackalica never runs anything on this box by itself. When someone launches a
generation or a scoring from the console, the build node here drops the job into
a spool folder. This runner, started by the engineer as himself, picks the jobs up
one at a time and runs HIS scripts with the job's parameters:

    python3 chk_runner.py --spool /var/lib/chachkalica-synth --delivery ~/delivery \\
        --cwd ~/probe/scripts \\
        --generate "~/venv/bin/python chk_generate.py --params {params}" \\
        --score    "~/venv/bin/python chk_score.py --params {params}" \\
        --train    "~/venv/bin/python chk_train.py --params {params}"

``{params}`` becomes the path of the job's ``params.json`` (``{run_dir}`` and
``{job_dir}`` work too). The same values are in the environment as
``CHK_PARAMS``, ``CHK_RUN_DIR``, ``CHK_JOB_DIR``, ``CHK_JOB_ID`` and ``CHK_KIND``.
``chk_synth.load_job()`` reads them, and ``chk_synth.progress()`` reports how far
the script got.

What the runner does per job:

* writes ``params.json`` = the params from Chackalica + ``run_dir`` (the run's
  folder under ``--delivery``) + ``job_id``, ``kind``, ``job_dir``;
* refuses a generation into a folder that already has files, and a scoring of a
  folder with no ``run.json``;
* for a LoRA training: ``data_dir`` is the uploaded images + captions
  (``<spool>/data/<id>/``) and ``run_dir`` is a work folder inside the job
  (never the delivery folder, so it is never listed as a run); the script must
  write ``result.json`` into the job folder (``chk_synth.write_result``);
* runs the command, its output into the job's ``log.txt``;
* stops it (SIGTERM, then SIGKILL after 30 s) when Chackalica cancels;
* marks it ``done`` on exit 0 (a generation must also have written ``run.json``),
  otherwise ``failed`` with the exit code.

Settings can also live in a JSON file (``--config runner.json``) with the same
keys as the flags: ``spool``, ``delivery``, ``cwd``, ``generate``, ``score``,
``env`` (extra environment variables), ``poll``. Flags win over the file.

See RUNNER.md for running it as a systemd service.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

VERSION = 2
KINDS = ("generate", "score", "train")
KILL_AFTER_S = 30


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _write_json(path: Path, value: Dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


class Runner:
    def __init__(self, *, spool: Path, delivery: Path, commands: Dict[str, str],
                 cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None,
                 poll: float = 3.0, log=print):
        self.spool = spool
        self.jobs = spool / "jobs"
        self.delivery = delivery
        self.commands = {k: v for k, v in commands.items() if v}
        self.cwd = cwd
        self.env = env or {}
        self.poll = poll
        self.log = log
        self.busy: Optional[str] = None

    # -- heartbeat ------------------------------------------------------------

    def beat(self) -> None:
        _write_json(self.spool / "runner.json", {
            "at": time.time(), "pid": os.getpid(), "host": socket.gethostname(),
            "user": os.environ.get("USER", ""), "kinds": sorted(self.commands),
            "busy": self.busy, "delivery": str(self.delivery), "version": VERSION,
        })

    # -- jobs -----------------------------------------------------------------

    def _status(self, d: Path, **fields) -> Dict[str, Any]:
        status = {**(_read_json(d / "status.json") or {}), **fields, "updated": _now()}
        _write_json(d / "status.json", status)
        return status

    def recover(self) -> None:
        """A job left 'running' by a runner that died is not running any more."""
        if not self.jobs.is_dir():
            return
        for d in self.jobs.iterdir():
            st = _read_json(d / "status.json") or {}
            if st.get("state") == "running" and st.get("runner_pid") != os.getpid():
                if _alive(st.get("pid")):
                    try:
                        os.killpg(int(st["pid"]), signal.SIGTERM)
                    except OSError:
                        pass
                self._status(d, state="failed", finished=_now(),
                             error="The runner restarted while this job ran; it was stopped.")

    def next_job(self) -> Optional[Path]:
        if not self.jobs.is_dir():
            return None
        pending = []
        for d in self.jobs.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            st = _read_json(d / "status.json")
            if st is None or st.get("state") == "queued":
                job = _read_json(d / "job.json")
                if job is not None:
                    pending.append((str(job.get("created") or ""), d.name, d))
        return min(pending)[2] if pending else None

    def prepare(self, d: Path) -> Optional[Dict[str, Any]]:
        """params.json for the job, or None after marking it failed/cancelled."""
        job = _read_json(d / "job.json") or {}
        kind = job.get("kind")
        params = job.get("params") or {}
        if (d / "cancel").exists():
            self._status(d, state="cancelled", finished=_now())
            return None
        if kind not in self.commands:
            self._status(d, state="failed", finished=_now(),
                         error=f"This runner has no command for {kind!r} jobs "
                               f"(it runs: {', '.join(sorted(self.commands)) or 'nothing'}).")
            return None
        folder = str(params.get("folder") or "")
        if not folder or "/" in folder or folder.startswith("."):
            self._status(d, state="failed", finished=_now(), error=f"Bad folder {folder!r}.")
            return None
        run_dir = self.delivery / folder
        extra: Dict[str, Any] = {}
        if kind == "train":
            run_dir = d / "work"
            data_dir = self.spool / "data" / d.name
            if not data_dir.is_dir():
                self._status(d, state="failed", finished=_now(), error=f"No training data at {data_dir}.")
                return None
            run_dir.mkdir(exist_ok=True)
            extra = {"data_dir": str(data_dir), "result_file": str(d / "result.json")}
        if kind == "generate" and run_dir.exists() and any(run_dir.iterdir()):
            self._status(d, state="failed", finished=_now(),
                         error=f"{run_dir} already has files in it; a generation never writes over a run.")
            return None
        if kind == "score" and not (run_dir / "run.json").is_file():
            self._status(d, state="failed", finished=_now(), error=f"{run_dir} has no run.json to score.")
            return None
        full = {**params, **extra, "kind": kind, "job_id": d.name, "run_dir": str(run_dir),
                "job_dir": str(d), "progress_file": str(d / "progress.json")}
        _write_json(d / "params.json", full)
        return full

    def run(self, d: Path) -> str:
        params = self.prepare(d)
        if params is None:
            return (_read_json(d / "status.json") or {}).get("state", "failed")
        kind = params["kind"]
        subst = {"params": str(d / "params.json"), "run_dir": params["run_dir"], "job_dir": str(d)}
        cmd = [os.path.expanduser(a.format(**subst)) for a in shlex.split(self.commands[kind])]
        env = {**os.environ, **self.env, "PYTHONUNBUFFERED": "1",
               "CHK_PARAMS": subst["params"], "CHK_RUN_DIR": params["run_dir"],
               "CHK_JOB_DIR": str(d), "CHK_JOB_ID": d.name, "CHK_KIND": kind}
        self.busy = d.name
        self.log(f"{_now()} {d.name}: {kind} {params.get('folder')} → {' '.join(cmd)}")
        with (d / "log.txt").open("ab") as out:
            out.write(f"$ {' '.join(shlex.quote(c) for c in cmd)}\n".encode())
            out.flush()
            try:
                proc = subprocess.Popen(cmd, cwd=str(self.cwd) if self.cwd else None, env=env,
                                        stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        start_new_session=True)
            except OSError as exc:
                self.busy = None
                self._status(d, state="failed", finished=_now(), error=f"Cannot start {cmd[0]}: {exc}")
                return "failed"
            self._status(d, state="running", started=_now(), pid=proc.pid, runner_pid=os.getpid(),
                         cmd=cmd, run_dir=params["run_dir"])
            cancelled_at: Optional[float] = None
            while proc.poll() is None:
                if cancelled_at is None and (d / "cancel").exists():
                    cancelled_at = time.monotonic()
                    self.log(f"{_now()} {d.name}: cancel requested, stopping")
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        pass
                elif cancelled_at is not None and time.monotonic() - cancelled_at > KILL_AFTER_S:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                self.beat()
                time.sleep(min(self.poll, 1.0))
        rc = proc.returncode
        self.busy = None
        if cancelled_at is not None:
            state, error = "cancelled", ""
        elif rc != 0:
            state, error = "failed", f"The script exited with code {rc}; see the log."
        elif kind == "generate" and not (Path(params["run_dir"]) / "run.json").is_file():
            state, error = "failed", "The script finished but wrote no run.json (use chk_synth.RunWriter)."
        elif kind == "train" and not (d / "result.json").is_file():
            state, error = "failed", "The training finished but wrote no result.json (use chk_synth.write_result)."
        else:
            state, error = "done", ""
        self._status(d, state=state, finished=_now(), exit_code=rc, error=error)
        self.log(f"{_now()} {d.name}: {state} (exit {rc})")
        return state

    def loop(self, once: bool = False) -> None:
        self.jobs.mkdir(parents=True, exist_ok=True)
        self.recover()
        while True:
            self.beat()
            d = self.next_job()
            if d is not None:
                self.run(d)
                continue
            if once:
                return
            time.sleep(self.poll)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Run the jobs Chackalica queues on this machine.")
    ap.add_argument("--config", help="JSON file with any of the settings below")
    ap.add_argument("--spool", help="the node's spool folder (default /var/lib/chachkalica-synth)")
    ap.add_argument("--delivery", help="where runs are delivered (the folder the node serves)")
    ap.add_argument("--cwd", help="working directory for the scripts")
    ap.add_argument("--generate", help="command for generation jobs; {params} = params.json")
    ap.add_argument("--score", help="command for scoring jobs; {params} = params.json")
    ap.add_argument("--train", help="command for LoRA trainings; {params} = params.json")
    ap.add_argument("--poll", type=float, help="seconds between looks at the spool (default 3)")
    ap.add_argument("--once", action="store_true", help="run what is queued, then exit")
    a = ap.parse_args(argv[1:])
    cfg: Dict[str, Any] = {}
    if a.config:
        cfg = json.loads(Path(a.config).expanduser().read_text(encoding="utf-8"))
    pick = lambda k, d=None: getattr(a, k) if getattr(a, k) not in (None, "") else cfg.get(k, d)
    delivery = pick("delivery")
    if not delivery:
        ap.error("--delivery is required (the folder runs are delivered to)")
    commands = {k: pick(k) for k in KINDS if pick(k)}
    if not commands:
        ap.error("give at least one of --generate / --score / --train")
    cwd = pick("cwd")
    runner = Runner(
        spool=Path(os.path.expanduser(pick("spool", "/var/lib/chachkalica-synth"))),
        delivery=Path(os.path.expanduser(delivery)),
        commands=commands, cwd=Path(os.path.expanduser(cwd)) if cwd else None,
        env={str(k): str(v) for k, v in (cfg.get("env") or {}).items()},
        poll=float(pick("poll", 3.0)),
        log=lambda m: print(m, flush=True),
    )
    if not os.access(runner.spool, os.W_OK):
        print(f"cannot write to {runner.spool}: is the node installed with NODE_SYNTH_DIR, "
              f"and are you the user who ran its installer?", file=sys.stderr)
        return 1
    print(f"chk_runner: {', '.join(sorted(commands))} jobs from {runner.spool}, runs into {runner.delivery}", flush=True)
    try:
        runner.loop(once=a.once)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
