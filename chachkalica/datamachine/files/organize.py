"""Runs ON THE DATA MACHINE (``python3 -c <this> <root>``), given a JSON job on stdin.

Files each item into its project folder and leaves a relative link at its old name,
so every stored path keeps working. Standard library only, and only renames: both
places are on one disk. Keeps ``layout.json``: old name -> where the real thing is.

Every step is safe to repeat. Nothing is ever deleted except links this script made
and empty folders; what a front deleted through a link goes to ``archive/deleted``.
"""

import json
import os
import sys
import time


def main(root, job):
    ledger_path = os.path.join(root, "layout.json")
    try:
        with open(ledger_path) as handle:
            ledger = json.load(handle)
    except FileNotFoundError:
        ledger = {}
    out = {"moved": 0, "waiting": [], "problems": [], "archived": [], "gone": 0}

    def full(rel):
        path = os.path.normpath(os.path.join(root, rel))
        if not path.startswith(root + os.sep):
            raise ValueError(rel)
        return path

    def save():
        with open(ledger_path + ".tmp", "w") as handle:
            json.dump(ledger, handle, indent=1, sort_keys=True)
        os.replace(ledger_path + ".tmp", ledger_path)

    def link(old, real):
        os.symlink(os.path.relpath(real, os.path.dirname(old)), old + ".chk-link")
        try:
            os.rename(old + ".chk-link", old)
        except OSError:
            os.unlink(old + ".chk-link")
            raise

    def tidy(path):
        """Drop folders a move left empty, up to the root's own."""
        path = os.path.dirname(path)
        while path.count(os.sep) > root.count(os.sep) + 1:
            try:
                os.rmdir(path)
            except OSError:
                return
            path = os.path.dirname(path)

    def put_back(rel):
        """The real thing at its old name again, instead of the link."""
        old, real = full(rel), full(ledger[rel])
        if os.path.islink(old) and os.path.lexists(real):
            os.unlink(old)
            try:
                os.rename(real, old)
            except OSError:
                link(old, real)
                raise
            tidy(real)
        ledger.pop(rel)

    def file_away(rel, dst):
        old, want = full(rel), full(dst)
        if os.path.islink(old):
            if rel not in ledger:
                return  # a link that was in the data all along
            real = full(ledger[rel])
            if real == want or not os.path.lexists(real):
                return
            if os.path.lexists(want):
                raise ValueError(dst + " already exists")
            os.makedirs(os.path.dirname(want), exist_ok=True)
            os.rename(real, want)  # the project changed
            os.unlink(old)
            link(old, want)
            tidy(real)
        elif os.path.lexists(old):
            if time.time() - os.stat(old).st_mtime < job.get("settle", 0):
                out["waiting"].append(rel)  # may still be being written
                return
            if os.path.lexists(want):
                # Writing a file through a link replaces the link: the new one wins.
                if not (os.path.isfile(old) and os.path.isfile(want) and ledger.get(rel) == dst):
                    raise ValueError(dst + " already exists")
            os.makedirs(os.path.dirname(want), exist_ok=True)
            os.rename(old, want)
            try:
                link(old, want)
            except OSError:
                os.rename(want, old)
                raise
        else:
            return
        ledger[rel] = dst
        out["moved"] += 1

    try:
        for rel in job.get("put_back", sorted(ledger) if job.get("undo") else []):
            # What was asked for, and anything filed separately inside it.
            for known in [k for k in ledger if k == rel or k.startswith(rel + "/")]:
                try:
                    put_back(known)
                    out["moved"] += 1
                except (OSError, ValueError) as exc:
                    out["problems"].append("%s: %s" % (known, exc))
        if "moves" in job:
            for rel, real_rel in sorted(ledger.items()):
                old, real = full(rel), full(real_rel)
                if not os.path.lexists(old) and os.path.lexists(real):
                    # Deleted by name on a front, which removed only the link.
                    keep = full("archive/deleted/%s/%s" % (time.strftime("%Y%m%d-%H%M%S"), rel))
                    os.makedirs(os.path.dirname(keep), exist_ok=True)
                    os.rename(real, keep)
                    tidy(real)
                elif os.path.islink(old) and os.path.isdir(real) and not os.listdir(real):
                    os.unlink(old)  # emptied through the link
                    os.rmdir(real)
                    tidy(real)
                elif os.path.islink(old) and not os.path.lexists(real):
                    os.unlink(old)
                else:
                    continue
                ledger.pop(rel)
                out["gone"] += 1
            for rel, dst in job["moves"]:
                try:
                    file_away(rel, dst)
                except (OSError, ValueError) as exc:
                    out["problems"].append("%s: %s" % (rel, exc))
        for rel in job.get("archive", []):
            old, keep = full(rel), full("archive/unused/" + rel)
            if os.path.lexists(old) and not os.path.lexists(keep):
                os.makedirs(os.path.dirname(keep), exist_ok=True)
                os.rename(old, keep)
                out["archived"].append(rel)
    finally:
        save()

    for rel, body in job.get("files", {}).items():
        path = full(rel)
        text = json.dumps(body, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        try:
            with open(path, encoding="utf-8") as handle:
                if handle.read() == text:
                    continue
        except (OSError, ValueError):
            pass
        if rel.endswith("/chachkalica.json") and not os.path.isdir(os.path.dirname(path)):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(path + ".tmp", path)
    # Node files of nodes a project no longer uses.
    for folder, names in job.get("only", {}).items():
        path = full(folder)
        for name in os.listdir(path) if os.path.isdir(path) else []:
            if name.endswith(".json") and name not in names:
                os.unlink(os.path.join(path, name))
    out["filed"] = len(ledger)
    return out


if __name__ == "__main__":
    import fcntl

    top = os.path.realpath(sys.argv[1])
    with open(os.path.join(top, "layout.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # several fronts may ask at once
        print(json.dumps(main(top, json.load(sys.stdin))))
