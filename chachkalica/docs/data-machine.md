# Data machine

One machine on the LAN holds every project's files, the database and the job queues.
Any number of fronts attach to it and show the same thing. GPU work runs on nodes, CPU
work on the front that started it. Code: `datamachine/`. Page: **Settings → Data machine**.

## What the data machine needs

- Linux, SSH, Docker with the compose plugin, and `rsync`.
- An SSH user that can run docker and write to the data folder. If it cannot yet, for
  user `chachka` and the disk `/mnt/data`:

  ```
  sudo usermod -aG docker chachka
  sudo install -d -o chachka -g chachka /mnt/data/chachkalica
  ```

  Chackalica always uses a folder named `chachkalica` inside the data folder you enter. It
  creates it when the user may, and refuses one that holds other files.
- Ports 22, 5432 and 6379 reachable from the fronts only. Docker's published ports
  bypass ufw; they are bound to the LAN address.
- `datamachine/files/check.sh` prints its disks, memory and network. It changes nothing.

## Moving this front's data there

1. Settings → Data machine: enter the address, SSH user and data folder, add the shown key to
   `~/.ssh/authorized_keys` of that user, **Save and test**.
2. **Set up this machine**: folders, Postgres, Redis, generated passwords.
3. **Start copying**. Everything keeps working. It can be stopped and repeated.
4. **Switch over**, with nothing running. It stops the app and Label Studio, copies what
   changed, compares both sides, moves the database, compares row counts, renames
   `data/` to `data.local/`, mounts the data machine in its place, restarts everything.
   A failure on the way restarts everything on the local data.

`data.local/` and the old Postgres volume are never deleted by the app. They are the way
back: **Detach** restores exactly them, without anything done on the data machine since.

## Adding a front

On a new machine: clone the repo, set `DJANGO_CSRF_TRUSTED_ORIGINS` in `.env`, and start it
with `docker-compose.front.yml` (the command is at the top of that file). Open
`/app/`, enter the setup code from `docker compose logs web`, attach, sign in.

All fronts must run the same version. One with older code than the database refuses to
start; one with newer code migrates the database.

## How it works

| | |
|---|---|
| Settings | `front/data-machine.json` on the front (0600), not in the database: that is on the data machine |
| Passwords, dumps | `~/.chachkalica-server` of the SSH user on the data machine, not in the data folder, which may be shared over NFS |
| Files | `rclone mount` over SFTP, in the container `chachkalica-data-mount`, on the host's `data/` |
| Cache | `front/cache`. Files unused for 7 days go; 15% of the disk always stays free. Below that, files leave the cache within a minute |
| Changes by other fronts | seen within 60 s |
| `chachkalica-data-watch` | restarts containers left on an old mount after the mount had to start again |
| Queues | `default@<front>`, `metrics@<front>`; `gpu` is common. The front called `main` has no suffix |
| Label Studio, GPU services | stay on the front that was moved ("home"); others reach them at its address |
| Data machine away | pages say so, jobs wait up to 10 minutes; it reconnects by itself |

Hardlinks cannot be made through the mount (the code copies instead). Existing ones stay.

If the data machine is gone for good, on the front:
`docker compose exec web python manage.py data_machine switch detach --force`.

## Project folders

After the switch, **Sort into project folders** on the same page (or `manage.py data_machine
organize`, `--dry-run`, `--undo`) moves every item to the folder of the project it is tagged
with: `projects/<slug>/`, `shared/` when several use it, `unsorted/` when none does. Each old
name becomes a link, so stored paths, configs and Label Studio tasks keep working. Each project
also gets `project.json` and `nodes/<node>.json`; `index.json` lists everything. From then on
the home front repeats it every 15 minutes. Items changed in the last 15 minutes wait.

On the data machine itself, never delete `source/<name>` by hand: that is only the link.
"Delete with files" in the console handles it. What other code deletes ends up in
`archive/deleted/`, which nothing empties.

`organize --archive <path>…` sets aside folders no row owns in `archive/unused/`. Do not
archive `training/runs/exports` or `training/runs/run51_killed_backup`: rows point into both.

Not done yet: several label sets on one copy of a dataset's images (`shared/` label sets).
