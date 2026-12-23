"""Where each item goes when the data is split into one folder per project.

Only plans: nothing is moved. An item whose rows sit in one project goes under
``projects/<slug>/``, one used in several goes to ``shared/``, one in none goes
to ``unsorted/`` (assign it a project first). See docs/data-machine.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from fleet.services import data_manifest

#: (today's prefix, its name inside a project folder); first match wins.
RENAMES = (
    ("source/", "datasets/"),
    ("target/", "labels/"),
    ("videos/evals/", "evals/videos/"),
    ("videos/", "videos/"),
    ("training/", "training/"),
)


@dataclass(frozen=True)
class Move:
    src: str
    dst: str
    place: str      # "projects/<slug>", "shared" or "unsorted"
    kind: str


def place_for(projects: list[str]) -> str:
    if not projects:
        return "unsorted"
    return f"projects/{projects[0]}" if len(projects) == 1 else "shared"


def inner_path(rel: str) -> str | None:
    for old, new in RENAMES:
        if rel.startswith(old):
            return new + rel[len(old):]
    return None


def plan(index: data_manifest.Index) -> tuple[list[Move], list[str]]:
    """The moves, and the problems that must be settled before any is made."""
    root, moves, problems = data_manifest.data_root(), [], []
    items = {**index.files, **index.folders}
    for rel, item in sorted(items.items()):
        if not (root / rel).exists():
            continue
        # Something inside another item travels with it.
        outer = index.owner_of(os.path.dirname(rel))
        if outer is not None:
            if place_for(outer.projects) != place_for(item.projects):
                problems.append(f"{rel} ({place_for(item.projects)}) is inside {outer.rel} "
                                f"({place_for(outer.projects)})")
            continue
        inner = inner_path(rel)
        if inner is None:
            problems.append(f"{rel}: no place in the new layout")
            continue
        place = place_for(item.projects)
        moves.append(Move(rel, f"{place}/{inner}", place, item.kind))
    taken: dict[str, str] = {}
    for move in moves:
        if move.dst in taken:
            problems.append(f"{move.src} and {taken[move.dst]} would both become {move.dst}")
        taken[move.dst] = move.src
    return moves, problems
