"""Folder lookups, tree helpers and folder/row moves, scoped to the admin
front a request is on. Both the classic folder bar (``mixin.py``) and the
console API go through the create/rename/move/delete helpers here, so the
two fronts can't drift apart."""

from django.contrib.contenttypes.models import ContentType
from django.db import transaction

from admin_folders.models import AdminFolder, FolderItem
from admin_sections.models import AdminSection

PATH_SEP = " / "


class FolderError(ValueError):
    """A folder operation refused for a reason worth showing the user."""


def current_section(request):
    """The ``AdminSection`` ``request`` is on, or None on the main admin."""
    slug = getattr(request, "admin_section_slug", None)
    return AdminSection.objects.filter(slug=slug).first() if slug else None


def folders_for(model, request):
    """This model's folders on ``request``'s admin front (the whole tree)."""
    return AdminFolder.objects.filter(
        content_type=ContentType.objects.get_for_model(model),
        section=current_section(request),
    )


def get_folder(model, request, folder_id):
    """One folder by id, or None if it doesn't exist *on this front for this
    model* — so a stale or hand-edited ``?folder=`` can't reach another
    model's or another section's folder."""
    try:
        return folders_for(model, request).filter(pk=int(folder_id)).first()
    except (TypeError, ValueError):
        return None


def filed_ids(folders):
    """``{folder_id: [object_id, ...]}`` for ``folders``, in one query."""
    out = {f.pk: [] for f in folders}
    for folder_id, object_id in FolderItem.objects.filter(folder__in=folders).values_list("folder_id", "object_id"):
        out[folder_id].append(object_id)
    return out


# ── tree helpers over an already-loaded list of one front's folders ──────────

def children_map(folders):
    """``{parent_id or None: [folder, ...]}``, each list in name order."""
    out = {}
    for f in sorted(folders, key=lambda f: f.name.lower()):
        out.setdefault(f.parent_id, []).append(f)
    return out


def subtree_ids(folder_id, children):
    """``folder_id`` and every folder below it."""
    out, stack = [], [folder_id]
    while stack:
        fid = stack.pop()
        out.append(fid)
        stack.extend(c.pk for c in children.get(fid, []))
    return out


def ancestors(folder, by_id):
    """Top-level folder first, ``folder`` itself last."""
    chain, seen = [], set()
    while folder is not None and folder.pk not in seen:
        seen.add(folder.pk)
        chain.append(folder)
        folder = by_id.get(folder.parent_id)
    return chain[::-1]


def path_label(folder, by_id, sep=PATH_SEP):
    return sep.join(f.name for f in ancestors(folder, by_id))


def tree_order(children, parent_id=None, depth=0):
    """``[(folder, depth), ...]`` depth-first, for indented pickers."""
    out = []
    for f in children.get(parent_id, []):
        out.append((f, depth))
        out.extend(tree_order(children, f.pk, depth + 1))
    return out


# ── row moves ────────────────────────────────────────────────────────────────

def move_to_folder(model, request, objects, folder):
    """File ``objects`` into ``folder`` on ``request``'s front, taking them out
    of whatever folder they were in there — or back to the root if ``folder``
    is None. Other fronts' folders are left alone."""
    pks = [str(obj.pk) for obj in objects]
    FolderItem.objects.filter(folder__in=folders_for(model, request), object_id__in=pks).delete()
    if folder is not None:
        FolderItem.objects.bulk_create([FolderItem(folder=folder, object_id=pk) for pk in pks])


# ── folder operations ────────────────────────────────────────────────────────

def _siblings(model, request, parent):
    return folders_for(model, request).filter(parent=parent)


def create_folder(model, request, name, parent=None):
    """``(folder, created)`` — an existing sibling of that name is reused."""
    name = (name or "").strip()[:100]
    if not name:
        raise FolderError("Give the folder a name.")
    return AdminFolder.objects.get_or_create(
        content_type=ContentType.objects.get_for_model(model),
        section=current_section(request),
        parent=parent,
        name=name,
    )


def rename_folder(model, request, folder, name):
    name = (name or "").strip()[:100]
    if not name:
        raise FolderError("Give the folder a name.")
    if name != folder.name and _siblings(model, request, folder.parent).filter(name=name).exists():
        raise FolderError(f"A folder named “{name}” already exists here.")
    folder.name = name
    folder.save(update_fields=["name"])


def move_folder(model, request, folder, parent):
    """Put ``folder`` (with everything under it) inside ``parent``, or at the
    top level when ``parent`` is None."""
    node = parent
    while node is not None:
        if node.pk == folder.pk:
            raise FolderError("A folder can't go inside itself or one of its own subfolders.")
        node = node.parent
    if _siblings(model, request, parent).filter(name=folder.name).exclude(pk=folder.pk).exists():
        where = f"“{parent.name}” already has" if parent else "The top level already has"
        raise FolderError(f"{where} a folder named “{folder.name}”.")
    folder.parent = parent
    folder.save(update_fields=["parent"])


def _free_sibling_name(model, request, parent, wanted, exclude_pks):
    taken = set(_siblings(model, request, parent).exclude(pk__in=exclude_pks).values_list("name", flat=True))
    name, n = wanted, 1
    while name in taken:
        n += 1
        suffix = f" ({n})"
        name = wanted[:100 - len(suffix)] + suffix
    return name


@transaction.atomic
def delete_folder(model, request, folder):
    """Delete ``folder`` only: its rows and subfolders move up one level (a
    subfolder whose name clashes up there gets a `` (2)`` suffix). Rows are
    never deleted. Returns where things went (the parent, or None)."""
    parent = folder.parent
    # A row is in at most one folder per front, so it can't already be in
    # the parent — re-pointing its FolderItem never trips the unique rule.
    if parent is None:
        folder.items.all().delete()
    else:
        folder.items.update(folder=parent)
    # The folder still sits up there until the end; move it out of the way
    # of the unique rule so a child of the same name can take its place.
    AdminFolder.objects.filter(pk=folder.pk).update(name=f"__deleting_{folder.pk}")
    for child in list(folder.children.all()):
        child.name = _free_sibling_name(model, request, parent, child.name, [child.pk, folder.pk])
        child.parent = parent
        child.save(update_fields=["parent", "name"])
    folder.delete()
    return parent


# ── read-only lookups for other apps ─────────────────────────────────────────

def paths_by_object(model):
    """``{object_id: "Top / Sub"}`` -- the folder each row of ``model`` is filed
    in, as its full path. The main front's folder wins; a row filed only on a
    project front gets that front's folder. Unfiled rows are absent."""
    folders = list(AdminFolder.objects.filter(content_type=ContentType.objects.get_for_model(model)))
    by_id = {f.pk: f for f in folders}
    out, from_main = {}, set()
    for folder_id, object_id in FolderItem.objects.filter(folder__in=folders).values_list("folder_id", "object_id"):
        folder = by_id[folder_id]
        on_main = folder.section_id is None
        if object_id in out and (object_id in from_main or not on_main):
            continue
        out[object_id] = path_label(folder, by_id)
        if on_main:
            from_main.add(object_id)
    return out
