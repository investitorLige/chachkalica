"""The folder layer mixed into every registered ModelAdmin (see apps.py).

Navigation is a ``?folder=<id>`` query param on the changelist. It's dropped
from what ChangeList treats as field lookups (so it isn't rejected as an
unknown filter) but kept in ``cl.params``, which is what every sort / page /
filter link and the "back to list" after editing a row are built from — so
all of those stay in the folder you were in.

Folders nest. The bar shows a breadcrumb to the open folder and that
folder's subfolders (the top-level folders at the root).

* no ``folder`` — the root: unfiled rows only, except while searching, where
  every folder is searched (otherwise a filed row would be unfindable from
  the root).
* ``folder=<id>`` — rows filed directly in that folder; while searching, its
  whole subtree.
* ``folder=all`` — everything, ignoring folders.

Folder counts include everything below the folder.

Popups (raw-id / related-object pickers) are never folder-scoped.
"""

from django.contrib import messages
from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.contrib.admin.options import IS_POPUP_VAR
from django.contrib.admin.views.main import PAGE_VAR
from django.core.exceptions import PermissionDenied
from django.http import HttpResponseRedirect, QueryDict
from django.template.response import TemplateResponse

from admin_folders.services import (
    FolderError, ancestors, children_map, create_folder, delete_folder, filed_ids, folders_for, get_folder,
    move_folder, move_to_folder, path_label, rename_folder, subtree_ids, tree_order,
)

FOLDER_VAR = "folder"
ALL_FOLDERS = "all"
FOLDER_OP_VAR = "_folder_op"
MOVE_ACTION_NAME = "move_to_folder"
ROOT_CHOICE = "root"


class FolderChangeList:
    """Mixed in front of whatever ChangeList class the admin itself uses."""

    folder_nav = None

    def get_filters_params(self, params=None):
        lookup_params = super().get_filters_params(params)
        lookup_params.pop(FOLDER_VAR, None)
        return lookup_params

    def get_queryset(self, request, exclude_parameters=None):
        qs = super().get_queryset(request, exclude_parameters)
        if self.is_popup or _explicit_action_selection(request):
            return qs
        if self.folder_nav is None:
            self._load_folders(request)
        current = self.folder_nav["current"]
        if current is not None:
            ids = subtree_ids(current.pk, self._children) if self.query else [current.pk]
            return qs.filter(pk__in=[pk for fid in ids for pk in self._filed[fid]])
        if not self.folder_nav["showing_all"] and not self.query:
            return qs.exclude(pk__in=[pk for pks in self._filed.values() for pk in pks])
        return qs

    def _load_folders(self, request):
        folders = list(folders_for(self.model, request))
        self._filed = filed_ids(folders)
        self._children = children = children_map(folders)
        by_id = {f.pk: f for f in folders}
        raw = self.params.get(FOLDER_VAR)
        current = next((f for f in folders if str(f.pk) == raw), None)

        # Counts only what this front can actually see — leaves out rows that
        # were deleted after being filed, and on a section front, anything
        # outside that section.
        all_filed = [pk for pks in self._filed.values() for pk in pks]
        visible = {str(pk) for pk in self.root_queryset.filter(pk__in=all_filed).values_list("pk", flat=True)}

        def count(folder):
            return sum(1 for fid in subtree_ids(folder.pk, children) for pk in self._filed[fid] if pk in visible)

        def url(folder):
            return self.get_query_string({FOLDER_VAR: folder.pk}, [PAGE_VAR])

        def entry(folder, **extra):
            return {"folder": folder, "count": count(folder), "url": url(folder), **extra}

        path = ancestors(current, by_id) if current else []
        shown = children.get(current.pk if current else None, [])
        # A folder can't move into itself or below itself.
        blocked = set(subtree_ids(current.pk, children)) if current else set()

        root_url = self.get_query_string(remove=[FOLDER_VAR, PAGE_VAR])
        self.folder_nav = {
            "current": current,
            "showing_all": raw == ALL_FOLDERS,
            "searching_all": current is None and raw != ALL_FOLDERS and bool(self.query),
            "searching_subtree": current is not None and bool(self.query) and bool(children.get(current.pk)),
            "root_url": root_url,
            "up_url": url(path[-2]) if len(path) > 1 else root_url,
            "all_url": self.get_query_string({FOLDER_VAR: ALL_FOLDERS}, [PAGE_VAR]),
            "path": [{"folder": f, "url": url(f)} for f in path],
            "parent": path[-2] if len(path) > 1 else None,
            "folders": [entry(f, active=False) for f in shown],
            "tree": [
                {**entry(f), "depth": depth, "label": path_label(f, by_id), "indent": " " * depth,
                 "can_hold_current": f.pk not in blocked}
                for f, depth in tree_order(children)
            ],
        }


def _explicit_action_selection(request) -> bool:
    """An action POST that names its rows (not "select all N").

    Django runs a changelist action against the changelist queryset, then
    narrows it to the posted pks. The folder only says where you were
    looking, and the posted pks already say which rows. So scoping by folder
    here would drop rows that sit in another folder. The React console hits
    this because it posts actions to the bare changelist URL, with no
    ``?folder=``. "Select all" (``select_across``) means every row in the
    current view, so it keeps the folder.
    """
    return (
        request.method == "POST"
        and bool(request.POST.getlist(ACTION_CHECKBOX_NAME))
        and request.POST.get("select_across") != "1"
    )


_changelist_cache = {}


def folder_changelist_for(base_cls):
    if base_cls not in _changelist_cache:
        _changelist_cache[base_cls] = type(base_cls.__name__, (FolderChangeList, base_cls), {})
    return _changelist_cache[base_cls]


def _tree_choices(model, request):
    folders = list(folders_for(model, request))
    by_id = {f.pk: f for f in folders}
    return [
        {"folder": f, "depth": depth, "indent": " " * depth, "label": path_label(f, by_id)}
        for f, depth in tree_order(children_map(folders))
    ]


def move_to_folder_action(modeladmin, request, queryset):
    """Same intermediate-page shape as admin_sections' ``add_to_section``:
    the first pass renders a destination picker, which re-posts the
    selection with ``apply`` set. A new folder is made inside the folder the
    changelist is showing."""
    model = modeladmin.model
    opts = model._meta
    here = get_folder(model, request, request.GET.get(FOLDER_VAR))

    if request.POST.get("apply"):
        new_name = request.POST.get("new_folder", "").strip()
        choice = request.POST.get("folder")
        if new_name:
            folder, _ = create_folder(model, request, new_name, parent=here)
        elif choice == ROOT_CHOICE:
            folder = None
        else:
            folder = get_folder(model, request, choice)
            if folder is None:
                modeladmin.message_user(request, "Pick a destination folder.", level=messages.WARNING)
                return None
        objects = list(queryset)
        move_to_folder(model, request, objects, folder)
        where = f"“{folder.name}”" if folder else "the root"
        modeladmin.message_user(request, f"Moved {len(objects)} {opts.verbose_name_plural} to {where}.")
        return None

    context = {
        **modeladmin.admin_site.each_context(request),
        "title": "Move to folder",
        "opts": opts,
        "objects": queryset,
        "folders": _tree_choices(model, request),
        "here": here,
        "action": MOVE_ACTION_NAME,
        "root_choice": ROOT_CHOICE,
        "selected": [str(obj.pk) for obj in queryset],
        "action_checkbox_name": ACTION_CHECKBOX_NAME,
    }
    return TemplateResponse(request, "admin/admin_folders/move_to_folder_confirmation.html", context)


move_to_folder_action.short_description = "Move to folder…"


class FolderAdmin:
    """Mixed into every registered ModelAdmin's class by apps.py."""

    def get_changelist(self, request, **kwargs):
        return folder_changelist_for(super().get_changelist(request, **kwargs))

    def get_actions(self, request):
        actions = super().get_actions(request)
        # Folders never touch the rows themselves, so view permission is
        # enough — read-only run tabs can be organized too.
        if self.actions is not None and IS_POPUP_VAR not in request.GET and self.has_view_or_change_permission(request):
            actions[MOVE_ACTION_NAME] = (
                move_to_folder_action, MOVE_ACTION_NAME, move_to_folder_action.short_description,
            )
        return actions

    def changelist_view(self, request, extra_context=None):
        if request.method == "POST" and FOLDER_OP_VAR in request.POST:
            return self._folder_op(request)
        return super().changelist_view(request, extra_context)

    def save_model(self, request, obj, form, change):
        """A row added from inside a folder lands in that folder. The add
        form carries the changelist's query string as ``_changelist_filters``."""
        super().save_model(request, obj, form, change)
        if change:
            return
        preserved = QueryDict(request.GET.get("_changelist_filters", ""))
        folder = get_folder(self.model, request, preserved.get(FOLDER_VAR))
        if folder is not None:
            move_to_folder(self.model, request, [obj], folder)

    def _folder_op(self, request):
        """Create / rename / move / delete a folder from the changelist's
        folder bar, then come back to the changelist. A new folder is made
        inside the one being shown; deleting one opens its parent."""
        if not self.has_view_or_change_permission(request):
            raise PermissionDenied
        op = request.POST[FOLDER_OP_VAR]
        params = request.GET.copy()
        params.pop(PAGE_VAR, None)
        name = request.POST.get("name", "")
        here = get_folder(self.model, request, params.get(FOLDER_VAR))

        try:
            if op == "create":
                folder, created = create_folder(self.model, request, name, parent=here)
                params[FOLDER_VAR] = str(folder.pk)
                if not created:
                    self.message_user(request, f"Folder “{folder.name}” already exists — opened it.", level=messages.INFO)
            else:
                folder = get_folder(self.model, request, request.POST.get("folder"))
                if folder is None:
                    self.message_user(request, "That folder no longer exists.", level=messages.WARNING)
                    params.pop(FOLDER_VAR, None)
                elif op == "rename":
                    rename_folder(self.model, request, folder, name)
                elif op == "move":
                    raw = request.POST.get("parent")
                    parent = None if raw == ROOT_CHOICE else get_folder(self.model, request, raw)
                    if raw != ROOT_CHOICE and parent is None:
                        raise FolderError("Pick where to move the folder.")
                    move_folder(self.model, request, folder, parent)
                elif op == "delete":
                    old = folder.name
                    parent = delete_folder(self.model, request, folder)
                    if parent is None:
                        params.pop(FOLDER_VAR, None)
                    else:
                        params[FOLDER_VAR] = str(parent.pk)
                    where = f"“{parent.name}”" if parent else "the root"
                    self.message_user(request, f"Deleted folder “{old}” — its rows and subfolders moved up to {where}.")
        except FolderError as e:
            self.message_user(request, str(e), level=messages.ERROR)

        query = params.urlencode()
        return HttpResponseRedirect(request.path + (f"?{query}" if query else ""))
