"""Turn a rendered admin action page into a form the console draws natively.

Admin actions with an intermediate page (Evaluate, Export, Launch run, Merge,
...) render a hand-written template whose ``<form>`` re-posts to the same
action with ``apply`` set. Rather than rewrite each one, the console parses
that form out of the rendered HTML (its controls, labels, help text, the
``data-*`` attributes that show a row only for some pipelines, the section
headings and the submit buttons) and posts the values back to the same action
function. The template stays the single definition of the form.

Only structure is read; scripts are ignored, so JS-only conveniences on those
pages (bundle sync, tag-availability panels) don't come along.
"""

import re
from html.parser import HTMLParser

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
BLOCK_TEXT = {"p", "li", "dd", "dt", "td", "th"}
SKIP = {"script", "style", "noscript", "template"}
WS = re.compile(r"\s+")


class Node:
    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag, attrs=None, parent=None):
        self.tag = tag
        self.attrs = dict(attrs or {})
        self.children = []
        self.parent = parent

    def text(self):
        out = []
        for c in self.children:
            if isinstance(c, str):
                out.append(c)
            elif c.tag not in SKIP and c.tag not in ("select", "textarea", "input", "button"):
                out.append(c.text())
        return WS.sub(" ", "".join(out)).strip()

    def iter(self):
        for c in self.children:
            if isinstance(c, Node):
                yield c
                yield from c.iter()

    def classes(self):
        return set((self.attrs.get("class") or "").split())

    def ancestors(self):
        n = self.parent
        while n is not None:
            yield n
            n = n.parent


class _Builder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs, self.cur)
        self.cur.children.append(node)
        if tag not in VOID:
            self.cur = node

    def handle_startendtag(self, tag, attrs):
        self.cur.children.append(Node(tag, attrs, self.cur))

    def handle_endtag(self, tag):
        n = self.cur
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None and n.parent is not None:
            self.cur = n.parent

    def handle_data(self, data):
        self.cur.children.append(data)


def parse_dom(html):
    b = _Builder()
    b.feed(html)
    return b.root


def _content_root(root):
    # Django admin puts the page body in #content; fall back to the whole page.
    for n in root.iter():
        if n.attrs.get("id") == "content":
            return n
    return root


def _row_of(control, form):
    """The block a control sits in: its .form-row, else its nearest block parent inside the form."""
    for a in control.ancestors():
        if a is form:
            break
        if "form-row" in a.classes() or a.tag in ("fieldset", "tr", "li") or a.tag == "div":
            return a
    return form


def _help(row, form):
    if row is form:
        return ""
    parts = [n.text() for n in row.iter() if n.tag in ("p", "div", "span") and ({"help", "helptext"} & n.classes())]
    return " ".join(p for p in parts if p)


def _conditions(row, form):
    """data-* attributes on the control's row and its parents inside the form (e.g. data-pipelines)."""
    conds = {}
    for n in [row, *row.ancestors()]:
        if n is form or n is None:
            break
        for k, v in n.attrs.items():
            if k.startswith("data-") and v:
                conds.setdefault(k[5:], v.split())
    return conds


def _label_for(control, form, labels_by_for):
    cid = control.attrs.get("id")
    if cid and cid in labels_by_for:
        return labels_by_for[cid]
    for a in control.ancestors():
        if a is form:
            break
        if a.tag == "label":
            return a.text()
    row = _row_of(control, form)
    if row is not form:
        lab = next((n for n in row.iter() if n.tag == "label"), None)
        if lab is not None:
            return lab.text()
    return ""


def _clean(label):
    return label.rstrip(":").strip()


def parse_action_page(html):
    """``{title, intro, sections: [{title, fields: [...]}], hidden: [[name, value]], submits: [...]}`` or None."""
    root = parse_dom(html)
    content = _content_root(root)
    forms = [n for n in content.iter() if n.tag == "form" and (n.attrs.get("method") or "").lower() == "post"]
    if not forms:
        return None
    # The action form is the one that re-posts the action. Two-step pages (Evaluate,
    # Run inference) also carry a small "← Change model type" form that re-posts it
    # with nothing to fill in, so take the one with the most visible controls.
    def controls(f):
        return sum(1 for c in f.iter() if c.tag in ("select", "textarea") or (
            c.tag == "input" and (c.attrs.get("type") or "text").lower() not in ("hidden", "submit", "button", "reset", "image")))

    reposting = [f for f in forms if any(c.tag == "input" and c.attrs.get("name") == "action" for c in f.iter())]
    form = max(reposting, key=controls) if reposting else forms[0]

    title = ""
    for n in content.iter():
        if n.tag == "h1":
            title = n.text()
            break

    intro = []
    for n in content.iter():
        if n is form or form in list(n.ancestors()):
            continue
        if any(a is form for a in n.ancestors()):
            continue
        if n.tag in ("p", "li") and not any(a.tag in ("p", "li") for a in n.ancestors()):
            if any(x is form for x in n.iter()):
                continue
            t = n.text()
            if t and not any(a.tag in ("nav", "header", "footer") or a.attrs.get("id") in ("header", "nav-sidebar", "footer") or "breadcrumbs" in a.classes() for a in n.ancestors()):
                intro.append(t)
    intro = intro[:8]

    labels_by_for = {n.attrs["for"]: _clean(n.text()) for n in form.iter() if n.tag == "label" and n.attrs.get("for")}

    hidden, submits = [], []
    sections = [{"title": None, "fields": []}]
    by_name = {}

    def add(field):
        sections[-1]["fields"].append(field)
        by_name.setdefault(field["name"], field)

    for n in form.iter():
        if n.tag in ("h2", "h3", "legend") and n.text():
            if sections[-1]["fields"] or sections[-1]["title"]:
                sections.append({"title": n.text(), "fields": []})
            else:
                sections[-1]["title"] = n.text()
            continue
        if n.tag == "button" and (n.attrs.get("type") or "submit") == "submit":
            submits.append({"name": n.attrs.get("name"), "value": n.attrs.get("value", ""), "label": n.text() or n.attrs.get("value") or "Submit"})
            continue
        if n.tag not in ("input", "select", "textarea"):
            continue
        name = n.attrs.get("name")
        typ = (n.attrs.get("type") or ("select" if n.tag == "select" else "textarea" if n.tag == "textarea" else "text")).lower()
        if n.tag == "input" and typ == "submit":
            submits.append({"name": name, "value": n.attrs.get("value", ""), "label": n.attrs.get("value") or "Submit"})
            continue
        if not name or name == "csrfmiddlewaretoken" or typ in ("button", "reset", "image", "file"):
            continue
        if typ == "hidden":
            hidden.append([name, n.attrs.get("value", "")])
            continue
        row = _row_of(n, form)
        label = _clean(_label_for(n, form, labels_by_for))
        if typ in ("radio", "checkbox") and name in by_name and by_name[name]["type"] in ("radio", "checkboxes"):
            by_name[name]["options"].append({"value": n.attrs.get("value", "on"), "label": label or n.attrs.get("value", ""), "selected": "checked" in n.attrs})
            continue
        field = {
            "name": name,
            "type": typ,
            "label": label or name.replace("_", " ").capitalize(),
            "help": _help(row, form),
            "required": "required" in n.attrs,
            "conditions": _conditions(row, form),
            "attrs": {k: n.attrs[k] for k in ("min", "max", "step", "placeholder", "size", "rows", "pattern") if n.attrs.get(k)},
        }
        if n.tag == "select":
            field["type"] = "select"
            field["multiple"] = "multiple" in n.attrs
            opts = []
            for o in n.iter():
                if o.tag == "option":
                    group = next((a.attrs.get("label") for a in o.ancestors() if a.tag == "optgroup"), None)
                    opts.append({"value": o.attrs.get("value", o.text()), "label": o.text(), "selected": "selected" in o.attrs,
                                 "disabled": "disabled" in o.attrs, "group": group})
            field["options"] = opts
        elif n.tag == "textarea":
            field["value"] = n.text()
        elif typ == "radio":
            # The group's row label names the group; each radio's own label names the option.
            group_label = ""
            if row is not form:
                lab = next((x for x in row.iter() if x.tag == "label" and not any(c.tag == "input" for c in x.iter())), None)
                group_label = _clean(lab.text()) if lab is not None else ""
            field.update({"type": "radio", "label": group_label or name.replace("_", " ").capitalize(),
                          "options": [{"value": n.attrs.get("value", "on"), "label": label, "selected": "checked" in n.attrs}]})
        elif typ == "checkbox":
            # Several checkboxes sharing one name are a multi-pick list.
            same = [c for c in form.iter() if c.tag == "input" and c.attrs.get("name") == name and (c.attrs.get("type") or "").lower() == "checkbox"]
            if len(same) > 1:
                field.update({"type": "checkboxes", "label": name.replace("_", " ").capitalize(),
                              "options": [{"value": n.attrs.get("value", "on"), "label": label, "selected": "checked" in n.attrs}]})
            else:
                field.update({"value": n.attrs.get("value", "on"), "checked": "checked" in n.attrs})
        else:
            field["value"] = n.attrs.get("value", "")
        add(field)

    sections = [s for s in sections if s["fields"]]
    if not sections and not submits:
        return None
    return {"title": title, "intro": intro, "sections": sections, "hidden": hidden, "submits": submits}
