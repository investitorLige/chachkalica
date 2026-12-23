"""The console's navigation: which admin resources live under which top-level
area, in what order, plus the classic-only pages each area links out to.

Keys are ``app_label.model_name``. Every ModelAdmin registered on the admin
site that this map does not mention is appended under "More → Other" by
``nav()``, so a newly registered model is reachable in the console the moment
it is registered, before anyone curates it here. Nothing on the admin is lost.
"""

from django.contrib import admin

# (area slug, area label, [(resource key, label override or None), ...], [classic links])
# "page:<name>" is a page of the console's own, at /<area>/<name>, with no model behind it.
AREAS = [
    ("training", "Training", [
        ("training.trainingrun", "Runs"),
        ("training.gpujob", "GPU jobs"),
        ("training.finetuningrun", "Fine-tuning runs"),
        ("training.experiment", "Experiments"),
        ("training.trainedmodel", "Models"),
        ("training.runresult", "Run results"),
        ("training.exportrun", "Exports"),
    ], []),
    ("evals", "Evals", [
        ("eval_pipelines.combinedeval", "All evals"),
        ("eval_pipelines.baseeval", "Base evals"),
        ("eval_pipelines.batchdetecteval", "Batch detect"),
        ("eval_pipelines.peopledetectfirsteval", "People first"),
        ("eval_pipelines.batchpeopleeval", "Batch people"),
        ("eval_pipelines.peoplegatebatcheval", "People gate → batch"),
        ("eval_pipelines.peoplegatefulleval", "People gate → full"),
        ("eval_pipelines.chaineval", "Chain"),
        # Also listed under Video, its home; shown here so every eval is in one place.
        ("videos.videoevalrun", "Video evals"),
        # Also under More → VLM, its home; a graded dataset run is an eval too.
        ("vlm.vlmdatasetrun", "VLM evals"),
    ], []),
    ("datasets", "Datasets", [
        ("fleet.dataset", "Datasets"),
        ("fleet.datasetinferencerun", "Inference runs"),
        ("fleet.datasetmeasurerun", "Measure runs"),
        ("fleet.groundingsamrun", "Grounding SAM runs"),
        ("fleet.imagesource", "Image sources"),
        ("fleet.tagset", "Tag sets"),
    ], []),
    ("synthetic", "Synthetic", [
        ("synthgen.synthrun", "Runs"),
        ("synthgen.generationjob", "Generate"),
        ("synthgen.scoringjob", "Score"),
        ("synthgen.synthframe", "Frames"),
        ("synthgen.synthmigration", "Migrations"),
    ], []),
    ("fleet", "Fleet", [
        ("fleet.annotator", "Annotators"),
        ("fleet.project", "Projects"),
    ], []),
    ("bundles", "Bundles", [
        ("benchmarks.bundlebenchmark", "Benchmarks"),
        ("training.buildnode", "Build nodes"),
    ], [("Arch console", "/admin/benchmarks/")]),
    ("engines", "Engines", [
        ("training.engine", "Engines"),
    ], []),
    ("cameras", "Cameras", [
        ("cameras.camera", "Cameras"),
    ], []),
    ("video", "Video", [
        ("videos.video", "Videos"),
        ("videos.videoevalrun", "Video evals"),
        ("videos.videotestset", "Test sets"),
        ("videos.videoannotationproject", "Annotation projects"),
        ("videos.inferencejob", "Inference jobs"),
        ("videos.frameextractionjob", "Frame extraction"),
        ("videos.renderpreset", "Render presets"),
        ("videos.marketingvideo", "Marketing videos"),
    ], []),
    ("settings", "Settings", [
        ("page:data-machine", "Data machine"),
        ("fleet.fleetsettings", "Fleet settings"),
        ("training.trainingsettings", "Training settings"),
        ("admin_sections.adminsection", "Projects"),
        ("auth.user", "Users"),
    ], []),
    ("more", "More", [
        ("marketing_studio.video", "Studio videos"),
        ("marketing_studio.render", "Studio renders"),
        ("marketing_studio.renderpreset", "Studio presets"),
        ("genaug.augsession", "GenAug sessions"),
        ("genaug.augbuild", "GenAug builds"),
        ("genaug.augprompt", "GenAug prompts"),
        ("vlm.vlmmodel", "VLM models"),
        ("vlm.vlmvideo", "VLM videos"),
        ("vlm.vlmrun", "VLM runs"),
        ("vlm.vlmdatasetrun", "VLM dataset runs"),
        ("vlm.vlmcorrectionrun", "VLM corrections"),
        ("trash.trashitem", "Trash"),
    ], [("RQ queues", "/django-rq/")]),
]

# Grouping labels for the "More" area's sub-nav.
MORE_GROUPS = {
    "marketing_studio": "Marketing studio",
    "genaug": "Generative augmentation",
    "vlm": "VLM",
    "trash": "Files",
}


# Registered for the admin index only; not real tables, or covered by a link.
HIDDEN = {"django_rq.dashboard"}


def key_for(model):
    return f"{model._meta.app_label}.{model._meta.model_name}"


def nav(site=None):
    site = site or admin.site
    registered = {key_for(m): m for m in site._registry}
    seen = set()
    areas = []
    for slug, label, resources, links in AREAS:
        items = []
        for key, override in resources:
            if key.startswith("page:"):
                items.append({"key": key.removeprefix("page:"), "label": override, "group": None})
                continue
            model = registered.get(key)
            if model is None:
                continue
            seen.add(key)
            items.append({
                "key": key,
                "label": override or str(model._meta.verbose_name_plural).capitalize(),
                "group": MORE_GROUPS.get(model._meta.app_label) if slug == "more" else None,
            })
        areas.append({
            "slug": slug,
            "label": label,
            "resources": items,
            "links": [{"label": l, "href": h} for l, h in links],
        })
    leftovers = [
        {"key": k, "label": str(m._meta.verbose_name_plural).capitalize(), "group": "Other"}
        for k, m in sorted(registered.items()) if k not in seen and k not in HIDDEN
    ]
    if leftovers:
        areas[-1]["resources"].extend(leftovers)
    return areas
