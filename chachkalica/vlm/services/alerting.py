"""A VLM used as an alerter: the answer names a class, and naming it is the alert.

The evaluate-a-model popups (a dataset's, a video test set's) offer a VLM next to
the detectors. A VLM draws no boxes, so what it is judged on is the one thing an
alerting deployment does with it: ask about a frame, and page someone when the
answer contains one of the class names. :func:`alert_classes` is that rule —
the same name matching :mod:`vlm.services.grading` scores dataset runs with, so
the dataset report and the video alerts page agree about what "it alerted" means.
"""

from __future__ import annotations

from vlm.services import grading

#: Value the model-source radio posts for a VLM. Not a model_source of the
#: detector rows (EvalRun, DatasetInferenceRun …) — only VideoEvalRun stores it.
VLM = "vlm"
CHOICE = (VLM, "VLM — alerting (the answer names a class → alert)")


def default_prompt(classes) -> str:
    """An alerting prompt for ``classes`` — a starting point the form pre-fills."""
    names = ", ".join(classes) or "<class>"
    return (
        f"Look at this image. Which of the following are present: {names}? "
        f"Answer only with the names of those that are clearly present, separated by "
        f"commas. If none of them are present, answer exactly: none."
    )


def alert_classes(text: str, classes, *, negation: bool = False,
                  alias_map: dict | None = None) -> list[str]:
    """The classes an answer alerts on: every class whose name appears in it."""
    return grading.predict_classes(
        text, grading.compile_matchers(classes, alias_map), negation=negation)


def model_choices():
    """``[(VlmModel, weights cached?)]`` for the model picker."""
    from vlm.models import VlmModel
    from vlm.weights_catalog import is_cached

    return [(m, is_cached(m.weights)) for m in VlmModel.objects.order_by("name")]


def parse_form(post) -> tuple[dict | None, str | None]:
    """The VLM half of a step-2 POST: ``({"model", "prompt", "negation"}, None)``."""
    from vlm.models import VlmModel
    from vlm.weights_catalog import is_cached

    model = VlmModel.objects.filter(pk=post.get("vlm_model") or None).first()
    if model is None:
        return None, "Choose a VLM."
    if not is_cached(model.weights):
        return None, (f"{model.name}: {model.weights} is not in data/hf_cache, so it "
                      f"cannot load.")
    prompt = (post.get("vlm_prompt") or "").strip()
    if not prompt:
        return None, "The prompt is empty."
    return {"model": model, "prompt": prompt,
            "negation": bool(post.get("negation_aware"))}, None
