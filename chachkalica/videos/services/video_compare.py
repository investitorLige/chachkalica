"""Two video evals of the same clips, put head to head.

Both runs are scored by :func:`video_analytics.report` under one shared alert
rule — the same k-of-n, gap, size and class filters — over exactly the clips
both of them finished. Only the confidence is per model, because two models'
confidences are not on the same scale, so the same number is rarely a fair
operating point for both; it defaults to each run's own threshold, and the
sweeps cover every threshold anyway.

On top of the two reports this pairs what they share: each labelled incident
(caught by both, only one, or neither) and each labelled track (its found
share under A and under B), so the page can say not just "B catches 4 more
incidents" but which ones.

A is the baseline and B the challenger: every delta is ``B − A``.
"""

from __future__ import annotations

from dataclasses import replace

from training.services.eval_head_to_head import chance_note, sign_test
from videos.services import video_analytics
from videos.services.video_analytics import Rule


def _video_ids(run) -> set[int]:
    return set(run.videos.values_list("pk", flat=True))


def _scored_ids(run) -> set[int]:
    return {int(key) for key in (run.results or {})}


def comparability(a, b) -> tuple[list[str], list[str]]:
    """``(problems, warnings)`` for putting video evals ``a`` and ``b`` head to head."""
    problems, warnings = [], []
    if a.pk == b.pk:
        return ["The same run was picked twice."], warnings
    clips_a, clips_b = _video_ids(a), _video_ids(b)
    if clips_a != clips_b:
        problems.append(
            f"The runs cover different clips (A {len(clips_a)}, B {len(clips_b)}, "
            f"{len(clips_a & clips_b)} in common). A head-to-head only means something on the "
            "same footage — run both models on the same test set.")
    for label, run in (("A", a), ("B", b)):
        if not run.results:
            problems.append(f"Run {label} (#{run.pk}) has not scored any clip yet.")
    if problems:
        return problems, warnings

    common = _scored_ids(a) & _scored_ids(b)
    if not common:
        problems.append("The runs have no finished clip in common.")
        return problems, warnings
    missing = len(clips_a) - len(common)
    if missing:
        warnings.append(
            f"{missing} clip(s) were not scored by both runs (one was stopped or failed part-way); "
            f"both are compared on the {len(common)} clip(s) they share.")
    for label, run in (("A", a), ("B", b)):
        if run.status != run.OK:
            warnings.append(f"Run {label} is {run.get_status_display()}, not finished.")
    if a.frame_stride != b.frame_stride:
        warnings.append(
            f"The runs scored different frames (every {a.frame_stride} vs every "
            f"{b.frame_stride}), so a k-of-n window spans different lengths of time and "
            "time to detect is measured at different granularity.")
    if (a.class_map or {}) != (b.class_map or {}):
        warnings.append("The runs translated class names differently (class maps differ).")
    if a.prediction_floor != b.prediction_floor:
        warnings.append(
            f"The runs stored predictions down to different confidences (A {a.prediction_floor}, "
            f"B {b.prediction_floor}); each sweep starts at its own floor.")
    return problems, warnings


def _narrow(clips: set[int], only) -> set[int]:
    return clips if only is None else clips & set(only)


def common_clips(a, b) -> set[int]:
    return _scored_ids(a) & _scored_ids(b)


# ------------------------------------------------------------------ summary
#: (key, label, higher is better, kind) — what the overview table lists.
_ROWS = [
    ("negative_per_hour", "False alarms / hour (negative clips)", False, "rate"),
    ("negative_false_alarms", "False alarms (negative clips)", False, "count"),
    ("negative_alert_share", "Alerting time on negatives", False, "pct"),
    ("event_recall", "Incidents caught", True, "pct"),
    ("caught", "Incidents caught (count)", True, "count"),
    ("median_latency", "Median time to detect", False, "secs"),
    ("max_latency", "Slowest detection", False, "secs"),
    ("all_per_hour", "False alarms / hour (all quiet footage)", False, "rate"),
    ("track_recall", "Track frames found (mean)", True, "pct"),
    ("tracks_found", "Tracks found", True, "count"),
    ("dropouts", "Track dropouts", False, "count"),
    ("other_alerts", "Alerts on unlabelled clips", None, "count"),
]


def summarize(report: dict) -> dict:
    neg = report["negative"]
    lab = report["labelled"] or {}
    tracks = lab.get("track_summary") or {}
    has_tracks = lab.get("kind") == "tracks" and tracks.get("tracks")
    others = [c for c in report["clips"] if not c["negative"] and c["incidents"] is None]
    return {
        "negative_per_hour": neg["per_hour"],
        "negative_false_alarms": neg["false_alarms"] if neg["hours"] else None,
        "negative_alert_share": neg["alert_share"],
        "event_recall": lab.get("event_recall"),
        "caught": lab.get("caught") if lab.get("incidents") else None,
        "incidents": lab.get("incidents"),
        "median_latency": (lab.get("latency") or {}).get("median"),
        "max_latency": (lab.get("latency") or {}).get("max"),
        "all_per_hour": lab.get("all_per_hour"),
        "track_recall": tracks.get("mean_recall") if has_tracks else None,
        "tracks_found": tracks.get("found") if has_tracks else None,
        "tracks": tracks.get("tracks") if has_tracks else None,
        "dropouts": tracks.get("dropouts") if has_tracks else None,
        "other_alerts": sum(c["alerts"] for c in others) if others else None,
    }


def _format(kind: str, value, *, delta: bool = False) -> str:
    if value is None:
        return "—"
    sign = "+" if delta and value > 0 else ""
    if kind == "pct":
        return f"{sign}{value * 100:.1f}{' pp' if delta else '%'}"
    if kind == "secs":
        return f"{sign}{value:.2f} s"
    if kind == "rate":
        return f"{sign}{value:.2f}"
    return f"{sign}{value:,.0f}"


def overview(sa: dict, sb: dict) -> dict:
    rows = []
    for key, label, higher_is_better, kind in _ROWS:
        va, vb = sa.get(key), sb.get(key)
        if va is None and vb is None:
            continue
        delta = None if va is None or vb is None else vb - va
        better = None
        if delta and higher_is_better is not None:
            better = "b" if (delta > 0) == higher_is_better else "a"
        rows.append({"key": key, "label": label, "a": va, "b": vb, "delta": delta,
                     "a_text": _format(kind, va), "b_text": _format(kind, vb),
                     "delta_text": _format(kind, delta, delta=True), "better": better})
    return {"rows": rows, "verdict": _verdict(sa, sb)}


def _verdict(sa: dict, sb: dict) -> str:
    """One sentence about B, against A: catches, false alarms, speed."""
    clauses = []
    ra, rb = sa.get("event_recall"), sb.get("event_recall")
    if ra is not None and rb is not None:
        clauses.append(
            f"catches {'more' if rb > ra else 'fewer'} incidents ({ra:.1%} → {rb:.1%})"
            if rb != ra else f"catches the same share of incidents ({ra:.1%})")
    fa_key = "all_per_hour" if sa.get("all_per_hour") is not None else "negative_per_hour"
    fa, fb = sa.get(fa_key), sb.get(fa_key)
    if fa is not None and fb is not None:
        clauses.append(
            f"raises {'fewer' if fb < fa else 'more'} false alarms ({fa:.2f} → {fb:.2f} per hour)"
            if fb != fa else f"raises false alarms at the same rate ({fa:.2f} per hour)")
    la, lb = sa.get("median_latency"), sb.get("median_latency")
    if la is not None and lb is not None and la != lb:
        clauses.append(f"detects {'faster' if lb < la else 'slower'} "
                       f"(median {la:.2f} s → {lb:.2f} s)")
    if not clauses:
        return ("Nothing to judge yet: mark clips negative, or pick a ground truth, to compare "
                "false alarms and catches.")
    if len(clauses) > 1:
        clauses = [", ".join(clauses[:-1]) + " and " + clauses[-1]]
    return "B " + clauses[0] + "."


# ------------------------------------------------------------------ pairing
def _incident_key(incident: dict) -> tuple:
    return incident["video_id"], round(incident["start"], 3), round(incident["end"], 3)


def paired_incidents(ra: dict, rb: dict) -> dict:
    """Each labelled incident under both runs. The incidents come from the
    labels and the shared rule, not the model, so both reports list the same
    spans and join on ``(clip, start, end)``."""
    names = {c["video_id"]: c["name"] for c in ra["clips"]}
    by_b = {_incident_key(i): i for c in rb["clips"] for i in (c["incidents"] or [])}
    counts = {"both": 0, "only_a": 0, "only_b": 0, "neither": 0}
    rows = []
    for clip in ra["clips"]:
        for inc in clip["incidents"] or []:
            other = by_b.get(_incident_key(inc))
            if other is None:
                continue
            a_hit, b_hit = inc["caught"], other["caught"]
            bucket = ("both" if a_hit and b_hit else "only_a" if a_hit
                      else "only_b" if b_hit else "neither")
            counts[bucket] += 1
            rows.append({
                "video_id": inc["video_id"], "clip": names.get(inc["video_id"], ""),
                "start": inc["start"], "end": inc["end"], "classes": inc["classes"],
                "caught_a": a_hit, "caught_b": b_hit,
                "latency_a": inc["latency"], "latency_b": other["latency"],
                "outcome": bucket,
            })
    order = {"only_b": 0, "only_a": 1, "neither": 2, "both": 3}
    rows.sort(key=lambda r: (order[r["outcome"]], r["clip"], r["start"]))
    return {**counts, "total": sum(counts.values()),
            "p_value": sign_test(counts["only_a"], counts["only_b"]),
            "chance_note": chance_note(counts["only_a"], counts["only_b"]).replace(
                "boxes", "incidents"),
            "rows": rows}


def paired_tracks(ra: dict, rb: dict) -> list[dict]:
    """Each labelled track's found share under both runs, biggest change first."""
    la, lb = ra["labelled"] or {}, rb["labelled"] or {}
    by_b = {(t["video_id"], t["track"]): t for t in lb.get("tracks") or []}
    rows = []
    for t in la.get("tracks") or []:
        other = by_b.get((t["video_id"], t["track"]))
        if other is None:
            continue
        rows.append({
            "video_id": t["video_id"], "clip": t["clip"], "number": t["number"],
            "label": t["label"], "first_seen": t["first_seen"], "visible_s": t["visible_s"],
            "recall_a": t["recall"], "recall_b": other["recall"],
            "delta": round(other["recall"] - t["recall"], 4),
            "ttd_a": t["time_to_detect"], "ttd_b": other["time_to_detect"],
            "dropouts_a": t["dropouts"], "dropouts_b": other["dropouts"],
        })
    rows.sort(key=lambda r: (-abs(r["delta"]), r["clip"], r["number"]))
    return rows


def paired_clips(ra: dict, rb: dict) -> list[dict]:
    by_b = {c["video_id"]: c for c in rb["clips"]}
    rows = []
    for c in ra["clips"]:
        o = by_b.get(c["video_id"])
        if o is None:
            continue
        caught = lambda clip: (sum(1 for i in clip["incidents"] if i["caught"])  # noqa: E731
                               if clip["incidents"] is not None else None)
        rows.append({
            "video_id": c["video_id"], "name": c["name"], "negative": c["negative"],
            "labelled": c["incidents"] is not None, "duration_s": c["duration_s"],
            "incidents": len(c["incidents"]) if c["incidents"] is not None else None,
            "alerts_a": c["alerts"], "alerts_b": o["alerts"],
            "false_a": c["false_alarms"], "false_b": o["false_alarms"],
            "caught_a": caught(c), "caught_b": caught(o),
        })
    return rows


def compare(a, b, rule_a: Rule, rule_b: Rule, gt: str | None, only=None) -> dict:
    """Both runs' reports over their common clips, and what they share, paired.
    ``only`` narrows the common clips further (the page's clip filter)."""
    clips = _narrow(common_clips(a, b), only)
    ra = video_analytics.report(a, rule_a, gt=gt, video_ids=clips, timelines=False)
    rb = video_analytics.report(b, rule_b, gt=gt, video_ids=clips, timelines=False)
    sa, sb = summarize(ra), summarize(rb)
    labelled = ra["labelled"] is not None
    return {
        "clips": len(clips),
        "rules": {"a": ra["rule"], "b": rb["rule"]},
        "classes": sorted(set(ra["classes"]) | set(rb["classes"])),
        "floor": {"a": ra["floor"], "b": rb["floor"]},
        "summary": {"a": sa, "b": sb},
        "overview": overview(sa, sb),
        "sweep": {"a": ra["negative"]["sweep"], "b": rb["negative"]["sweep"]},
        "negative_hours": ra["negative"]["hours"],
        "operating": ({"a": ra["labelled"]["operating"], "b": rb["labelled"]["operating"]}
                      if labelled else None),
        "labelled_kind": ra["labelled"]["kind"] if labelled else None,
        "incidents": paired_incidents(ra, rb) if labelled else None,
        "tracks": paired_tracks(ra, rb) if labelled else None,
        "clip_rows": paired_clips(ra, rb),
    }


def compare_rule_variants(a, b, rule_a: Rule, rule_b: Rule, raw_variants: str,
                          gt: str | None, only=None) -> tuple[dict | None, str | None]:
    """The k-of-n rule comparison of :func:`video_analytics.compare_rules`, for
    both runs over their common clips. Each side sweeps the same variants
    (``raw_variants``), based on its own half of the shared rule, so the only
    difference between A's and B's curve for one rule is the model."""
    # Parsed once from the shared rule (the side not fixed to 1 of 1), so A's
    # and B's lists stay paired by position; each side then gets its own
    # confidence, and a VLM side is fitted to 1 of 1 by compare_rules.
    shared = rule_b if video_analytics.single_frame(a) else rule_a
    variants, error = video_analytics.parse_variants(raw_variants, shared)
    if error:
        return None, error
    variants_a = [replace(v, conf=rule_a.conf) for v in variants]
    variants_b = [replace(v, conf=rule_b.conf) for v in variants]
    clips = _narrow(common_clips(a, b), only)
    out_a = video_analytics.compare_rules(a, variants_a, gt=gt, video_ids=clips, dedupe=False)
    out_b = video_analytics.compare_rules(b, variants_b, gt=gt, video_ids=clips, dedupe=False)
    return {"clips": out_a["clips"], "has_truth": out_a["has_truth"],
            "floor": {"a": a.prediction_floor, "b": b.prediction_floor},
            "conf": {"a": rule_a.conf, "b": rule_b.conf},
            "a": out_a["variants"], "b": out_b["variants"]}, None


def best_rules(a, b, rule_a: Rule, rule_b: Rule, gt: str | None,
               max_n: int = video_analytics.SEARCH_MAX_N, only=None) -> dict:
    """:func:`video_analytics.search_rules` for both runs over their common
    clips: each model's best silent k-of-n and confidence, the shared rule's
    gap, class and size filters held."""
    clips = _narrow(common_clips(a, b), only)
    return {side: video_analytics.search_rules(run, rule, gt=gt, video_ids=clips, max_n=max_n)
            for side, run, rule in (("a", a, rule_a), ("b", b, rule_b))}


def rules_from(params, a, b) -> tuple[Rule | None, Rule | None, str | None]:
    """The shared rule from ``params``, with ``conf_a`` / ``conf_b`` per run
    (each defaulting to that run's own score threshold)."""
    rule, error = video_analytics.parse_rule(params, default_conf=a.score_threshold)
    if error:
        return None, None, error
    confs = []
    for name, run in (("conf_a", a), ("conf_b", b)):
        raw = (params.get(name) or "").strip()
        if not raw:
            confs.append(run.score_threshold)
            continue
        try:
            value = float(raw)
        except ValueError:
            return None, None, f"Invalid {name}."
        if not 0.0 <= value <= 1.0:
            return None, None, f"Invalid {name}."
        confs.append(value)
    # A VLM side alerts on single frames whatever the shared k of n says.
    return (video_analytics.fit_rule(a, replace(rule, conf=confs[0])),
            video_analytics.fit_rule(b, replace(rule, conf=confs[1])), None)
