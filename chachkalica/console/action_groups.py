"""Sort admin actions into the small subsections the console's Actions panel shows.

The group comes from, in order:
1. ``console_action_groups = {action_name: group}`` on the ModelAdmin;
2. ``DEFAULT_GROUPS`` below, keyed by action name;
3. a destructive-sounding name ("delete", "purge", ...) -> ``Danger``;
4. ``Other``.

``ORDER`` fixes the order the subsections appear in. A new admin action that
isn't listed here lands in "Other" until it's added.
"""
import re

ORDER = [
    "Run",
    "Inference & evaluation",
    "Analyze & inspect",
    "Labels",
    "Annotation",
    "Data",
    "Export",
    "Maintenance",
    "Organize",
    "Other",
    "Danger",
]

DEFAULT_GROUPS = {
    # Delete rows and move the files they own to the trash (trash/registry.py).
    "delete_with_files": "Danger",
    # Run: start, stop and steer jobs.
    "launch_selected": "Run",
    "resume_selected": "Run",
    "resume_runs": "Run",
    "top_up_runs": "Run",
    "top_up_evals": "Run",
    "pause_selected": "Run",
    "extend_run": "Run",
    "reconcile_selected": "Run",
    "ingest_selected": "Run",
    "generate_run": "Run",
    "approve_crops": "Run",
    "rerun_selected": "Run",
    "run_on_node": "Run",
    "clear_compute_cache": "Maintenance",
    "stop_selected": "Run",
    "stop_runs": "Run",
    # The GPU pool's queue (training.GpuJob).
    "cancel_selected": "Run",
    "priority_up": "Run",
    "priority_down": "Run",
    # Inference & evaluation: point a model at data.
    "run_model_inference": "Inference & evaluation",
    "evaluate_on_dataset": "Inference & evaluation",
    "evaluate": "Inference & evaluation",
    "fine_tune": "Inference & evaluation",
    "preview_on_dataset": "Inference & evaluation",
    "run_inference": "Inference & evaluation",
    "run_inference_marketing": "Inference & evaluation",
    "run_marketing_render": "Inference & evaluation",
    "run_on_dataset": "Inference & evaluation",
    "run_vlm_inference": "Inference & evaluation",
    # Analyze & inspect: read-only views, reports, comparisons.
    "measure_images": "Analyze & inspect",
    "measure_boxes": "Analyze & inspect",
    "analyze_selected": "Analyze & inspect",
    "compare_two_evals": "Analyze & inspect",
    "compare_two_runs": "Analyze & inspect",
    "compare_selected": "Analyze & inspect",
    "open_tag_analytics": "Analyze & inspect",
    "build_tag_data": "Analyze & inspect",
    "show_best_epoch_stats": "Analyze & inspect",
    "view_hard_val_images": "Analyze & inspect",
    "live_training_report": "Analyze & inspect",
    "review_crops": "Analyze & inspect",
    "preview_labels": "Analyze & inspect",
    "play_video": "Analyze & inspect",
    "watch_predictions": "Analyze & inspect",
    "view_live_stream": "Analyze & inspect",
    # Labels: produce, promote, review or restore labels.
    "promote_annotator_labels": "Labels",
    "promote_to_source": "Labels",
    "promote_labels": "Labels",
    "build_consensus": "Labels",
    "generate_grounding_sam_labels": "Labels",
    "label_backups": "Labels",
    "review_labels_with_vlm": "Labels",
    "make_test_set": "Labels",
    "add_to_test_set": "Labels",
    "mark_negative": "Labels",
    "unmark_negative": "Labels",
    "mark_incidents": "Labels",
    "label_boxes": "Labels",
    "label_images": "Labels",
    # Annotation: Label Studio projects and annotator containers.
    "setup_for_all_active": "Annotation",
    "sync_all_projects": "Annotation",
    "setup_sync_one_annotator": "Annotation",
    "sync_selected": "Annotation",
    "set_up_annotation": "Annotation",
    "sync_annotation": "Annotation",
    "sync": "Annotation",
    "resetup": "Annotation",
    "provision_selected": "Annotation",
    # Data: reshape, check and import the data itself.
    "merge_selected": "Data",
    "append_to_dataset": "Data",
    "split_selected": "Data",
    "fill_image_sources": "Data",
    "rebuild_image_source_rows": "Data",
    "check_duplicate_images": "Data",
    "check_overlapping_images": "Data",
    "recheck_duplicates": "Data",
    "keep_duplicates_as_is": "Data",
    "set_origin": "Data",
    "restore_origin_datasets": "Data",
    "import_all_new": "Data",
    "redownload": "Data",
    "extract_frames": "Data",
    "make_playable": "Data",
    # Export: ship a model out.
    "promote_selected": "Export",
    "export_onnx": "Export",
    "export_trt": "Export",
    "export_pt_bundle": "Export",
    "export_triton_bundle": "Export",
    # Maintenance.
    "ping_selected": "Maintenance",
    "generate_token": "Maintenance",
    # Organize.
    "add_to_section": "Organize",
    "move_to_folder": "Organize",
    # Danger.
    "reject_crops": "Danger",
    "kill_run_gracefully": "Danger",
}

_DESTRUCTIVE = re.compile(r"delete|purge|remove|kill", re.I)


def group_for(model_admin, name: str) -> str:
    override = (getattr(model_admin, "console_action_groups", None) or {}).get(name)
    if override:
        return override
    if name in DEFAULT_GROUPS:
        return DEFAULT_GROUPS[name]
    if _DESTRUCTIVE.search(name):
        return "Danger"
    return "Other"


def group_rank(group: str) -> int:
    try:
        return ORDER.index(group)
    except ValueError:  # a custom group from console_action_groups: before "Other"
        return ORDER.index("Other")


def with_groups(model_admin, actions: list[dict]) -> list[dict]:
    """Tag each ``{"name", "label"}`` action with its group and sort by group
    (stable, so the admin's own order holds inside a group)."""
    for a in actions:
        a["group"] = group_for(model_admin, a["name"])
    return sorted(actions, key=lambda a: group_rank(a["group"]))
