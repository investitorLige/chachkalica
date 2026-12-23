# Negative moves from a flag on the clip to a per-test-set list: a clip is
# negative *for a set's classes*. Every clip marked negative becomes negative in
# each set it belongs to, and each existing eval run gets the negatives it
# scored with (from its own per-clip results) so its history reads the same.

from django.db import migrations, models


def copy_negatives(apps, schema_editor):
    Video = apps.get_model("videos", "Video")
    VideoTestSet = apps.get_model("videos", "VideoTestSet")
    VideoEvalRun = apps.get_model("videos", "VideoEvalRun")
    negative = set(Video.objects.filter(negative=True).values_list("pk", flat=True))
    for test_set in VideoTestSet.objects.all():
        ids = set(test_set.videos.values_list("pk", flat=True)) & negative
        test_set.negative_videos.set(ids)
    for run in VideoEvalRun.objects.all():
        members = set(run.videos.values_list("pk", flat=True))
        scored = {int(k) for k, v in (run.results or {}).items() if v.get("negative")}
        run.negative_videos.set(members & (scored or negative))


def restore_flag(apps, schema_editor):
    Video = apps.get_model("videos", "Video")
    VideoTestSet = apps.get_model("videos", "VideoTestSet")
    ids = set()
    for test_set in VideoTestSet.objects.all():
        ids |= set(test_set.negative_videos.values_list("pk", flat=True))
    Video.objects.filter(pk__in=ids).update(negative=True)


class Migration(migrations.Migration):

    dependencies = [
        ('videos', '0019_videoevalrun_vlm_scored'),
    ]

    operations = [
        migrations.AddField(
            model_name='videoevalrun',
            name='negative_videos',
            field=models.ManyToManyField(blank=True, help_text='The clips the test set marked negative when the run was queued.', related_name='negative_in_eval_runs', to='videos.video'),
        ),
        migrations.AddField(
            model_name='videotestset',
            name='negative_videos',
            field=models.ManyToManyField(blank=True, help_text='Clips of this set holding none of its classes: every detection on them is a false alarm. Used by video evals to measure false alarms per hour without any labels.', related_name='negative_in_sets', to='videos.video', verbose_name='negative videos'),
        ),
        migrations.RunPython(copy_negatives, restore_flag),
        migrations.RemoveField(
            model_name='video',
            name='negative',
        ),
    ]
