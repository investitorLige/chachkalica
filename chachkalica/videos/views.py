"""Public (token-gated) endpoints of the videos app."""

from django.http import Http404
from django.views.decorators.http import require_GET

from videos.models import Video
from videos.services import playback, streaming, video_labels


@require_GET
def ls_stream(request, token: str, name: str):
    """Stream one clip to an annotator's Label Studio, with no login.

    The annotator's browser fetches a task's video straight from here (see
    :mod:`videos.services.video_labels`), so the signed token is the whole
    authorisation: it names one video and nothing else. ``name`` is decoration.
    CORS is open because Label Studio is served from another origin (the
    annotator's container) and may load the clip with ``crossorigin`` set.
    """
    video_id = video_labels.video_id_from_token(token)
    video = Video.objects.filter(pk=video_id).first() if video_id else None
    if video is None or not video.exists():
        raise Http404("video not found")
    response = streaming.serve(request, playback.stream_path(video))
    response["Access-Control-Allow-Origin"] = "*"
    response["Access-Control-Expose-Headers"] = "Content-Length, Content-Range, Accept-Ranges"
    return response
