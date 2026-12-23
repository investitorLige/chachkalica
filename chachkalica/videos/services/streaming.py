"""Range-aware file streaming for the admin's HTML5 video players.

Django's ``FileResponse`` does not implement HTTP Range on its own, so a player
pointed straight at it cannot seek. This serves a ``Range`` request as a bounded
``206`` instead.

Extracted because three admin pages now need it — the raw video player, the
annotated inference-output player, and the VLM live view — and the logic had
already been copy-pasted once.
"""

import re
from pathlib import Path

from django.http import FileResponse, StreamingHttpResponse
from django.utils.http import http_date

CHUNK_SIZE = 8192

_RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


def file_chunks(path, start: int, length: int, chunk_size: int = CHUNK_SIZE):
    with open(path, "rb") as fh:
        fh.seek(start)
        remaining = length
        while remaining > 0:
            data = fh.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def serve(request, path: Path, content_type: str = "video/mp4"):
    """Stream ``path`` to ``request``, honouring HTTP Range so seeking works.

    Callers check that the file exists and raise their own ``Http404`` first —
    the message is more useful when it names the row that was missing.
    """
    stat = path.stat()
    size = stat.st_size
    # Validators: a file replaced under the same URL (a new playback copy) must not
    # be stitched onto byte ranges the browser cached from the old one.
    etag = f'"{size:x}-{stat.st_mtime_ns:x}"'
    last_modified = http_date(stat.st_mtime)

    match = _RANGE_RE.match(request.headers.get("Range", "").strip())
    if_range = request.headers.get("If-Range")
    if match and if_range and if_range not in (etag, last_modified):
        match = None  # the cached piece is of another file: send the whole new one
    if not match:
        resp = FileResponse(open(path, "rb"), content_type=content_type)
        resp["Accept-Ranges"] = "bytes"
        resp["ETag"] = etag
        resp["Last-Modified"] = last_modified
        return resp

    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) else size - 1
    end = min(end, size - 1)
    start = min(start, end)
    length = end - start + 1

    resp = StreamingHttpResponse(
        file_chunks(path, start, length), status=206, content_type=content_type
    )
    resp["Content-Length"] = str(length)
    resp["Content-Range"] = f"bytes {start}-{end}/{size}"
    resp["Accept-Ranges"] = "bytes"
    resp["ETag"] = etag
    resp["Last-Modified"] = last_modified
    return resp
