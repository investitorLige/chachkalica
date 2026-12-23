"""Detect (and optionally prune) images duplicated across two or more datasets.

Every image is fingerprinted twice: an exact MD5 of its file bytes (catches
byte-identical copies) and an 8x8 difference hash (catches the same photo
re-exported at a different size or compression — the common case when a
dataset has passed through Roboflow/Kaggle more than once, where an MD5 match
never happens but the picture is still the same). MD5 is tried first since
it's a stronger signal; the perceptual hash is only consulted when no exact
copy exists in the other dataset, and it matches within a few differing bits
rather than exactly — re-encoding flips some of the gradient comparisons, so
demanding an identical hash would miss most of the pairs this is here for.

A hash match alone is not trusted for product shots — one object on a plain
studio background. The flat background compares as "not brighter" in nearly
every cell, so the hash is mostly zeros and two different pens on white hash
the same. Every pair the hash finds (byte-identical ones aside) is therefore
confirmed by :func:`same_picture`, which compares the pictures themselves
cropped down to their content.
"""

import hashlib
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from fleet.models import Dataset, ImageFingerprint
from fleet.reconcile import writer
from fleet.services import datasets as datasets_svc
from fleet.services import lsapi
from fleet.services.paths import source_root

_HASH_SIZE = 8
_HASH_BITS = _HASH_SIZE * _HASH_SIZE
# Re-encoding the same photo flips a few gradient comparisons, so near-duplicate
# matching allows this many differing bits out of 64. The hash is indexed in
# bands to keep the join a dict lookup: two hashes within _DHASH_MAX_DISTANCE
# bits can spoil at most that many of the _DHASH_BANDS bands, so they are
# guaranteed to still agree on at least one whole band. Recall stays exact only
# while _DHASH_MAX_DISTANCE < _DHASH_BANDS. Fewer, wider bands make far smaller
# buckets — an 8-bit band has only 256 values, and the near-blank bands of
# flat frames pile thousands of images into the same few — so this is as few
# as that rule allows.
_DHASH_BANDS = 2
_DHASH_BAND_BITS = _HASH_BITS // _DHASH_BANDS
_DHASH_MAX_DISTANCE = 1
_PRUNE_BACKUP_DIR = ".overlap_prune_backups"
# Within one dataset, matches are reported as a similarity percentage — the
# share of the 64 hash bits two images agree on, 100% being byte-identical or
# hash-identical. The duplicates page lists every pair down to MIN_SIMILARITY so
# its slider can move the prune threshold without re-hashing; it stops there
# because anything less alike is not treated as a duplicate (98% allows a single
# differing bit out of 64). DEFAULT_SIMILARITY is _DHASH_MAX_DISTANCE expressed
# the same way: what the automatic check counts and what a prune uses when
# given no threshold.
MIN_SIMILARITY = 98
DEFAULT_SIMILARITY = 98
# Rows per block of the brute-force pair search, which loose thresholds need
# since the band index is only exact below _DHASH_BANDS differing bits. A block
# is compared against every later hash at once, so this bounds its memory:
# 128 rows x 79k hashes of uint64 is ~80 MB.
_PAIR_BLOCK_ROWS = 128
# Freshly hashed prints are written to the cache in batches as the scan goes,
# not once at the end: a cold scan of a large dataset runs for half an hour, and
# a job killed by its timeout should leave everything it hashed behind.
_FINGERPRINT_FLUSH_EVERY = 1000
_UINT64 = 1 << 64
# Confirming a hash match (see same_picture). Edge rows/columns whose blurred
# grey levels span no more than _FLAT_RANGE (outermost 1% aside, so a stray
# frame line or JPEG speck doesn't stop it) are peeled off — letterbox bars
# and plain studio background alike — and what is left, widened back out to an
# aspect ratio of at most _MAX_ASPECT so a pen-thin crop isn't stretched into
# a blur a one-pixel shift can flip, is compared at _THUMB_SIZE x _THUMB_SIZE.
# An image counts as a product shot when at least _OBJECT_WHITE_SHARE of it is
# near-white (grey above _WHITE_LEVEL); camera footage, letterboxed or not, is
# nowhere near that. A pair involving a product shot needs a mean colour
# difference of at most _OBJECT_MAX_DIFF (0-255): copies in the hard-negative
# datasets measured 0.3-3.1, the closest different objects 8+. Scenes keep the
# hash's verdict — consecutive video frames with someone moving differ by 5-15
# and are still duplicates.
_FLAT_RANGE = 24
_THUMB_SIZE = 64
_MAX_ASPECT = 4
_WHITE_LEVEL = 230
_OBJECT_WHITE_SHARE = 0.4
_OBJECT_MAX_DIFF = 5.0


def _md5_of_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dhash(path: Path, hash_size: int = _HASH_SIZE) -> int | None:
    """Gradient hash: robust to resizing/re-encoding, unlike a byte hash."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if image is None else _dhash_of(image, hash_size)


def _dhash_of(grey: np.ndarray, hash_size: int = _HASH_SIZE) -> int:
    """:func:`_dhash` of an already decoded greyscale image."""
    small = cv2.resize(grey, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = 0
    for row in range(hash_size):
        for col in range(hash_size):
            bits = (bits << 1) | int(small[row, col] > small[row, col + 1])
    return bits


def _trim_flat_edges(image: np.ndarray) -> tuple[int, int, int, int]:
    """``(y0, y1, x0, x1)`` of ``image`` left once flat edge rows/columns are peeled off."""
    grey = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    y0, y1, x0, x1 = 0, grey.shape[0], 0, grey.shape[1]

    def flat(line: np.ndarray) -> bool:
        low, high = np.percentile(line, (1, 99))
        return high - low <= _FLAT_RANGE

    # Repeat until stable: dark side bars only become flat columns once the
    # white rows above and below the object are gone, and the other way round.
    changed = True
    while changed:
        changed = False
        while y1 - y0 > 8 and flat(grey[y0, x0:x1]):
            y0, changed = y0 + 1, True
        while y1 - y0 > 8 and flat(grey[y1 - 1, x0:x1]):
            y1, changed = y1 - 1, True
        while x1 - x0 > 8 and flat(grey[y0:y1, x0]):
            x0, changed = x0 + 1, True
        while x1 - x0 > 8 and flat(grey[y0:y1, x1 - 1]):
            x1, changed = x1 - 1, True
    return _limit_aspect(y0, y1, x0, x1, *grey.shape)


def _limit_aspect(y0: int, y1: int, x0: int, x1: int, height: int, width: int) -> tuple[int, int, int, int]:
    """Grow the short side of a crop, about its centre, to a _MAX_ASPECT-th of the long side."""
    def grow(lo: int, hi: int, want: int, size: int) -> tuple[int, int]:
        want = min(want, size)
        if hi - lo >= want:
            return lo, hi
        lo = max(0, min((lo + hi - want) // 2, size - want))
        return lo, lo + want

    long_side = max(y1 - y0, x1 - x0)
    y0, y1 = grow(y0, y1, -(-long_side // _MAX_ASPECT), height)
    x0, x1 = grow(x0, x1, -(-long_side // _MAX_ASPECT), width)
    return y0, y1, x0, x1


def _content(path: Path, grey: np.ndarray | None) -> tuple[bool, bytes | None]:
    """Whether an image is a product shot, and if so its content thumbnail.

    ``grey`` is the image already decoded in greyscale (None if it could not
    be). Telling the two apart needs only that; the colour decode and the
    edge peeling are left to product shots, which are the minority.
    """
    if grey is None or (grey > _WHITE_LEVEL).mean() < _OBJECT_WHITE_SHARE:
        return False, None
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return False, None
    y0, y1, x0, x1 = _trim_flat_edges(image)
    thumb = cv2.resize(image[y0:y1, x0:x1], (_THUMB_SIZE, _THUMB_SIZE), interpolation=cv2.INTER_AREA)
    return True, thumb.tobytes()


def _ensure_content(fp: dict) -> None:
    """Fill in ``fp``'s product-shot verdict and thumbnail if its cache row predates them.

    Done on demand, for images some hash match actually involves, rather than
    re-reading every cached image when the columns were added; the result is
    written back so each image is only ever read for it once.
    """
    if fp.get("shot") is not None:
        return
    fp["shot"], fp["thumb"] = _content(fp["path"], cv2.imread(str(fp["path"]), cv2.IMREAD_GRAYSCALE))
    if fp.get("pk") is not None:
        ImageFingerprint.objects.filter(pk=fp["pk"]).update(
            product_shot=fp["shot"], content_thumb=fp["thumb"])


def same_picture(left: dict, right: dict) -> bool:
    """Whether two prints the hash matched really are the same picture.

    Only product shots are held to the pixel comparison; an image that cannot
    be read keeps the hash's verdict, as there is nothing better to go on.
    """
    _ensure_content(left)
    _ensure_content(right)
    if not (left["shot"] or right["shot"]):
        return True
    if left["thumb"] is None or right["thumb"] is None:
        # A product shot against something that isn't one (or can't be read):
        # one is mostly plain white and the other not, so not the same picture.
        return False
    shape = (_THUMB_SIZE, _THUMB_SIZE, 3)
    left_px = np.frombuffer(left["thumb"], np.uint8).reshape(shape).astype(np.int16)
    right_px = np.frombuffer(right["thumb"], np.uint8).reshape(shape).astype(np.int16)
    # Crops of a resized copy can land a pixel apart once shrunk, which along a
    # thin sharp edge reads as a big difference; the best of the +-1 pixel
    # alignments is what counts.
    inner = left_px[1:-1, 1:-1]
    best = min(
        float(np.abs(inner - right_px[1 + dy:_THUMB_SIZE - 1 + dy, 1 + dx:_THUMB_SIZE - 1 + dx])
              .max(axis=2).mean())
        for dy in (-1, 0, 1) for dx in (-1, 0, 1)
    )
    return best <= _OBJECT_MAX_DIFF


def _dhash_bands(dhash: int) -> list[tuple[int, int]]:
    """The (band index, band value) keys a hash is indexed and looked up under."""
    mask = (1 << _DHASH_BAND_BITS) - 1
    return [
        (band, (dhash >> (band * _DHASH_BAND_BITS)) & mask)
        for band in range(_DHASH_BANDS)
    ]


def _near_hits(fp: dict, by_band: dict[tuple[int, int], list[dict]],
               other_than_dataset: int | None = None) -> list[dict]:
    """Fingerprints within _DHASH_MAX_DISTANCE bits of ``fp``'s that :func:`same_picture` confirms.

    Each is returned once. ``other_than_dataset`` skips candidates from that
    dataset before they cost a :func:`same_picture` check. Candidates are identified by their ``key`` when they carry one and by their
    path otherwise: :func:`group_overlaps` joins several datasets at once, where
    two entries can share a path (two Dataset rows are allowed the same name,
    hence the same directory) and must still be treated as separate copies.
    """
    dhash = fp["dhash"]
    hits = []
    seen: set = set()
    for band_key in _dhash_bands(dhash):
        for candidate in by_band.get(band_key, ()):
            identity = candidate.get("key", candidate["path"])
            if identity in seen:
                continue
            seen.add(identity)
            if other_than_dataset is not None and candidate["dataset"].pk == other_than_dataset:
                continue
            if ((candidate["dhash"] ^ dhash).bit_count() <= _DHASH_MAX_DISTANCE
                    and same_picture(fp, candidate)):
                hits.append(candidate)
    return hits


def similarity(distance: int) -> float:
    """Differing dhash bits as a similarity percentage (0 bits = 100%)."""
    return 100.0 * (1 - distance / _HASH_BITS)


def max_distance(min_similarity: float) -> int:
    """The most differing bits a pair may have and still be ``min_similarity``% alike."""
    # The epsilon keeps a threshold that lands exactly on a bit count (e.g.
    # 75% = 16 bits) from rounding down past it.
    return int((100 - min_similarity) * _HASH_BITS / 100 + 1e-9)


def _similar_pairs(prints: list[dict], distance: int) -> dict[tuple[int, int], int]:
    """Every pair ``(i, j)``, ``i < j``, of ``prints`` within ``distance`` bits.

    Byte-identical files always pair at 0 bits, which also covers images
    OpenCV could not decode and so have no dhash; every other pair must also
    pass :func:`same_picture`. Tight thresholds use the
    band index; looser ones compare every hash against every other in blocks,
    which stays a few seconds even for the largest datasets.
    """
    pairs: dict[tuple[int, int], int] = {}
    by_md5: dict[str, list[int]] = {}
    for index, fp in enumerate(prints):
        by_md5.setdefault(fp["md5"], []).append(index)
    for bucket in by_md5.values():
        for a, i in enumerate(bucket):
            for j in bucket[a + 1:]:
                pairs[(i, j)] = 0

    hashed = [index for index, fp in enumerate(prints) if fp["dhash"] is not None]
    # Two hashes agreeing on several bands meet in several buckets; remembering
    # refusals keeps same_picture from comparing that pair again for each.
    rejected: set[tuple[int, int]] = set()
    if distance < _DHASH_BANDS:
        by_band: dict[tuple[int, int], list[int]] = {}
        for index in hashed:
            for key in _dhash_bands(prints[index]["dhash"]):
                by_band.setdefault(key, []).append(index)
        for bucket in by_band.values():
            for a, i in enumerate(bucket):
                for j in bucket[a + 1:]:
                    if (i, j) not in pairs and (i, j) not in rejected:
                        bits = (prints[i]["dhash"] ^ prints[j]["dhash"]).bit_count()
                        if bits <= distance:
                            if same_picture(prints[i], prints[j]):
                                pairs[(i, j)] = bits
                            else:
                                rejected.add((i, j))
        return pairs

    hashes = np.array([prints[index]["dhash"] for index in hashed], dtype=np.uint64)
    for start in range(0, len(hashes), _PAIR_BLOCK_ROWS):
        block = hashes[start:start + _PAIR_BLOCK_ROWS]
        bits = np.bitwise_count(block[:, None] ^ hashes[None, start:])
        for row, col in zip(*np.nonzero(bits <= distance)):
            if col > row:
                i, j = hashed[start + row], hashed[start + col]
                if (i, j) not in pairs and same_picture(prints[i], prints[j]):
                    pairs[(i, j)] = int(bits[row, col])
    return pairs


def _to_signed(dhash: int | None) -> int | None:
    return dhash - _UINT64 if dhash is not None and dhash >= _UINT64 >> 1 else dhash


def _to_unsigned(dhash: int | None) -> int | None:
    return dhash + _UINT64 if dhash is not None and dhash < 0 else dhash


def _save_fingerprints(rows: list[ImageFingerprint]) -> None:
    ImageFingerprint.objects.bulk_create(
        rows, update_conflicts=True, unique_fields=["dataset_name", "image"],
        update_fields=["size", "mtime_ns", "md5", "dhash", "product_shot", "content_thumb"],
    )


def fingerprint_dataset(dataset: Dataset) -> list[dict]:
    """MD5 + perceptual hash for every image in a dataset, ready for joining.

    Served from the ``ImageFingerprint`` cache wherever the file's size and
    mtime still match what was hashed; only new or changed files are read.
    Prints of files no longer on disk are dropped from the cache.
    """
    dataset_dir = source_root() / dataset.name
    cached = {row.image: row for row in ImageFingerprint.objects.filter(dataset_name=dataset.name)}
    prints = []
    fresh: list[ImageFingerprint] = []
    present: set[str] = set()
    for image in lsapi.list_dataset_images(dataset_dir):
        try:
            stat = image.stat()
        except OSError:
            continue
        row = cached.get(image.name)
        if row is not None and row.size == stat.st_size and row.mtime_ns == stat.st_mtime_ns:
            md5, dhash = row.md5, _to_unsigned(row.dhash)
            shot, thumb, pk = row.product_shot, row.content_thumb, row.pk
        else:
            try:
                md5 = _md5_of_file(image)
            except OSError:
                continue
            grey = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            dhash = None if grey is None else _dhash_of(grey)
            shot, thumb = _content(image, grey)
            pk = None
            fresh.append(ImageFingerprint(
                dataset_name=dataset.name, image=image.name, size=stat.st_size,
                mtime_ns=stat.st_mtime_ns, md5=md5, dhash=_to_signed(dhash),
                product_shot=shot, content_thumb=thumb,
            ))
            if len(fresh) >= _FINGERPRINT_FLUSH_EVERY:
                _save_fingerprints(fresh)
                fresh = []
        present.add(image.name)
        prints.append({"path": image, "md5": md5, "dhash": dhash,
                       "shot": shot, "thumb": None if thumb is None else bytes(thumb), "pk": pk})

    if fresh:
        _save_fingerprints(fresh)
    gone = set(cached) - present
    if gone:
        ImageFingerprint.objects.filter(dataset_name=dataset.name, image__in=gone).delete()
    return prints


def compare_pair(left: Dataset, right: Dataset, left_prints=None, right_prints=None) -> dict:
    """Overlap report between two datasets: exact (md5) + near-duplicate (dhash) matches.

    ``left_prints``/``right_prints`` let :func:`find_overlaps` reuse fingerprints
    already computed once per dataset instead of re-hashing for every pair.
    """
    left_prints = fingerprint_dataset(left) if left_prints is None else left_prints
    right_prints = fingerprint_dataset(right) if right_prints is None else right_prints

    by_md5: dict[str, list[dict]] = {}
    by_band: dict[tuple[int, int], list[dict]] = {}
    for fp in right_prints:
        by_md5.setdefault(fp["md5"], []).append(fp)
        if fp["dhash"] is not None:
            for key in _dhash_bands(fp["dhash"]):
                by_band.setdefault(key, []).append(fp)

    matches = []
    for fp in left_prints:
        hits = by_md5.get(fp["md5"])
        kind = "exact"
        if not hits and fp["dhash"] is not None:
            hits = _near_hits(fp, by_band)
            kind = "near"
        if hits:
            matches.extend({"left": fp["path"], "right": hit["path"], "kind": kind} for hit in hits)

    return {
        "left": left,
        "right": right,
        "left_count": len(left_prints),
        "right_count": len(right_prints),
        "matches": matches,
        "exact_count": sum(1 for m in matches if m["kind"] == "exact"),
        "near_count": sum(1 for m in matches if m["kind"] == "near"),
    }


def find_overlaps(datasets: list[Dataset], prints: dict[int, list[dict]] | None = None) -> list[dict]:
    """Every pairwise overlap report among the given datasets (order-independent).

    ``prints`` lets a caller that needs more than one view of the same datasets
    (the admin report renders both this pair table and :func:`group_overlaps`)
    hand in fingerprints it already has. Hashing dominates the cost by orders of
    magnitude — see ``jobs.PRUNE_INTRA_DUPLICATES_JOB_TIMEOUT`` — so computing
    it twice for one page is not an option.
    """
    if prints is None:
        prints = {dataset.pk: fingerprint_dataset(dataset) for dataset in datasets}
    reports = []
    for i, left in enumerate(datasets):
        for right in datasets[i + 1:]:
            reports.append(compare_pair(left, right, prints[left.pk], prints[right.pk]))
    return reports


def _union_find(keys):
    """Tiny union-find over hashable keys: returns ``(find, union)``."""
    parent = {key: key for key in keys}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    return find, union


def group_overlaps(datasets: list[Dataset], prints: dict[int, list[dict]] | None = None) -> dict:
    """Cross-dataset duplicates as one group per picture, listing every copy of it.

    Where :func:`find_overlaps` answers "which images match, pair of datasets by
    pair of datasets", this answers "here is one picture and every copy of it
    that exists" — the shape a prune UI needs. A pair list can't drive one: a
    near-duplicate legitimately matches several images on the other side, so the
    same picture appears in several rows and per-row keep/delete choices can
    contradict each other. A group has exactly one survivor by construction.

    Only edges *between* datasets are unioned, so every group spans at least two
    of them — duplicates inside a single dataset are ``find_intra_duplicates``'
    job. A second copy sitting in the same dataset is still pulled in when it
    also matches across, since it is the same picture and pruning around it
    would leave the overlap in place.
    """
    if prints is None:
        prints = {dataset.pk: fingerprint_dataset(dataset) for dataset in datasets}

    order = {dataset.pk: index for index, dataset in enumerate(datasets)}
    entries = []
    for dataset in datasets:
        for fp in prints.get(dataset.pk, ()):
            entries.append({**fp, "dataset": dataset, "key": (dataset.pk, fp["path"])})

    find, union = _union_find(entry["key"] for entry in entries)

    # Exact edges: an MD5 bucket holding more than one dataset is the same bytes
    # in each of them, so every copy in the bucket belongs to one group.
    by_md5: dict[str, list[dict]] = {}
    for entry in entries:
        by_md5.setdefault(entry["md5"], []).append(entry)
    for bucket in by_md5.values():
        if len({entry["dataset"].pk for entry in bucket}) < 2:
            continue
        for entry in bucket[1:]:
            union(bucket[0]["key"], entry["key"])

    # Near edges: the same band index as compare_pair, except joined over every
    # dataset at once and only where the two sides come from different ones.
    by_band: dict[tuple[int, int], list[dict]] = {}
    for entry in entries:
        if entry["dhash"] is None:
            continue
        for band_key in _dhash_bands(entry["dhash"]):
            by_band.setdefault(band_key, []).append(entry)
    for entry in entries:
        if entry["dhash"] is None:
            continue
        for hit in _near_hits(entry, by_band, other_than_dataset=entry["dataset"].pk):
            union(entry["key"], hit["key"])

    clusters: dict[tuple, list[dict]] = {}
    for entry in entries:
        clusters.setdefault(find(entry["key"]), []).append(entry)

    groups = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda entry: (order[entry["dataset"].pk], entry["path"].name))
        groups.append({
            # "exact" only when every copy is byte-identical; one re-encoded
            # copy in the group makes the whole thing worth a second look.
            "kind": "exact" if len({entry["md5"] for entry in members}) == 1 else "near",
            "items": [
                {
                    "dataset": entry["dataset"],
                    "path": entry["path"],
                    "name": entry["path"].name,
                    # What the prune form posts back. Filenames are unique within
                    # a dataset (list_dataset_images does not recurse), so the pk
                    # plus the name identifies a copy without a traversable path
                    # ever reaching the browser.
                    "token": f"{entry['dataset'].pk}:{entry['path'].name}",
                }
                for entry in members
            ],
        })
    groups.sort(key=lambda group: (order[group["items"][0]["dataset"].pk],
                                   group["items"][0]["name"]))

    per_dataset = []
    for dataset in datasets:
        copies = sum(1 for group in groups
                     for item in group["items"] if item["dataset"].pk == dataset.pk)
        per_dataset.append({
            "dataset": dataset,
            "image_count": len(prints.get(dataset.pk, ())),
            "overlapping": copies,
        })

    return {
        "datasets": datasets,
        "per_dataset": per_dataset,
        "groups": groups,
        "group_count": len(groups),
        "copy_count": sum(len(group["items"]) for group in groups),
        # One survivor per group, so this is what a full prune would delete.
        "extra_count": sum(len(group["items"]) - 1 for group in groups),
        "exact_group_count": sum(1 for group in groups if group["kind"] == "exact"),
        "near_group_count": sum(1 for group in groups if group["kind"] == "near"),
    }


def find_intra_duplicates(
    dataset: Dataset,
    prints: list[dict] | None = None,
    min_similarity: float = DEFAULT_SIMILARITY,
    report_similarity: float | None = None,
) -> dict:
    """Duplicate images within a single dataset, grouped at ``min_similarity``%.

    Every pair at least that alike is linked and the links are unioned into
    groups, so a group can hold images that are only alike through a third.
    Each group's alphabetically first image is the keeper; the rest are
    reported as prunable. ``report_similarity`` lists pairs further down than
    the grouping threshold, for a caller that regroups them itself (the
    duplicates page's slider).
    """
    prints = fingerprint_dataset(dataset) if prints is None else prints
    prints = sorted(prints, key=lambda fp: fp["path"].name)

    floor = min(min_similarity, report_similarity if report_similarity is not None else 100)
    pairs = _similar_pairs(prints, max_distance(floor))
    limit = max_distance(min_similarity)

    find, union = _union_find(range(len(prints)))
    for (i, j), bits in pairs.items():
        if bits <= limit:
            union(i, j)
    clusters: dict[int, list[int]] = {}
    for index in range(len(prints)):
        clusters.setdefault(find(index), []).append(index)
    groups = sorted(
        ([prints[index] for index in members] for members in clusters.values() if len(members) > 1),
        key=lambda group: group[0]["path"].name,
    )

    return {
        "dataset": dataset,
        "image_count": len(prints),
        "prints": prints,
        "min_similarity": min_similarity,
        # Indices into ``prints`` with the differing bits, most alike first.
        "pairs": sorted(((i, j, bits) for (i, j), bits in pairs.items()),
                        key=lambda pair: (pair[2], pair[0], pair[1])),
        "groups": groups,
        "duplicate_extra": sum(len(group) - 1 for group in groups),
        "prunable": [fp["path"] for group in groups for fp in group[1:]],
    }


def duplicate_levels(report: dict, sample_pairs: int = 200) -> dict:
    """What the duplicates page's slider needs: the grouping at every threshold.

    Similarity only moves in whole differing bits, so a threshold anywhere
    from 100% down to the report's floor lands on one of a dozen-odd bit
    counts. Each gets its groups precomputed here — every pair can't go to the
    browser, a dataset of video frames links millions of them — as
    ``[lo_bits, hi_bits, member, member, ...]`` with members as indices into
    ``names`` (keeper first); ``lo_bits``/``hi_bits`` span the links inside the
    group. ``sample`` holds up to ``sample_pairs`` of the pairs exactly that
    many bits apart, so the page can list the least alike pairs still inside
    its threshold — the borderline ones worth eyeballing — at any setting.
    """
    pairs = report["pairs"]
    limit = pairs[-1][2] if pairs else 0
    parent: dict[int, int] = {}
    span: dict[int, list[int]] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    levels = {}
    cursor = 0
    for bits in range(limit + 1):
        level_start = cursor
        while cursor < len(pairs) and pairs[cursor][2] == bits:
            i, j, _ = pairs[cursor]
            cursor += 1
            for node in (i, j):
                if node not in parent:
                    parent[node] = node
                    span[node] = [bits, bits]
            a, b = find(i), find(j)
            if a != b:
                # The lower index stays root, so a root is its group's keeper.
                a, b = min(a, b), max(a, b)
                parent[b] = a
                span[a] = [min(span[a][0], span[b][0]), max(span[a][1], span[b][1])]
                del span[b]
            span[a][1] = max(span[a][1], bits)
        members: dict[int, list[int]] = {}
        for node in parent:
            members.setdefault(find(node), []).append(node)
        levels[bits] = {
            "pairs": cursor,
            "groups": [span[root] + sorted(group) for root, group in sorted(members.items())],
            "sample": [pair[:2] for pair in pairs[level_start:min(cursor, level_start + sample_pairs)]],
        }

    return {
        "names": [fp["path"].name for fp in report["prints"]],
        "bits": _HASH_BITS,
        "levels": levels,
    }


def check_dataset(dataset: Dataset) -> dict:
    """Duplicates inside ``dataset`` plus the images it shares with every other dataset.

    What the queued check behind ``Dataset.dup_status`` stores. Other datasets
    are compared one folder at a time — several rows may share a folder, and
    the dataset's own folder is never compared against itself — and only
    local folders that exist on disk are considered.
    """
    prints = fingerprint_dataset(dataset)
    intra = find_intra_duplicates(dataset, prints)

    overlaps = []
    kept_overlaps = []
    kept_names = _kept_names()
    compared: set[str] = {dataset.name}
    peers = Dataset.objects.filter(storage_type=Dataset.LOCAL).exclude(name=dataset.name)
    for peer in peers.order_by("name", "pk"):
        if peer.name in compared:
            continue
        compared.add(peer.name)
        try:
            peer_prints = fingerprint_dataset(peer)
        except (FileNotFoundError, NotADirectoryError):
            continue  # no folder on disk (or deleted mid-check): nothing to share
        report = compare_pair(dataset, peer, prints, peer_prints)
        if report["matches"]:
            # A peer kept as is (a merge of this one, say) holds its copies on
            # purpose: reported apart, never counted toward this verdict.
            (kept_overlaps if peer.name in kept_names else overlaps).append({
                "dataset_id": peer.pk,
                "name": peer.name,
                # This dataset's images with at least one copy over there.
                "images": len({match["left"] for match in report["matches"]}),
                "exact": report["exact_count"],
                "near": report["near_count"],
            })

    # A peer deleted while this ran (a split removes its source right after
    # creating the halves) would otherwise be cited until something re-checks.
    alive = set(Dataset.objects.filter(name__in=[o["name"] for o in overlaps + kept_overlaps])
                .values_list("name", flat=True))
    overlaps = [entry for entry in overlaps if entry["name"] in alive]
    kept_overlaps = [entry for entry in kept_overlaps if entry["name"] in alive]

    return {
        "image_count": len(prints),
        "intra_extra": intra["duplicate_extra"],
        "overlaps": overlaps,
        "kept_overlaps": kept_overlaps,
    }


def _kept_names() -> set[str]:
    """Folders marked "keep as is": other datasets' overlaps with them don't count."""
    return set(Dataset.objects.filter(dup_keep=True).values_list("name", flat=True))


def prune_intra_duplicates(dataset: Dataset, min_similarity: float = DEFAULT_SIMILARITY) -> dict:
    """Delete extra copies within one dataset's groups of images ``min_similarity``% alike.

    Always re-fingerprints rather than trusting a report computed earlier,
    since the picture on disk is the only thing safe to prune from. (The
    cross-dataset prune is the deliberate exception — there the operator picked
    individual copies, so re-deriving the set would discard their decision;
    see :func:`prune_paths`.) Keeps one image per cluster; every deletion is backed
    up first.
    """
    report = find_intra_duplicates(dataset, min_similarity=min_similarity)
    result = {"deleted_images": 0, "deleted_labels": 0, "backup_dir": ""}
    to_prune = report["prunable"]
    if not to_prune:
        return result

    backup_root = source_root() / _PRUNE_BACKUP_DIR / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    seen: set[Path] = set()
    for path in to_prune:
        if path not in seen and path.exists():
            _backup_and_delete(path, dataset, backup_root, result)
            seen.add(path)

    if result["deleted_images"] or result["deleted_labels"]:
        result["backup_dir"] = str(backup_root)
    return result


def _backup_one(path: Path, dataset_dir: Path, backup_root: Path, dataset_name: str) -> None:
    try:
        relative = path.relative_to(dataset_dir)
    except ValueError:
        relative = Path(path.name)
    target = backup_root / dataset_name / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)


def _backup_and_delete(image_path: Path, dataset: Dataset, backup_root: Path, result: dict) -> None:
    dataset_dir = source_root() / dataset.name
    _backup_one(image_path, dataset_dir, backup_root, dataset.name)
    if writer.delete(image_path):
        result["deleted_images"] += 1

    label_path = datasets_svc.labels_source_dir(dataset) / f"{image_path.stem}.txt"
    if label_path.exists():
        _backup_one(label_path, dataset_dir, backup_root, dataset.name)
        if writer.delete(label_path):
            result["deleted_labels"] += 1


def prune_paths(selection: list[tuple[Dataset, list[str]]]) -> dict:
    """Delete named images (and their label files) from specific datasets.

    Takes the operator's per-copy decision from the overlap report rather than a
    match report, so unlike the detection passes there is nothing to re-derive
    here: the chosen names *are* the input. Anything already gone is counted as
    skipped instead of failing the batch, since a report can be minutes old by
    the time a worker picks the job up.

    Every name is resolved inside the dataset's own image directory and rejected
    unless it names a file already there, so a hand-edited form post cannot
    reach a path outside the dataset.
    """
    result = {"deleted_images": 0, "deleted_labels": 0, "backup_dir": "", "skipped": 0}
    backup_root = source_root() / _PRUNE_BACKUP_DIR / datetime.now().strftime("%Y%m%d-%H%M%S-%f")

    for dataset, names in selection:
        image_dir = lsapi.image_source_dir(source_root() / dataset.name)
        for name in dict.fromkeys(names):  # de-duplicated, order preserved
            path = resolve_dataset_image(image_dir, name)
            if path is None:
                result["skipped"] += 1
                continue
            _backup_and_delete(path, dataset, backup_root, result)

    if result["deleted_images"] or result["deleted_labels"]:
        result["backup_dir"] = str(backup_root)
    return result


def prune_shared_with_others(dataset: Dataset) -> dict:
    """Delete every image of ``dataset`` that has a copy in any other (not kept) dataset.

    The one-click form of resolving overlaps in favour of everyone else: the
    other datasets are left untouched, so each deleted picture survives there.
    Re-fingerprints at run time, like :func:`prune_intra_duplicates`, and
    compares against the same peers as :func:`check_dataset`. Every deletion
    is backed up first.
    """
    prints = fingerprint_dataset(dataset)
    shared: dict[Path, None] = {}
    # Kept-as-is peers are skipped, as in check_dataset: a copy there is not a
    # reason to delete this one.
    compared: set[str] = {dataset.name} | _kept_names()
    peers = Dataset.objects.filter(storage_type=Dataset.LOCAL).exclude(name=dataset.name)
    for peer in peers.order_by("name", "pk"):
        if peer.name in compared:
            continue
        compared.add(peer.name)
        try:
            peer_prints = fingerprint_dataset(peer)
        except (FileNotFoundError, NotADirectoryError):
            continue
        for match in compare_pair(dataset, peer, prints, peer_prints)["matches"]:
            shared[match["left"]] = None

    result = {"deleted_images": 0, "deleted_labels": 0, "backup_dir": ""}
    backup_root = source_root() / _PRUNE_BACKUP_DIR / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for path in shared:
        if path.exists():
            _backup_and_delete(path, dataset, backup_root, result)

    if result["deleted_images"] or result["deleted_labels"]:
        result["backup_dir"] = str(backup_root)
    return result


def resolve_dataset_image(image_dir: Path, name: str) -> Path | None:
    """``image_dir/name`` when that names an existing image file, else None.

    Rejects anything with a path separator in it up front, so ``..`` and
    absolute paths can never resolve — the check is on the *name*, not on the
    joined path, because ``Path("/a") / "/etc/passwd"`` is ``/etc/passwd``.
    """
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        return None
    candidate = image_dir / name
    if candidate.suffix.lower() not in lsapi.IMAGE_EXTENSIONS or not candidate.is_file():
        return None
    return candidate
