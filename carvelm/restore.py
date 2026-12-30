"""Exact restoration. Recovery ranges describe original bits, never file contents."""

import hashlib
from collections import defaultdict
from contextlib import contextmanager
from copy import copy

import numpy as np

from .layout import INDEX, RECOVERY

CHUNK = 1024 * 1024


def hashes(archive):
    return {s: hashlib.sha256(archive._map(s)).hexdigest() for s in archive.shards}


def ranges(spans):
    """Union dirty intervals, including overwritten, deleted and reused regions."""
    by_layer = defaultdict(list)
    for name, off, n in spans:
        by_layer[name].append((off, off + n))
    for name, intervals in sorted(by_layer.items()):
        lo = hi = 0
        for start, end in sorted(intervals):
            if start > hi:
                if hi > lo:
                    yield name, lo, hi - lo
                lo = start
            hi = max(hi, end)
        if hi > lo:
            yield name, lo, hi - lo


def restore_bits(view, recovery):
    path = view.root / RECOVERY
    if not path.is_file():
        raise ValueError(
            f"Missing {RECOVERY}. Supply the original checkpoint with base= or --base."
        )
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for name, off, n in recovery["spans"]:
            if (
                name not in view._layers
                or type(off) is not int
                or type(n) is not int
                or off < 0
                or n <= 0
                or off + n > view._layers[name].capacity
            ):
                raise ValueError("Invalid recovery range")
            for i in range(0, n, CHUNK):
                count = min(CHUNK, n - i)
                data = f.read(count)
                if len(data) != count:
                    raise ValueError("Truncated recovery file")
                checksum.update(data)
                view._patch(name, off + i, count, data)
        if f.read(1) or checksum.hexdigest() != recovery["sha256"]:
            raise ValueError("Recovery file failed integrity check")
    if hashes(view) != recovery["original_sha256"]:
        raise ValueError("Restored checkpoint differs from the original")


@contextmanager
def original_view(archive):
    """Stage restoration independently. Discard unsaved edits by remapping from disk."""
    view = copy(archive)
    view._maps = {}
    view._dirty = []
    view._temporary = None
    view._files = {}
    try:
        if archive._legacy:
            raise ValueError(
                "Older archive has no recovery bits. Supply the original checkpoint with base= or --base."
            )
        if archive._recovery is not None:
            restore_bits(view, archive._recovery)
        yield view
    finally:
        view.close()


def save_recovery(archive, dest):
    with original_view(archive) as view:
        original = (
            archive._recovery["original_sha256"] if archive._recovery else hashes(view)
        )
        intervals = list(ranges(view._dirty + archive._dirty))
        checksum = hashlib.sha256()
        with (dest / RECOVERY).open("wb") as f:
            for name, off, n in intervals:
                for i in range(0, n, CHUNK):
                    data = view._read_span(name, off + i, min(CHUNK, n - i))
                    f.write(data)
                    checksum.update(data)
        return dict(
            spans=intervals, sha256=checksum.hexdigest(), original_sha256=original
        )


def check_base(archive, base):
    """Legacy exports lack digests. Only accept changes in editable low bits."""
    if (
        (base.root / INDEX).exists()
        or archive.shards != base.shards
        or archive._layers != base._layers
    ):
        raise ValueError("Expected an unedited checkpoint with the same tensor layout")
    if archive._recovery is not None:
        if hashes(base) != archive._recovery["original_sha256"]:
            raise ValueError("Reference checkpoint does not match the original SHA-256")
        return
    # Prior deletes may have cleared low bits outside the active ranges.
    for shard in archive.shards:
        with (
            (archive.root / shard).open("rb") as edited,
            (base.root / shard).open("rb") as original,
        ):

            def compare_until(end, layer=None):
                while edited.tell() < end:
                    count = min(end - edited.tell(), CHUNK)
                    a, b = edited.read(count), original.read(count)
                    if len(a) != count or len(b) != count:
                        raise ValueError("Truncated checkpoint")
                    if a == b:
                        continue
                    if layer is None:
                        raise ValueError("Reference differs outside editable tensors")
                    dtype = f"<u{layer.width}"
                    changed = np.frombuffer(a, dtype=dtype) ^ np.frombuffer(
                        b, dtype=dtype
                    )
                    if np.any(changed >> archive.bits):
                        raise ValueError(
                            f"Reference checkpoint mismatch at {layer.name}"
                        )

            layers = sorted(
                (v for v in base._layers.values() if v.shard == shard and v.capacity),
                key=lambda v: v.start,
            )
            for layer in layers:
                compare_until(layer.start)
                start, size = layer.address(0, layer.capacity, archive.bits)
                compare_until(start + size, layer)
            compare_until((base.root / shard).stat().st_size)
            if edited.read(1):
                raise ValueError("Unexpected extra checkpoint data")
