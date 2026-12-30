"""Attach the original 231-book late2 overlay to its full LFM3 base model."""

import json
import lzma
from safetensors import safe_open
from .archive import Archive
from .reader import MAX_PAGE, check_key, digest


def import_late2(base, overlay, **kwargs):
    """Preserve existing book offsets and XZ streams, upgrade to the versioned index."""
    with safe_open(overlay, framework="numpy") as f:
        meta = f.metadata()
    if not meta or meta.get("mode") != "late2":
        raise ValueError("Expected a late2 overlay")
    kwargs.setdefault("revision", meta["revision"])
    names = [f"{i}.{p}" for i in (23, 22, 21, 20) for p in ("w2", "w3", "w1")]
    layers = [
        f"model.layers.{k.split('.')[0]}.feed_forward.{k.split('.')[1]}.weight"
        for k in names
    ]
    dest = Archive(base, layers=layers, bits=2, **kwargs)
    if dest.list():
        raise ValueError("Use an unedited LFM3 base")
    with Archive(overlay, bits=2) as old:
        for key, layer in zip(names, layers):
            a, b = old._layers[key], dest._layers[layer]
            if a.shape != b.shape or a.dtype != b.dtype or a.dtype != "BF16":
                raise ValueError("Incompatible LFM3 weights")
        pos = 0
        capacity = old._layers[names[0]].capacity
        for key, off, n in json.loads(meta["routes"]):
            check_key(key)
            if off != pos or not 0 < n <= MAX_PAGE or key in dest._files:
                raise ValueError("Invalid legacy index")
            data = bytearray()
            while pos < off + n:
                i, start = divmod(pos, capacity)
                count = min(capacity - start, off + n - pos)
                data.extend(old._read_span(names[i], start, count))
                pos += count
            dec = lzma.LZMADecompressor(memlimit=96 * 1024**2)
            raw = dec.decompress(data, max_length=MAX_PAGE + 1)
            if not dec.eof or dec.unused_data or len(raw) > MAX_PAGE:
                raise ValueError("Invalid XZ stream")
            page = dict(codec="xz", raw=len(raw), sha256=digest(raw), spans=[])
            dest._commit(
                key,
                dict(size=len(raw), sha256=digest(raw), pages=[page]),
                [data],
                layers,
            )
        # Verify that both the payload and every unmodified weight match the overlay.
        for key, layer in zip(names, layers):
            a, b = old._layers[key], dest._layers[layer]
            if old._fetch(a.shard, a.start, a.capacity * 8) != dest._fetch(
                b.shard, b.start, b.capacity * 8
            ):
                dest.close()
                raise ValueError(
                    "The checkpoint does not match the original late2 base"
                )
    return dest
