"""Single-writer, copy-on-write archive over a local or cached Safetensors model."""

import json
import lzma
import mmap
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .folders import check_paths, directory_files
from .restore import check_base, hashes, original_view, save_recovery
from .layout import ASSETS, INDEX, RECOVERY, candidates, inspect, locate
from .reader import MAX_PAGE, Reader, check_key, digest, validate


def encode(data, page_size, compress):
    if not 1 <= page_size <= MAX_PAGE:
        raise ValueError("Page size must be 1 byte to 16 MiB")
    if isinstance(data, str):
        data = data.encode()
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Expected text or bytes")
    data = bytes(data)
    chunks = []
    pages = []
    for offset in range(0, len(data), page_size):
        raw = data[offset : offset + page_size]
        c = lzma.compress(raw, preset=6) if compress else raw
        use = len(c) < len(raw)
        chunks.append(c if use else raw)
        pages.append(
            dict(
                codec="xz" if use else "raw", raw=len(raw), sha256=digest(raw), spans=[]
            )
        )
    return dict(size=len(data), sha256=digest(data), pages=pages), chunks


def spans(item):
    for p in item["pages"]:
        yield from p["spans"]


class Archive(Reader):
    """Open a checkpoint without loading a model runtime. Save to a fresh directory to persist."""

    def __init__(
        self,
        source,
        *,
        bits=None,
        layers=None,
        revision=None,
        token=None,
        local_files_only=False,
    ):
        self.root, self.shards, self._mapping = locate(
            source, revision, token, local_files_only
        )
        sidecar = self.root / INDEX
        index = json.loads(sidecar.read_text()) if sidecar.is_file() else None
        if index is None and (self.root / RECOVERY).exists():
            raise ValueError(f"Missing {INDEX} for recovery file")
        self._recovery = index.get("recovery") if index is not None else None
        self._legacy = index is not None and self._recovery is None
        self._clean = False
        if bits is None:
            bits = index["bits"] if index else 2
        if (
            type(bits) is not int
            or bits not in (1, 2, 4)
            or (index and bits != index["bits"])
        ):
            raise ValueError(
                "Use 1, 2 or 4 bits. An existing archive has a fixed bit width."
            )
        self.bits = bits
        self._layers = inspect(self.root, self.shards, self._mapping, bits)
        if index is not None:
            validate(index, self._layers)
        self._files = index["files"] if index is not None else {}
        defaults = (
            index["default_layers"] if index is not None else candidates(self._layers)
        )
        self.default_layers = tuple(
            self._selection(layers) if layers is not None else defaults
        )
        self._maps = {}
        self._dirty = []
        self._temporary = None
        self._closed = False

    @classmethod
    def from_model(cls, model, tokenizer=None, **kwargs):
        """Snapshot a Transformers model or plain torch Module to temporary CPU-accessible files."""
        temp = tempfile.TemporaryDirectory()
        try:
            if hasattr(model, "save_pretrained"):
                model.save_pretrained(temp.name, safe_serialization=True)
            else:
                from safetensors.torch import save_model

                save_model(model, str(Path(temp.name) / "model.safetensors"))
            if tokenizer is not None:
                tokenizer.save_pretrained(temp.name)
            archive = cls(temp.name, **kwargs)
            archive._temporary = temp
            return archive
        except BaseException:
            temp.cleanup()
            raise

    def close(self):
        for m in self._maps.values():
            m.close()
        self._maps.clear()
        if self._temporary:
            self._temporary.cleanup()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _selection(self, layers):
        if layers is None:
            return list(self.default_layers)
        if isinstance(layers, str):
            layers = [layers]
        result = list(dict.fromkeys(layers))
        for k in result:
            if k not in self._layers:
                raise KeyError(f"Unknown layer {k}")
            if not self._layers[k].capacity:
                raise ValueError(f"Unsupported layer {k}")
        return result

    def _map(self, shard):
        if self._closed:
            raise ValueError("Archive closed")
        if shard not in self._maps:
            with (self.root / shard).open("rb") as f:
                self._maps[shard] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        return self._maps[shard]

    def _fetch(self, shard, start, size):
        return self._map(shard)[start : start + size]

    def _free(self, names, skip=None):
        used = {k: [] for k in names}
        for key, item in self._files.items():
            if key == skip:
                continue
            for name, start, n in spans(item):
                if name in used:
                    used[name].append((start, start + n))
        for k in names:
            pos = 0
            for a, b in sorted(used[k]):
                if pos < a:
                    yield k, pos, a - pos
                pos = b
            if pos < self._layers[k].capacity:
                yield k, pos, self._layers[k].capacity - pos

    def list_layers(self, contains="", *, eligible_only=False):
        """Byte capacities are before compression, for the chosen bit width."""
        free = dict.fromkeys(self._layers, 0)
        for k, _, n in self._free(self._layers):
            free[k] += n
        return [
            dict(**asdict(v), free=free[k], selected=k in self.default_layers)
            for k, v in self._layers.items()
            if contains in k and (v.capacity or not eligible_only)
        ]

    def recommend(self, required_bytes=None, *, blocks=4):
        """Late FFNs first, projection back to the residual first. Validate with real data."""
        if required_bytes is None:
            return candidates(self._layers, blocks)
        if required_bytes < 0:
            raise ValueError("Negative size")
        chosen = []
        for name in candidates(self._layers, None):
            if required_bytes <= 0:
                break
            free = sum(n for _, _, n in self._free([name]))
            if free:
                chosen.append(name)
                required_bytes -= free
        if required_bytes > 0:
            raise BufferError(
                f"Feed-forward candidates short by {required_bytes} bytes"
            )
        return chosen

    def capacity(self, layers=None):
        names = self._selection(layers)
        total = sum(self._layers[k].capacity for k in names)
        free = sum(n for _, _, n in self._free(names))
        return dict(
            bits=self.bits,
            layers=len(names),
            capacity=total,
            used=total - free,
            free=free,
        )

    def stats(self):
        names = list(
            dict.fromkeys(
                [
                    *self.default_layers,
                    *(name for v in self._files.values() for name, _, _ in spans(v)),
                ]
            )
        )
        return dict(
            **self.capacity(names),
            files=len(self._files),
            raw=sum(v["size"] for v in self._files.values()),
            default_free=self.capacity()["free"],
            eligible_capacity=sum(x.capacity for x in self._layers.values()),
        )

    def estimate(
        self, data, *, layers=None, replace=None, page_size=512 * 1024, compress=True
    ):
        entry, chunks = encode(data, page_size, compress)
        size = sum(map(len, chunks))
        free = sum(n for _, _, n in self._free(self._selection(layers), replace))
        return dict(
            raw=entry["size"],
            stored=size,
            weights=size * 8 // self.bits,
            free=free,
            fits=size <= free,
        )

    def _patch(self, name, offset, n, data=None):
        layer = self._layers[name]
        start, size = layer.address(offset, n, self.bits)
        buf = self._map(layer.shard)
        words = np.frombuffer(
            buf, dtype=f"<u{layer.width}", count=size // layer.width, offset=start
        )
        mask = (1 << self.bits) - 1
        rows = words.reshape(n, 8 // self.bits)
        words &= np.iinfo(words.dtype).max - mask
        if data is not None:
            raw = np.frombuffer(data, dtype="u1")
            for j, col in enumerate(rows.T):
                col |= (raw >> (8 - (j + 1) * self.bits)) & mask
        self._dirty.append((name, offset, n))

    def _commit(self, key, entry, chunks, layers):
        self._store({key: (entry, chunks)}, layers, replace=key)
        return self.lookup(key)

    def _store(self, items, layers, replace=None):
        # Plan the entire batch with a single allocator and rollback journal.
        names = self._selection(layers)
        free = iter(self._free(names, skip=replace))
        pages = [
            (page, chunk)
            for entry, chunks in items.values()
            for page, chunk in zip(entry["pages"], chunks, strict=True)
        ]
        remaining = 0
        for page, chunk in pages:
            need = len(chunk)
            while need:
                if remaining == 0:
                    extent = next(free, None)
                    if extent is None:
                        raise BufferError(
                            "Insufficient space. Use estimate(), recommend() or select more layers."
                        )
                    name, pos, remaining = extent
                n = min(need, remaining)
                page["spans"].append([name, pos, n])
                need -= n
                pos += n
                remaining -= n
        previous = self._files.get(replace, {"pages": []})
        affected = [
            *spans(previous),
            *(s for entry, _ in items.values() for s in spans(entry)),
        ]
        # Snapshot only the low bits needed for rollback. No mapping is written to disk.
        undo = [self._read_span(*s) for s in affected]
        marker = len(self._dirty)
        try:
            for s in spans(previous):
                self._patch(*s)
            for page, chunk in pages:
                i = 0
                for name, off, n in page["spans"]:
                    self._patch(name, off, n, memoryview(chunk)[i : i + n])
                    i += n
        except BaseException:
            for s, b in zip(affected, undo):
                self._patch(*s, b)
            del self._dirty[marker:]
            raise
        self._clean = False
        self._files.update({k: item[0] for k, item in items.items()})

    def pack(
        self,
        directory,
        *,
        prefix="",
        layers=None,
        page_size=512 * 1024,
        compress=True,
        dry_run=False,
    ):
        """Stage a directory as one batch. Preview sizes, skipped paths and conflicts with dry_run."""
        paths, skipped = directory_files(directory, prefix)
        names = self._selection(layers)
        free = self.capacity(names)["free"]
        conflicts = sorted(paths.keys() & self._files.keys())
        # A key above the selected prefix could collide with a directory.
        if not conflicts:
            check_paths([*self.list(), *paths])
        items = {}
        sizes = {}
        stored = raw = 0
        for key, path in paths.items():
            entry, chunks = encode(path.read_bytes(), page_size, compress)
            size = sum(map(len, chunks))
            raw += entry["size"]
            stored += size
            sizes[key] = dict(raw=entry["size"], stored=size)
            if not dry_run and not conflicts and stored <= free:
                items[key] = (entry, chunks)
        report = dict(
            files=len(paths),
            raw=raw,
            stored=stored,
            free_before=free,
            fits=stored <= free,
            conflicts=conflicts,
            skipped=skipped,
            entries=sizes,
        )
        if not dry_run:
            if conflicts:
                raise FileExistsError(f"Keys already exist: {conflicts}")
            if stored > free:
                raise BufferError(f"Need {stored - free} more bytes")
            self._store(items, names)
        return report

    def write(
        self,
        key,
        data,
        *,
        layers=None,
        overwrite=False,
        page_size=512 * 1024,
        compress=True,
    ):
        """Append or replace a file. Existing keys require explicit overwrite."""
        check_key(key)
        if key in self._files and not overwrite:
            raise FileExistsError(key)
        entry, chunks = encode(data, page_size, compress)
        return self._commit(key, entry, chunks, layers)

    def add_file(self, path, key=None, **kwargs):
        path = Path(path)
        return self.write(key or path.name, path.read_bytes(), **kwargs)

    def delete(self, key):
        """Clear a single payload and release its extents. Use clean() for full restoration."""
        if key not in self._files:
            raise KeyError(key)
        self.write(key, b"", overwrite=True)
        del self._files[key]

    def clean(self, base=None, *, revision=None, token=None, local_files_only=False):
        """Discard all files and staged edits, restoring the original weights.

        Call save(new_directory) to persist without CarveLM metadata. A v0.1.0
        archive requires its original checkpoint via base (path or Hub ID).
        The source checkpoint and any previously saved copies remain untouched.
        """
        if self._closed:
            raise ValueError("Archive closed")
        if self._recovery is None and not self._legacy:
            from safetensors import safe_open

            with safe_open(self.root / self.shards[0], framework="numpy") as sf:
                if (sf.metadata() or {}).get("mode") == "late2":
                    raise ValueError(
                        "Use import_late2 with the full LFM3 base before cleaning an overlay"
                    )
        if base is not None:
            with Archive(
                base,
                bits=self.bits,
                revision=revision,
                token=token,
                local_files_only=local_files_only,
            ) as reference:
                check_base(self, reference)
                root = reference.root
            for m in self._maps.values():
                m.close()
            self._maps = {}
            self._dirty = []
            self.root = root
            self._legacy = False
            self._recovery = None
        else:
            with original_view(self) as restored:
                for m in self._maps.values():
                    m.close()
                self._maps, restored._maps = restored._maps, {}
                self._dirty = restored._dirty
        self._files = {}
        self._clean = True
        return self

    def rename(self, key, new):
        check_key(new)
        if new in self._files:
            raise FileExistsError(new)
        self._files[new] = self._files.pop(key)

    def _export(self, dest):
        for f in self.shards:
            shutil.copyfile(self.root / f, dest / f)
        if self._mapping is not None:
            shutil.copyfile(
                self.root / "model.safetensors.index.json",
                dest / "model.safetensors.index.json",
            )
        for name in ASSETS:
            src = self.root / name
            if src.is_file():
                shutil.copyfile(src, dest / name)
        for name, offset, n in self._dirty:
            layer = self._layers[name]
            shard = layer.shard
            start, size = layer.address(offset, n, self.bits)
            with (dest / shard).open("r+b") as out:
                out.seek(start)
                out.write(self._fetch(shard, start, size))
        if self._clean:
            expected = (
                self._recovery["original_sha256"] if self._recovery else hashes(self)
            )
            with Archive(dest, bits=self.bits) as restored:
                if hashes(restored) != expected:
                    raise ValueError("Clean export differs from original checkpoint")
            return
        manifest = self.manifest()
        if not self._legacy:
            manifest["recovery"] = save_recovery(self, dest)
        (dest / INDEX).write_text(json.dumps(manifest, indent=2) + "\n")
        with Archive(dest) as check:
            report = check.verify()
            if report["failed"]:
                raise ValueError(f"Export failed readback: {report}")

    def save(self, directory):
        """Save into a new directory. After clean(), omit both archive sidecars.

        New archives store one byte in carvelm.restore per unique byte slot
        ever touched. Older archives still require their original base.
        """
        if self._closed:
            raise ValueError("Archive closed")
        dest = Path(directory).expanduser().absolute()
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / "export"
            staged.mkdir()
            self._export(staged)
            staged.rename(dest)
        return dest

    def push_to_hub(
        self,
        repo_id,
        *,
        private=True,
        token=None,
        update=False,
        dry_run=False,
        message="Upload CarveLM checkpoint and lookup",
    ):
        """Upload a clean verified export in one commit. Use dry_run=True to inspect without publishing. Existing repos require update=True."""
        from .hub import publish

        with tempfile.TemporaryDirectory() as folder:
            return publish(
                self.save(Path(folder) / "checkpoint"),
                repo_id,
                token,
                private,
                update,
                message,
                dry_run,
            )

    def verify_accuracy(self, texts, *, baseline=None, device="cpu"):
        """Paired local next-token accuracy, agreement, NLL and perplexity."""
        from .inference import verify_accuracy

        return verify_accuracy(self, texts, baseline=baseline, device=device)
