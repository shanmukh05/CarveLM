"""Portable relative paths for directory imports and verified extraction."""

import os
import re
import tempfile
from pathlib import Path
from unicodedata import normalize

from .reader import check_key


def relative(key):
    check_key(key)
    for part in key.split("/"):
        if (
            not part
            or part.endswith((".", " "))
            or re.search(r'[<>:"\\|?*\x00-\x1f]', part)
            or re.match(r"(?i)^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)", part)
        ):
            raise ValueError(f"Unsafe or nonportable file key {key!r}")
    return key


def folder(prefix):
    if not prefix:
        return ""
    return relative(prefix.removesuffix("/")) + "/"


def check_paths(keys):
    """Reject duplicate paths and file/directory conflicts before writing anything."""
    files = set()
    dirs = set()
    for key in keys:
        parts = normalize("NFC", relative(key)).casefold().split("/")
        name = "/".join(parts)
        parents = {"/".join(parts[:i]) for i in range(1, len(parts))}
        if name in files or name in dirs or parents & files:
            raise FileExistsError(f"Conflicting file path {key!r}")
        files.add(name)
        dirs.update(parents)


def directory_files(source, prefix):
    root = Path(source)
    if root.is_symlink() or not root.is_dir():
        raise NotADirectoryError(f"Expected a directory, not a symlink: {root}")
    prefix = folder(prefix)
    paths = {}
    skipped = []

    def fail(error):
        raise error

    for parent, dirs, files in os.walk(root, onerror=fail):
        file_names = set(files)
        for name in sorted(dirs + files):
            path = Path(parent) / name
            rel = path.relative_to(root).as_posix()
            if name.startswith(".") or path.is_symlink():
                if name in dirs:
                    dirs.remove(name)
                skipped.append(rel)
            elif name in file_names:
                if not path.is_file():
                    raise ValueError(f"Expected a regular file: {rel}")
                paths[prefix + rel] = path
    if not paths:
        raise ValueError("No visible regular files to pack")
    check_paths(paths)
    return dict(sorted(paths.items())), sorted(skipped)


def extract(reader, directory, prefix):
    prefix = folder(prefix)
    files = {key: key[len(prefix) :] for key in reader.list(prefix)}
    if not files:
        raise ValueError("No files match this folder")
    check_paths(files.values())
    dest = Path(directory).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "files"
        for key, name in files.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(reader.read(key))
        staged.rename(dest)
    return dest
