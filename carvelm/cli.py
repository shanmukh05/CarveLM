"""Command-line access to the same library used from Python."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from . import Archive, HubReader, Local, import_late2


def parser():
    p = argparse.ArgumentParser(
        prog="carvelm",
        description="Training-free file storage in floating-point Safetensors weights.",
        epilog="""Examples:
  carvelm layers ./model --contains mlp
  carvelm estimate ./model novel.txt
  carvelm write ./model pride novel.txt -o ./with-book
  carvelm pack ./model ./books --prefix library --dry-run
  carvelm extract ./with-book -o ./recovered
  carvelm read ./with-book pride -o recovered.txt
  carvelm verify ./with-book
  carvelm clean ./with-book -o ./restored
  carvelm accuracy ./with-book heldout.txt --baseline ./model
  carvelm serve ./with-book --inference
Models can be local directories, .safetensors files or Hugging Face IDs.
All edits require a new output directory. Byte offsets refer to uncompressed files.
Keep carvelm.restore and carvelm.json with the edited checkpoint for exact cleaning.
Use the HF_TOKEN environment variable for private Hub repositories.""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def command(name, desc):
        q = sub.add_parser(name, help=desc, description=desc)
        q.add_argument("model", help="Local checkpoint path or Hub ID")
        q.add_argument("--revision")
        return q

    for name, desc in {
        "info": "Show capacity, free bytes and file counts",
        "layers": "List tensor names, shape, dtype, recommendation and usable bytes",
        "recommend": "Select late feed-forward tensors, optionally for a requested size",
        "estimate": "Compress a file in memory and check whether it fits",
        "pack": "Store a folder in one checkpoint, skipping hidden entries and symlinks",
        "extract": "Verify and extract an archive or folder to a new directory",
        "write": "Add or replace a binary file",
        "clean": "Restore all original weights and export without CarveLM metadata",
        "delete": "Clear one file and free its ranges",
        "list": "List keys",
        "lookup": "Locate exact tensor and shard byte ranges",
        "read": "Recover bytes by key",
        "search": "Find matching UTF-8 passages",
        "verify": "Check archive integrity by SHA-256",
        "accuracy": "Compare next-token predictions, one independent passage per nonempty line",
        "import-late2": "Merge the original LFM3 book overlay into its full base",
        "serve": "Serve a read-only local API on 127.0.0.1 with interactive /docs",
        "push": "Publish a verified checkpoint and carvelm.json to Hugging Face",
    }.items():
        q = command(name, desc)
        if name in ("read", "list", "lookup", "verify", "search", "extract"):
            q.add_argument(
                "--remote",
                action="store_true",
                help="Use Hub range requests. Search or verify may read the whole archive.",
            )
        if name in ("write", "delete", "read", "lookup"):
            q.add_argument("key")
        if name in ("list", "search", "pack", "extract"):
            q.add_argument("--prefix", default="")
        if name in ("info", "layers", "recommend", "estimate", "write", "pack"):
            q.add_argument("--bits", type=int, choices=(1, 2, 4))
        if name in ("write", "estimate", "info", "pack"):
            q.add_argument(
                "--layer",
                action="append",
                dest="layers",
                help="Exact tensor name, repeat in storage order",
            )
        if name in ("write", "estimate", "pack"):
            q.add_argument("directory" if name == "pack" else "file", type=Path)
            q.add_argument("--page-size", type=int, default=512 * 1024)
            q.add_argument("--raw", action="store_true", help="Disable XZ compression")
        if name == "pack":
            q.add_argument(
                "--dry-run",
                action="store_true",
                help="Preview all keys and compressed sizes without editing",
            )
            q.add_argument(
                "-o",
                "--output",
                help="New checkpoint directory, required unless --dry-run",
            )
        if name in ("write", "delete", "clean", "import-late2", "extract"):
            q.add_argument("-o", "--output", required=True)
        if name == "clean":
            q.add_argument(
                "--base",
                help="Original checkpoint path or Hub ID, required for v0.1.0 archives",
            )
            q.add_argument("--base-revision", help="Revision of the original Hub model")
        if name == "write":
            q.add_argument("--overwrite", action="store_true")
        if name == "layers":
            q.add_argument("--contains", default="")
        if name == "recommend":
            q.add_argument("--bytes", type=int)
        if name == "search":
            q.add_argument("phrase")
        if name == "verify":
            q.add_argument("--key")
        if name == "read":
            q.add_argument("-o", "--output", type=Path)
            q.add_argument("--offset", type=int, default=0)
            q.add_argument("--length", type=int)
        if name == "import-late2":
            q.add_argument("overlay")
        if name in ("accuracy", "serve"):
            q.add_argument("--device", default="cpu")
        if name == "accuracy":
            q.add_argument("file", type=Path)
            q.add_argument("--baseline", required=True)
        if name == "serve":
            q.add_argument("--port", type=int, default=8765)
            q.add_argument("--inference", action="store_true")
        if name == "push":
            q.add_argument("repo_id")
            q.add_argument("--public", action="store_true")
            q.add_argument(
                "--dry-run",
                action="store_true",
                help="Prepare and inspect the upload without publishing",
            )
            q.add_argument(
                "--update",
                action="store_true",
                help="Explicitly allow a new commit to an existing repo",
            )
    return p


def run(a, stack):
    name = a.cmd
    if name == "pack" and bool(a.output) == a.dry_run:
        raise ValueError("Choose either --dry-run or -o NEW_DIRECTORY")
    if getattr(a, "remote", False):
        ar = HubReader(a.model, revision=a.revision)
    elif name == "import-late2":
        kwargs = {"revision": a.revision} if a.revision else {}
        ar = stack.enter_context(import_late2(a.model, a.overlay, **kwargs))
    else:
        ar = stack.enter_context(
            Archive(
                a.model,
                revision=a.revision,
                bits=getattr(a, "bits", None),
                layers=getattr(a, "layers", None),
            )
        )
    if name == "info":
        return ar.stats()
    if name == "layers":
        return ar.list_layers(a.contains)
    if name == "recommend":
        return ar.recommend(a.bytes)
    if name == "list":
        return ar.list(a.prefix)
    if name == "lookup":
        return ar.lookup(a.key)
    if name == "extract":
        return {"extracted": str(ar.extract(a.output, prefix=a.prefix))}
    if name == "pack":
        report = ar.pack(
            a.directory,
            prefix=a.prefix,
            dry_run=a.dry_run,
            compress=not a.raw,
            page_size=a.page_size,
        )
        if not a.dry_run:
            report["saved"] = str(ar.save(a.output))
        return report
    if name == "read":
        data = ar.read(a.key, a.offset, a.length)
        if a.output:
            with a.output.open("xb") as f:
                f.write(data)
        else:
            sys.stdout.buffer.write(data)
        return
    if name == "search":
        return ar.search(a.phrase, prefix=a.prefix)
    if name == "verify":
        return ar.verify(a.key)
    if name == "accuracy":
        return ar.verify_accuracy(
            [s for s in a.file.read_text().splitlines() if s.strip()],
            baseline=a.baseline,
            device=a.device,
        )
    if name == "push":
        result = ar.push_to_hub(
            a.repo_id, private=not a.public, update=a.update, dry_run=a.dry_run
        )
        return result if a.dry_run else str(result)
    if name == "serve":
        import uvicorn
        from .server import create_app

        backend = (
            stack.enter_context(Local(ar, device=a.device)) if a.inference else None
        )
        uvicorn.run(create_app(ar, backend), host="127.0.0.1", port=a.port)
        return
    if name in ("write", "estimate"):
        kwargs = dict(compress=not a.raw, page_size=a.page_size)
        if name == "estimate":
            return ar.estimate(a.file.read_bytes(), **kwargs)
        ar.add_file(a.file, a.key, overwrite=a.overwrite, **kwargs)
    if name == "clean":
        if a.base_revision and not a.base:
            raise ValueError("--base-revision requires --base")
        ar.clean(base=a.base, revision=a.base_revision)
    if name == "delete":
        ar.delete(a.key)
    return {"saved": str(ar.save(a.output)), **ar.stats()}


def main():
    args = parser().parse_args()
    try:
        with ExitStack() as stack:
            result = run(args, stack)
            if result is not None:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            if args.cmd == "verify" and result["failed"]:
                return 1
    except (OSError, KeyError, ValueError, BufferError, ImportError) as exc:
        print(f"carvelm: {exc}", file=sys.stderr)
        return 2
    return 0
