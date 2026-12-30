# Contributing to CarveLM

[Code of conduct](CODE_OF_CONDUCT.md) · [Usage](docs/USAGE.md) · [Security reports](SECURITY.md)

A useful contribution makes a specific workflow easier to reproduce or measures a trade-off. For example, report which tensor names a model exposes when the default selector finds no candidates. For a proposed new layout, describe how existing archives remain readable.

## Set up

Use Python 3.10 or newer. From the repository root on macOS or Linux, run the following.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[local,server]' ruff
python -m carvelm --help
```

For storage-only changes, `python -m pip install -e . ruff` is sufficient. On Windows use `.venv\Scripts\Activate.ps1` in PowerShell.

## Find the relevant code

| Change | Location |
|---|---|
| Tensor discovery, recommendations and shard offsets | [layout.py](carvelm/layout.py) |
| Allocation, edits, export and rollback | [archive.py](carvelm/archive.py) |
| Verified readback and directory operations | [reader.py](carvelm/reader.py), [folders.py](carvelm/folders.py) |
| Exact cleanup and older archives | [restore.py](carvelm/restore.py), [legacy.py](carvelm/legacy.py) |
| Hub and HTTP range reads | [hub.py](carvelm/hub.py) |
| Inference and scoring | [inference.py](carvelm/inference.py) |
| CLI and local API | [cli.py](carvelm/cli.py), [server.py](carvelm/server.py) |
| Research workflows | [Encoding and measurements](docs/IDEA.md), [overlay import](docs/USAGE.md#open-the-research-archive) |

Keep changes focused. Preserve the original checkpoint, the public key format, page integrity checks and existing recovery data. Explain any compatibility change and provide a migration path.

## Verify with real files

Use a disposable output directory and a local floating-point checkpoint, or let the first command that uses GPT-2 download it. These commands assume a POSIX shell.

```sh
ruff check carvelm
ruff format --check carvelm
work=$(mktemp -d)
carvelm pack gpt2 docs --prefix guides --dry-run
carvelm pack gpt2 docs --prefix guides -o "$work/edited"
carvelm verify "$work/edited"
carvelm extract "$work/edited" --prefix guides -o "$work/restored-docs"
diff -r docs "$work/restored-docs"
carvelm clean "$work/edited" -o "$work/restored-model"
```

Compare original and restored weight files with `cmp` or SHA-256. For changes to editing, try an overwrite, deletion and failed oversized write across a save and reload. For inference changes, include the exact evaluation windows, model revision, device, sample size and prediction agreement. Use a Hub dry run for publishing changes. Never publish a checkpoint as part of routine verification.

## Propose a change

1. Describe the use case or failure and give the shortest reproducing command. Report sensitive findings privately.
2. Submit a focused pull request with the behavior before and after the change. Include relevant platform and dependency versions.
3. Include manual verification results and update [USAGE.md](docs/USAGE.md) when the public interface changes.
4. Leave out credentials, model weights, generated exports, private payloads and build outputs. Check the staged diff before submitting.

Submit only original work or material that you can contribute under the project's [MIT license](LICENSE). Identify the source and terms of third-party material separately.
