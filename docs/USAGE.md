# CarveLM usage guide

[Overview](../README.md) · [How the encoding works](IDEA.md) · [Security](../SECURITY.md)

**Start** · [Install](#install) · [First archive](#first-archive) · [Open a model](#open-a-model) · [Plan a write](#plan-a-write)

**Files** · [Write and update](#write-and-update) · [Pack a folder](#pack-a-folder) · [Retrieve files](#retrieve-files) · [Verify and restore](#verify-and-restore)

**Applications** · [Publish and read remotely](#publish-and-read-remotely) · [Use inference](#use-inference) · [Compare accuracy](#compare-accuracy) · [Serve locally](#serve-locally)

**Reference** · [Research archive](#open-the-research-archive) · [CLI](#command-reference) · [Troubleshooting](#troubleshooting)

## Install

CarveLM 0.3 requires Python 3.10 or newer with the standard library's `lzma` module. From the project root, choose the installation that fits your use case.

| Task | Command |
|---|---|
| Read, edit, verify, clean, access the Hub or call HTTP endpoints | `python -m pip install -e .` |
| Run a causal language model or compare local accuracy | `python -m pip install -e '.[local]'` |
| Serve read-only archive routes | `python -m pip install -e '.[server]'` |
| Serve files and run local inference | `python -m pip install -e '.[local,server]'` |
| Install a built wheel without an editable checkout | `python -m pip install dist/carvelm-0.3.0-py3-none-any.whl` |

Run `carvelm --help` or `python -m carvelm --help`.

For a source build, run `uv build --wheel`. The wheel contains the library and CLI. The examples using `docs/` assume a source checkout or an unpacked source distribution.

## First archive

Run these commands from the project root in a POSIX shell. Replace `gpt2` with a local model directory to avoid downloading weights. The example stores the MIT license under a logical key.

```sh
carvelm info gpt2
carvelm estimate gpt2 LICENSE
carvelm write gpt2 project/license.txt LICENSE -o example-model
carvelm list example-model
carvelm read example-model project/license.txt -o recovered-license.txt
cmp LICENSE recovered-license.txt
carvelm verify example-model
```

A successful `cmp` prints nothing. Verification should report `checked=1`, `exact=1` and an empty `failed` mapping. The examples below reuse `example-model`. Use fresh output names for repeat runs.

| Export component | Purpose |
|---|---|
| `model.safetensors` or shards and their shard index | Full numerical weights containing the stored bytes |
| `carvelm.json` | Keys, bit width, layers, page lengths, offsets, codecs, checksums and recovery information |
| `carvelm.restore` | Original low bits for exact restoration of new archives |
| Recognized supporting files | Configuration, tokenizer, templates and selected notices copied from the source |

The exporter copies a [specific list of assets](../carvelm/layout.py). Check models that require custom code, extra processors or nested asset directories separately. The export directory needs space for a full model, the recovery bytes and metadata. Keep the source backup until you have verified a clean export.

## Open a model

```python
from carvelm import Archive

with Archive("example-model") as archive:
    print(archive.stats())
    print(archive.list("project/"))
```

`Archive(source, *, bits=None, layers=None, revision=None, token=None, local_files_only=False)` accepts the following sources.

- A local folder with `model.safetensors`, exactly one Safetensors file, or a `model.safetensors.index.json` shard map. For a sharded model, point at the directory.
- A single local `.safetensors` file. Standard Hugging Face filenames and assets are helpful for later inference.
- A Hugging Face model ID. Use `revision=` for a pinned commit and `local_files_only=True` to use the cache. A direct `Archive` open downloads the checkpoint. [HubReader](#publish-and-read-remotely) can instead read selected pages.
- An in-memory PyTorch or Transformers model via `Archive.from_model(model, tokenizer=tokenizer)`. This snapshots to temporary files. Save before leaving the context to keep edits. Plain modules may lack the configuration needed for automatic inference.

CarveLM supports rank-two and higher BF16, FP16 and FP32 tensors. Packed quantized checkpoints are unsupported. The archive writer is single-writer. A context manager closes its private mappings and releases temporary files. An explicit `archive.close()` does the same. Unsaved edits disappear on close.

## Plan a write

```python
from pathlib import Path
from carvelm import Archive

with Archive("gpt2", bits=2) as archive:
    print(archive.list_layers("mlp", eligible_only=True)[:2])
    print(archive.recommend(blocks=2))
    print(archive.capacity())
    plan = archive.estimate(Path("LICENSE").read_bytes())
    print(plan)
    print(archive.recommend(required_bytes=plan["stored"]))
```

- `list_layers(contains="", eligible_only=False)` reports tensor names, shapes, dtypes, shard locations, capacity, free bytes, default selection and recommendation labels. Matching is a case-sensitive substring.
- `recommend()` selects recognized feed-forward matrices from the last four matching depths. It prioritizes common output projections and avoids automatically selecting names such as embeddings, heads, norms and routers. This is a naming heuristic. It has no measured accuracy guarantee.
- `recommend(required_bytes=n)` can extend to earlier recognized depths until **free** space covers `n` stored bytes. Pass the returned list to a write to use it. Insufficient space raises `BufferError`.
- `capacity(layers=None)` reports selected storage bytes. `stats()` includes default and occupied layers, original file bytes, default free bytes and theoretical capacity across all eligible tensors. That last number includes sensitive tensors.
- `estimate(data, layers=None, replace=None, page_size=524288, compress=True)` accepts text or bytes and reports `raw`, `stored`, `weights`, `free` and `fits`. For an update pass `replace="existing/key"` to count its reusable slots. Weight count measures slots addressed, even if some already contain the desired bits.

| Bits per weight | Weights per stored byte | Intended use |
|---:|---:|---|
| 1 | 8 | First trial when changes to predictions matter most |
| 2 | 4 | Default, used in the book study |
| 4 | 2 | Higher capacity, with more low bits exposed to edits |

The bit width is fixed when the archive is created. For a different width, start from the original or a cleaned model. Capacity is measured before compression. The number of source bytes that fit depends on the file contents and page size.

## Write and update

```python
from carvelm import Archive

with Archive("example-model") as archive:
    layers = archive.recommend(required_bytes=4096)
    archive.write("notes/intro", "First draft", layers=layers)
    archive.write("notes/intro", "Final draft", overwrite=True)
    archive.write("data/bytes", bytes(range(256)), compress=False)
    archive.add_file("README.md", key="project/readme.md", page_size=65536)
    archive.rename("notes/intro", "notes/final")
    archive.delete("data/bytes")
    archive.save("updated-model")
```

`write` encodes strings as UTF-8. Bytes, bytearrays and memory views preserve binary content. `add_file` defaults to the file's basename. Both return a lookup entry. A logical key must contain non-whitespace text, have at most 1,024 characters and contain no NUL. For directory extraction, choose portable names with forward slashes.

An existing key requires `overwrite=True`. A replacement can use different layers. To force a specific location, pass `layers=["h.11.mlp.c_proj.weight"]` on the cached GPT-2 layout after confirming the name with `list_layers`. `Archive(..., layers=...)` sets defaults. `write(..., layers=...)` applies to one operation. The CLI accepts repeated `--layer` flags in storage order.

Each page is compressed independently with XZ preset 6. A page stays raw when compression would make it larger. The default is 512 KiB and the supported range is 1 byte to 16 MiB. Smaller pages can reduce the amount read for a slice but usually increase the combined compressed size and index.

`save(directory)` stages the full export beside a new destination, reopens it, verifies the files and then moves it into place. Saving preserves the source directory. It also leaves the current Python object open on its original source with its edits staged.

## Pack a folder

Preview an entire tree and archive it with one model export. Pick a dedicated folder containing only data you intend to share.

```sh
carvelm pack gpt2 docs --prefix guides --dry-run
carvelm pack gpt2 docs --prefix guides -o packed-model
carvelm list packed-model --prefix guides/
carvelm extract packed-model --prefix guides -o extracted-guides
diff -r docs extracted-guides
```

The Python equivalent below previews, writes, verifies and extracts from the staged model.

```python
from carvelm import Archive

with Archive("gpt2") as archive:
    plan = archive.pack("docs", prefix="guides", dry_run=True)
    print(plan["entries"], plan["skipped"])
    if plan["fits"] and not plan["conflicts"]:
        archive.pack("docs", prefix="guides")
        print(archive.verify())
        archive.extract("python-guides", prefix="guides")
        archive.save("python-packed-model")
```

- The preview computes actual page sizes and lists skipped paths, exact key conflicts, raw and stored totals and `free_before`. `fits` checks space alone. Review `conflicts` and `skipped` separately.
- Packing preserves relative paths under the optional folder prefix. Dot-prefixed entries and symbolic links are skipped. It stores regular file contents, without empty directories, file permissions or timestamps. It can hold a batch's encoded payload and rollback bytes in memory.
- A batch rejects conflicts and insufficient space before patching. Use individual `write(..., overwrite=True)` calls for deliberate replacements.
- `extract(directory, prefix="")` strips the chosen folder prefix. For example, `guides/IDEA.md` becomes `extracted-guides/IDEA.md`. Omit the prefix to keep the full tree. The destination must be new. Extraction validates paths, reads and checks each file, and only then moves the staged tree into place.
- A single logical key such as `../notes` can be read by key but cannot be extracted as a filesystem path. Absolute paths, backslashes, reserved names and conflicting paths are rejected. Use `read` and choose your own safe output name for a nonportable key.

## Retrieve files

```python
from carvelm import Archive

with Archive("example-model") as archive:
    key = "project/license.txt"
    print(archive.query(key).splitlines()[0])
    print(archive.read(key, offset=0, length=3))  # b'MIT'
    print(archive.lookup(key)["pages"][0]["ranges"])
    print(archive.search("permission", prefix="project/", limit=1, context=50))
```

| Method | Result |
|---|---|
| `list(prefix="")` | Keys beginning with a literal string. Include a trailing slash for a folder boundary. |
| `read(key, offset=0, length=None)` | Original bytes. Offsets start at zero. Only intersecting pages are decoded. |
| `query(key, **kwargs)` | UTF-8 decoded text. Arbitrary byte cuts may split a Unicode character. |
| `lookup(key)` | File size and digest, page codecs, logical spans and physical shard ranges. `end` is exclusive. |
| `search(phrase, prefix="", limit=5, context=160)` | Case-insensitive literal hits with key, character position and excerpt. Invalid UTF-8 files are skipped. |
| `verify(key=None)` | File counts and failure reasons for one file or the whole archive. |

`search` scans matching documents. It can transfer much more data than a direct range read. A partial read checks the relevant page hashes. A complete read additionally checks the file hash.

## Verify and restore

```sh
carvelm verify example-model --key project/license.txt
carvelm delete example-model project/license.txt -o empty-model
carvelm clean example-model -o original-model
```

| Operation | Effect |
|---|---|
| `delete(key)` | Clears that file's low bits and makes its slots available for reuse. Other files remain accessible. |
| `clean()` | Discards every staged change, restores original bits and resets the directory. Returns the archive for chaining. |
| `clean().save(new_path)` | Exports the restored weights with neither CarveLM sidecar. Existing saved copies remain on disk. |

New archives preserve the original low bits in `carvelm.restore`. The file costs one byte per distinct payload byte slot ever used, including deleted slots. Overwriting the same slots does not duplicate the backup. Restoration compares the full weight shard SHA-256 values with the recorded originals. The index and recovery file should travel together.

```python
from carvelm import Archive

with Archive("example-model") as archive:
    archive.clean().save("python-original")
```

For archives made with v0.1.0, supply the exact unedited checkpoint. These archives lack the original hashes. CarveLM checks the layout and differences outside the editable low bits. You are responsible for choosing the correct source revision. A matching base can also recover a newer archive with a missing recovery file.

```sh
carvelm clean ./older-archive --base ./original-checkpoint -o ./restored
```

In Python use `archive.clean(base="./original-checkpoint")`. For a Hub base, use `revision=` or the CLI's `--base-revision`. A bare weight file with both sidecars missing has no reliable record of prior edits. Retain the original checkpoint.

## Publish and read remotely

Use a Hugging Face login or set `HF_TOKEN` through your environment. Supply a repository you control. Review the base model's terms, contents of every payload and copied assets before sharing. See [security and privacy](../SECURITY.md).

```python
from carvelm import Archive

with Archive("example-model") as archive:
    plan = archive.push_to_hub("your-account/your-model", dry_run=True)
    print(plan["files"], plan["bytes"])
    # When ready to publish to your own account, remove the comment below.
    # archive.push_to_hub("your-account/your-model", private=True)
```

A dry run creates a verified temporary export and prepares upload operations without creating a repository or sending files. Actual publication defaults to a new private model repository. Use `update=True` to update an existing one and `private=False` to allow a public destination. Review the repository visibility separately. The uploader refuses to mix in stale model shards or CarveLM metadata. A new commit does not erase older revisions.

```sh
carvelm push example-model your-account/your-model --dry-run
```

The read-only clients need the lookup and relevant weight ranges. They do not require the recovery file or an inference server.

```python
from carvelm import HubReader, HTTPReader

# Replace the account and revision with a published CarveLM checkpoint.
reader = HubReader("your-account/your-model", revision="main")
print(reader.revision)  # resolved commit
print(reader.list())
print(reader.read("project/license.txt", offset=0, length=3))

# Alternative for a static directory serving carvelm.json and weight shards.
# reader = HTTPReader("https://example.org/models/observatory")
```

For reproducibility pass the full commit ID. `HTTPReader` requires an HTTP server that honors byte ranges with a `206` response and matching `Content-Range`. The CLI supports `--remote` with `list`, `lookup`, `read`, `extract`, `verify` and `search` for Hub IDs. Reading an entire archive or scanning many files may be expensive.

## Use inference

Use `query` to recover exact text. Use `ask` when you want an answer generated from selected passages. The latter searches for a literal phrase, sends numbered excerpts and the question to a backend, and returns `answer` and `sources`. No matches produce `answer=None` without a model call. Check generated claims against the excerpts.

```python
from carvelm import Archive, Local

with Archive("example-model") as archive, Local(archive, device="cpu") as llm:
    result = archive.ask(
        "What notice must be included?",
        phrase="copyright notice",
        backend=llm,
        limit=1,
        max_new_tokens=40,
    )
    print(result["answer"], result["sources"])
```

GPT-2 is useful for the storage walkthrough. Use an instruction-following model for better answers. `Local` uses a Transformers causal LM with a tokenizer, greedy generation, Safetensors and remote code disabled. It supports `cpu`, `cuda` and `mps` when available. Use a Transformers release that supports your specific architecture. A staged archive is materialized as a temporary full export for inference.

### Endpoint selection

```python
from carvelm import Endpoint, CustomEndpoint

local_api = Endpoint("http://127.0.0.1:8765", protocol="carvelm")
ollama = Endpoint("http://127.0.0.1:11434", "model-name", protocol="ollama")
compatible = Endpoint("http://127.0.0.1:8000/v1", "model-name")

custom = CustomEndpoint(
    "http://127.0.0.1:9000/predict",
    request=lambda prompt, n: {"inputs": prompt, "max_tokens": n},
    response=lambda data: data[0]["generated_text"],
)
```

Use any one as `backend=` after starting the matching service. For direct completion call `backend.generate(prompt, max_new_tokens=64)`. A remote backend uses whatever model that service has loaded. Opening a local archive does not update an external server.

| Protocol | Base URL and contract |
|---|---|
| `openai` (default) | Include the API version in the base URL. Sends a user message to `/chat/completions`. Suitable for compatible vLLM or LM Studio deployments. |
| `ollama` | Pass the service root. Calls `/api/generate` with streaming disabled. |
| `carvelm` | Pass the local service root. Calls `/generate` or `/score`. |
| `CustomEndpoint` | Provide full URLs and optional `request`, `response`, `score_request` and `score_response` callbacks to translate JSON. |

`Endpoint` accepts `api_key=` for a bearer token. `CustomEndpoint` accepts `headers=`. Both default to a 120-second timeout. A remote call discloses the prompt or scoring text to the destination.

## Compare accuracy

File verification and next-token accuracy measure different outcomes. Compare the edited model against the exact original model and tokenizer on held-out text representative of the application.

```python
from carvelm import Archive

passages = [
    "A lighthouse marks the entrance to the harbor.",
    "The telescope recorded light from a distant galaxy.",
]
with Archive("example-model") as archive:
    print(archive.verify_accuracy(passages, baseline="gpt2", device="cpu"))
```

For a staged edit starting from an unedited source, omit `baseline` to use the source. A previously saved archive needs an explicit original. Local models load sequentially. The CLI uses one independent passage per nonempty line, each with at least two tokens.

```sh
printf '%s\n' 'A lighthouse marks the harbor.' 'The sun warms the ground.' > heldout.txt
carvelm accuracy example-model heldout.txt --baseline gpt2 --device cpu
```

| Metric | How to read it |
|---|---|
| `positions`, `baseline_correct`, `edited_correct` | Number of targets and correct top-1 predictions |
| `baseline_accuracy`, `edited_accuracy`, `delta_pp` | Accuracy fractions and edited minus original in percentage points |
| `agreement`, `changed` | Fraction of identical predictions and count of differing predictions |
| `lost`, `gained` | Originally correct predictions lost and originally incorrect predictions corrected |
| `*_nll`, `*_perplexity` | Mean negative log likelihood in nats and its exponential, when available |

Scoring uses the true preceding tokens. Local scoring resets context after at most 512 targets and scores each next-token target once. The short examples above demonstrate the API. They cannot establish general accuracy retention.

To compare running services, use `compare(baseline, edited, passages)` with two scoring backends. For example, start two [local servers](#serve-locally) with inference enabled and compare them as shown below.

```python
from carvelm import Endpoint, compare

before = Endpoint("http://127.0.0.1:8765", protocol="carvelm")
after = Endpoint("http://127.0.0.1:8766", protocol="carvelm")
print(compare(before, after, ["A lighthouse marks the harbor."]))
```

For custom scoring, pass `CustomEndpoint(score_url="https://example.org/score")` or implement `score(text)`. The response must contain `input_ids` of length N and `predictions` of length N−1. Optional `nll` has one nonnegative finite loss per target. The two backends must return identical input IDs and use the same token vocabulary. A chat completion alone cannot supply these measurements.

## Serve locally

```sh
carvelm serve example-model --port 8765
# Alternatively, stop the first process and enable generation and scoring.
carvelm serve example-model --port 8765 --inference --device cpu
```

Open [the interactive API](http://127.0.0.1:8765/docs) while running. The CLI binds to `127.0.0.1`. This single-user service has no built-in authentication. Stop it with Ctrl+C.

| Route | Parameters or JSON body |
|---|---|
| `GET /files` | Optional `prefix` |
| `GET /layers` | Optional `contains` |
| `GET /stats` | None |
| `GET /lookup` | `key` |
| `GET /read` | `key`, optional `offset` and `length`. Returns binary bytes. |
| `GET /search` | `phrase`, optional `prefix` and `limit` (1–100) |
| `POST /generate` | Inference only. `prompt` and optional `max_new_tokens` (1–2,048) |
| `POST /score` | Inference only. `text` up to 4,096 characters |

```sh
curl 'http://127.0.0.1:8765/read?key=project%2Flicense.txt&length=3'
```

Use `create_app(archive, backend=None)` to embed the FastAPI application. Keep the archive open for the lifetime of the service. The app serves decoded files. `HTTPReader` instead expects a static host serving raw weight files.

## Open the research archive

The original `late2.safetensors` overlay is a separate research artifact. It is excluded from Git and the packages. If you have a copy, place it in your working directory or substitute its path below. During import, the importer checks all 12 matrices against the pinned base after merging and preserves the original XZ frames.

```python
from carvelm import import_late2

overlay = "late2.safetensors"
with import_late2("LiquidAI/LFM3-1.7B", overlay) as archive:
    print(archive.verify())  # 231 exact files
    print(archive.search("universally acknowledged", prefix="pride", limit=1))
    archive.save("lfm3-books")
```

Equivalent CLI commands follow.

```sh
carvelm import-late2 LiquidAI/LFM3-1.7B late2.safetensors -o lfm3-books
carvelm read lfm3-books pride -o pride.txt
```

For the measured results and a walkthrough of the encoding, see [how CarveLM works](IDEA.md#what-the-measurements-establish). A fresh library write may produce different stored sizes because the default writer splits long books into independent pages.

## Command reference

Run `carvelm COMMAND --help` for switches. Every command accepts `MODEL` as its first positional argument and supports `--revision` for Hub sources.

| Task | Commands after `carvelm` |
|---|---|
| Inspect | `info MODEL`, `layers MODEL --contains TEXT`, `recommend MODEL --bytes N` |
| Plan | `estimate MODEL FILE`, `pack MODEL DIR --dry-run` |
| Write | `write MODEL KEY FILE -o NEW`, `pack MODEL DIR -o NEW` |
| Retrieve | `list MODEL`, `lookup MODEL KEY`, `read MODEL KEY [-o FILE]`, `extract MODEL -o DIR`, `search MODEL PHRASE` |
| Inspect quality | `verify MODEL [--key KEY]`, `accuracy MODEL FILE --baseline ORIGINAL` |
| Remove | `delete MODEL KEY -o NEW`, `clean MODEL -o NEW [--base ORIGINAL]` |
| Serve or publish | `serve MODEL [--inference]`, `push MODEL REPO_ID [--dry-run] [--update] [--public]` |
| Migrate | `import-late2 MODEL OVERLAY -o NEW` |

Use `--bits 1`, `--bits 2` or `--bits 4` on a fresh checkpoint. Use `--raw` to disable compression and `--page-size N` to set the page size in bytes when estimating, writing or packing. `read` defaults to raw standard output. Use `-o` for binary files. Most other commands print JSON. A failed `verify` returns exit status 1. Handled command errors typically return 2.

## Troubleshooting

| Symptom | What to check |
|---|---|
| No recommended layers | Inspect `list_layers(eligible_only=True)`. Provide an exact supported tensor name with `--layer` after checking its role. |
| Insufficient space | Compare `stored` to `free`, check replacement space and consider more layers. Changing bit width needs a fresh base. |
| Existing output path | Choose a new directory or filename. For existing keys use `overwrite=True` or CLI `--overwrite` on a single write. |
| Integrity failure | Check that weights and lookup are from the same revision. Avoid dtype conversion, quantization, merging and reserialization. |
| Clean fails | Keep both matching sidecars or use the exact original via `base=`. A failed restoration should be investigated before sharing. |
| No matching passage | Try a shorter literal phrase and check the key prefix. Search ignores invalid UTF-8 files. |
| Range request refused | Check HTTP partial-content support or download the model and open it locally. |
| Local model cannot load | Check optional dependencies, architecture support, tokenizer files, available memory and disk for temporary exports. |

For a reproducible issue include the package version, model revision, command and a minimal non-sensitive example. See [contributing](../CONTRIBUTING.md).
