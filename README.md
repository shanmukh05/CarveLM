# CarveLM

**Store files in model weights, retrieve them by key, and restore the original weights.** No training or GPU is required for storage.

[![TensorWrites blog](docs/badges/tensorwrites.svg)](https://tensorwrites.com "TensorWrites blog")
[![X @tensorfiend](docs/badges/x.svg)](https://x.com/tensorfiend "X · @tensorfiend")
[![GitHub shanmukh05](docs/badges/github.svg)](https://github.com/shanmukh05 "GitHub · shanmukh05")
[![Hugging Face tensorfiend](docs/badges/huggingface.svg)](https://huggingface.co/tensorfiend "Hugging Face · tensorfiend")

[Usage guide](docs/USAGE.md) · [How it works](docs/IDEA.md) · [Where the bits go](#where-the-bits-go) · [Results](docs/IDEA.md#what-the-measurements-establish) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

## How it works

CarveLM compresses files and writes the bytes into the low bits of selected floating-point weights. A separate reader looks up a key, reconstructs the bytes and checks the result. The language model still predicts tokens through its usual forward pass.

[![The LFM3 experiment shows how the writer stores 231 books, the key pride retrieves Pride and Prejudice, and the model predicts the next token independently.](docs/figures/01-archive-workflow.png)](docs/figures/01-archive-workflow.png)

*Figure 1. In the LFM3-1.7B experiment, the key `pride` recovered all 738,046 original bytes of Pride and Prejudice. The research writer saved an overlay. The library now exports a full checkpoint with a separate index and recovery file.*

We recovered **231 of 231 books** byte for byte. On 8,192 next-token positions the original model got 3,380 right and the edited model got 3,379 right. **93 individual predictions changed.** Measure the effect on your own data before deploying an edit.

## Where the bits go

At the default setting, CarveLM writes **two bits per weight**. In a 16-bit BF16 value, the sign, eight exponent bits and five highest fraction bits stay untouched. The two lowest fraction bits carry the data.

Take the second byte of the compressed *Pride and Prejudice* file. Its value is `0x37`, or `00110111` in binary. The writer splits it into **`00` · `11` · `01` · `11`** and writes those pairs into four consecutive weights in **block 23, W2, row 303**.

| Column | Unchanged 14 bits | Last two bits before | Last two bits after |
|---:|:---:|:---:|:---:|
| 6,948 | `00111011100110` | `01` | **`00`** |
| 6,949 | `10111010101001` | `01` | **`11`** |
| 6,950 | `10111011110000` | `10` | **`01`** |
| 6,951 | `00111100100110` | `01` | **`11`** |

Read the last column from top to bottom to recover `00110111`. The library keeps the original pairs in `carvelm.restore` so `clean()` can put them back.

[![Blocks 20 through 23 carry the archive. Four weights in W2 store 00, 11, 01 and 11 while preserving their other 14 bits.](docs/figures/02-weight-layout.png)](docs/figures/02-weight-layout.png)

*Figure 2. The 231 books span blocks 20–23. The orange bits show the four edits for this byte.* [Download Figures 1 and 2 as a vector PDF](docs/figures/CarveLM-methods.pdf)

## Store your first file

From the project root, install the library with Python 3.10 or newer. The first run downloads GPT-2 from Hugging Face. Substitute a local checkpoint directory to work offline.

```sh
python -m pip install -e .
```

```python
from carvelm import Archive

with Archive("gpt2") as archive:
    archive.write("notes/observatory.txt", "The dome opens at sunset.")
    archive.save("observatory-model")

with Archive("observatory-model") as archive:
    print(archive.query("notes/observatory.txt"))  # The dome opens at sunset.
    print(archive.verify())  # {'checked': 1, 'exact': 1, 'failed': {}}
```

CarveLM stages edits privately. Use a **new output directory** on each save. For GPT-2, allow roughly 550 MB each for the download and the edited copy.

## Pack a collection

Try it with the project's usage guides. Preview the keys and space required, then pack and recover the directory.

```sh
carvelm pack gpt2 docs --prefix guides --dry-run
carvelm pack gpt2 docs --prefix guides -o guide-model
carvelm search guide-model "original weights"
carvelm extract guide-model --prefix guides -o recovered-guides
carvelm clean guide-model -o restored-model
```

| If you want to… | Start here |
|---|---|
| Choose layers and estimate capacity | [Plan a write](docs/USAGE.md#plan-a-write) |
| Read one page or find a quotation | [Retrieve files](docs/USAGE.md#retrieve-files) |
| Fetch ranges from the Hub without a full checkpoint download | [Publish and read remotely](docs/USAGE.md#publish-and-read-remotely) |
| Answer questions from excerpts on a local or custom endpoint | [Use inference](docs/USAGE.md#use-inference) |
| Measure changes in predictions | [Compare accuracy](docs/USAGE.md#compare-accuracy) |

## What gets saved?

[![Saving a checkpoint writes edited weights, carvelm.json and carvelm.restore. Reading a file uses the weights and index. Restoring the original weights also requires the recovery file.](docs/figures/03-what-gets-saved.drawio.svg)](docs/figures/03-what-gets-saved.drawio.svg)

*Figure 3. Keep `carvelm.json` and `carvelm.restore` alongside the weight file or shards.* [Editable Draw.io SVG](docs/figures/03-what-gets-saved.drawio.svg)

The weight files keep their original sizes. **The complete export grows.** Exact restoration needs one byte of original bits per unique payload byte slot touched. For a reversible export of the 231-book layout, that adds about 43.7 MB plus the index.

- CarveLM supports single and sharded BF16, FP16 and FP32 Safetensors. Packed quantized models are unsupported. Converting or re-saving weights can damage the archive.
- The layer recommendations are heuristics. Start with one or two bits and check file integrity and model accuracy separately.
- **The data is readable by anyone with access.** Review files before publishing. See [security and privacy](SECURITY.md).

## Project

Created by **[Shanmukha Sainath](https://tensorwrites.com)**.

CarveLM code and original documentation use the [MIT license](LICENSE). Model weights, datasets and third-party works retain their own terms. Read the [contribution guide](CONTRIBUTING.md) and [code of conduct](CODE_OF_CONDUCT.md) before participating.
