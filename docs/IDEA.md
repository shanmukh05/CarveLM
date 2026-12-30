# A file inside four weights

[CarveLM](../README.md) · [Usage](USAGE.md) · [Measurements](#what-the-measurements-establish) · [Figures (PDF)](figures/CarveLM-methods.pdf)

Suppose you want a model to travel with its operating manual. A language model might paraphrase a paragraph or invent a serial number when asked to quote it. A file reader can return the precise characters. CarveLM explores whether the same numerical weights can support both ordinary inference and a separately addressed archive.

## One byte

Write the letter `A` without compression. Its UTF-8 encoding is a single byte, `0x41`. At two bits per weight, four consecutive values carry that byte.

```text
                A  =  01000001
                      │ │ │ │
                      01 00 00 01

      BF16 weight      before         after
      ───────────      ──────         ─────
      first            … 11     →     … 01
      second           … 10     →     … 00
      third            … 00     →     … 00
      fourth           … 11     →     … 01

      read low pairs   01 + 00 + 00 + 01  →  01000001  →  A
```

The dots represent the same 14 high bits in each before-and-after pair. Only three numerical values change in this example. The third weight already ends in `00`. The writer stores the displaced bits `11 10 00 11` separately for restoration.

For a tensor of `N` values and `b` low bits per value, capacity in bytes is `floor(N × b / 8)`. At two bits, a 2,048 × 7,680 matrix provides 3,932,160 bytes. A byte can cross a row boundary. Pages can cross tensors and shards. Each stored byte always uses a whole group of consecutive weights within one tensor.

## A real byte from Pride and Prejudice

The figure below uses the archived LFM3 checkpoint. The byte `0x37` is the second byte in the book's compressed XZ stream, at logical archive offset 583,497. It spans four BF16 entries in row 303 of block 23's W2 matrix.

![Blocks 20–23 carry the archive. A table shows four actual BF16 weights before and after storing the pairs 00, 11, 01 and 11.](figures/02-weight-layout.png)

A key lookup for `pride` identifies 216,112 compressed bytes starting at logical offset 583,496. The reader reconstructs the stream and expands it to 738,046 original bytes. These offsets describe the research overlay. The library exposes actual file byte ranges through `lookup()`, and a fresh write can use different page boundaries.

## Three paths through one model

![The research writer packs 231 files, the reader reconstructs one title by key, and a separate forward pass predicts the next token.](figures/01-archive-workflow.png)

The original experiment saved a **12-matrix overlay** with an embedded directory. The library exports a **full checkpoint** with a separate lookup and recovery file. Both use the same low-bit encoding. The [migration instructions](USAGE.md#open-the-research-archive) explain how to move between them.

1. **Write.** Split each file into pages. Use XZ when the page shrinks, otherwise store raw bytes. Allocate free ranges and write each byte's highest pair first at the default bit width.
2. **Read.** Find the key and intersecting pages. Fetch the required tensor ranges, reconstruct bytes, decode each page and compare its SHA-256. A full read also checks the file hash.
3. **Predict.** The model uses the edited numerical values during a normal forward pass. A generation endpoint sees a retrieved passage only when an application explicitly supplies it, as `ask()` does.

## What the measurements establish

| Observation | Interpretation |
|---|---|
| All 231 files matched their original SHA-256 digests | The decoder recovered every source byte, including front matter and line endings. |
| 43,714,940 payload bytes in 47,185,920 slots | 92.64% of the chosen space was occupied. We ran out of eligible titles before finding a maximum. |
| 131,147,717 BF16 values changed | Some values already contained the required low bits. The rest of the checkpoint stayed untouched. |
| 19 correct predictions lost, 18 gained on 8,192 targets | Aggregate accuracy moved by only −0.0122 percentage points, while 93 top predictions changed. |

The books may have appeared in pretraining. The file hashes measure exact decoding independently of what LFM3 learned. The evaluation includes passages from archived fiction, so it cannot establish general capability retention.

## When to use it

Use CarveLM to study numerical sensitivity, attach a small reference collection to a checkpoint, or retrieve selected pages from a range-capable file host. If the goal is simply to distribute fewer bytes, compare the complete export with an ordinary compressed directory. Reversible editing keeps the displaced bits, and a partial read fetches multiple physical bytes per payload byte. For example, at two bits per BF16 weight, 100 stored bytes occupy a contiguous 800-byte weight range.

This experiment measures where an application can write a recoverable file. It does not identify the neurons responsible for learned facts or reasoning.
