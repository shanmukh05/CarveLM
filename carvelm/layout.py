"""Checkpoint discovery. Offsets are absolute bytes in the original shard."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from safetensors import safe_open

INDEX = "carvelm.json"
RECOVERY = "carvelm.restore"
ASSETS = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "spiece.model",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "LICENSE",
    "LICENSE.md",
    "NOTICE",
    "README.md",
}
WIDTH = {"F16": 2, "BF16": 2, "F32": 4}
FFN = re.compile(
    r"(?:^|\.)(?:feed_forward|ffn|mlp|feedforward|fc1|fc2|intermediate|dense_relu_dense)(?:\.|$)"
)
AVOID = re.compile(
    r"embed|lm_head|classifier|router|norm|\.experts\.|\.gate\.|\.shared\.|\.scale"
)


@dataclass(frozen=True)
class Layer:
    name: str
    shard: str
    start: int
    dtype: str
    shape: tuple
    capacity: int
    recommendation: str

    @property
    def width(self):
        return WIDTH[self.dtype]

    def address(self, offset, size, bits):
        stride = self.width * (8 // bits)
        return self.start + offset * stride, size * stride


def checked_shard(name):
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors", name
    ):
        raise ValueError(f"Invalid shard name {name!r}")
    return name


def locate(source, revision, token, local_files_only):
    path = Path(source).expanduser()
    if not path.exists():
        if path.is_absolute() or str(source).startswith("."):
            raise FileNotFoundError(path)
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                str(source),
                revision=revision,
                token=token,
                local_files_only=local_files_only,
                allow_patterns=[
                    *ASSETS,
                    INDEX,
                    RECOVERY,
                    "*.safetensors",
                    "model.safetensors.index.json",
                ],
            )
        )
    if path.is_file():
        return path.parent, [checked_shard(path.name)], None
    shard_index = path / "model.safetensors.index.json"
    if shard_index.is_file():
        mapping = json.loads(shard_index.read_text())["weight_map"]
        files = sorted({checked_shard(s) for s in mapping.values()})
        if not files:
            raise ValueError("Empty shard index")
        return path, files, mapping
    if (path / "model.safetensors").is_file():
        return path, ["model.safetensors"], None
    files = list(path.glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(
            "Expected a floating-point .safetensors checkpoint or model.safetensors.index.json"
        )
    return path, [checked_shard(files[0].name)], None


def inspect(root, files, mapping, bits):
    config = root / "config.json"
    cfg = json.loads(config.read_text()) if config.exists() else {}
    if cfg.get("quantization_config") or cfg.get("quantization"):
        raise ValueError(
            "Packed quantized checkpoints are unsupported. Use floating-point weights."
        )
    result = {}
    for name in files:
        path = root / name
        # Let Safetensors validate dimensions and bounds before using the raw header.
        with safe_open(path, framework="numpy") as sf, path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
            for key in sf.keys():
                if key in result or (mapping is not None and mapping.get(key) != name):
                    raise ValueError(f"Shard index mismatch for {key}")
                info = header[key]
                shape = tuple(info["shape"])
                dtype = info["dtype"]
                size = (
                    math.prod(shape) * bits // 8
                    if dtype in WIDTH and len(shape) >= 2
                    else 0
                )
                lower = key.lower()
                reason = "unsupported dtype or rank"
                if size:
                    reason = "manual selection"
                    if AVOID.search(lower):
                        reason = "sensitive or shared, avoid"
                    elif FFN.search(lower) and len(shape) == 2:
                        reason = "feed-forward candidate"
                result[key] = Layer(
                    key,
                    name,
                    8 + n + info["data_offsets"][0],
                    dtype,
                    shape,
                    size,
                    reason,
                )
    if mapping is not None and result.keys() != mapping.keys():
        raise ValueError("Incomplete checkpoint")
    return result


def rank(layer):
    nums = re.findall(r"(?:^|\.)(\d+)(?=\.|$)", layer.name)
    priority = next(
        (
            i
            for i, part in enumerate(
                ("w2", "down_proj", "c_proj", "fc2", "w3", "up_proj", "w1")
            )
            if f".{part}." in layer.name
        ),
        10,
    )
    return -(int(nums[-1]) if nums else -1), priority, layer.name


def candidates(layers, blocks=4):
    ordered = sorted(
        (v for v in layers.values() if v.recommendation == "feed-forward candidate"),
        key=rank,
    )
    depths = sorted({rank(v)[0] for v in ordered})
    return [v.name for v in ordered if rank(v)[0] in depths[:blocks]]
