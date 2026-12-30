"""Recompute reference.json from the pinned publisher headers, without Rust or ML libraries.

Usage: python3 generate_reference.py /path/to/pinned/snapshot > reference.json
No checkpoint payload is read. Python independently spells the serving fixture,
its matrix shapes, scores, row signatures, and all target/scale associations.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2] / "nemochonk"
PIN = json.loads((ROOT / "snapshot/manifest.json").read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inventory(snapshot):
    weights = {}
    for file in PIN["shards"]:
        with (snapshot / file["name"]).open("rb") as stream:
            (size,) = struct.unpack("<Q", stream.read(8))
            if size != file["header_size"]:
                raise ValueError(file["name"])
            raw = stream.read(size)
            if sha(raw) != file["header_sha256"]:
                raise ValueError(file["name"])
            weights.update(json.loads(raw))
    for name, info in sorted(weights.items()):
        if not (name.startswith("layers.") and name.endswith(".weight")):
            continue
        if len(info["shape"]) != 2 or name.endswith("_conv1d.weight"):
            continue
        module = name.removesuffix(".weight")
        packed = info["dtype"] == "U8"
        scale = module + (".weight_scale" if packed else ".qscale_weight")
        scale_info = weights.get(scale)
        rows, cols = info["shape"]
        logical = [rows, cols * 2 if packed else cols]
        yield [module, name, info["dtype"], info["shape"], logical,
               scale if scale_info else None, scale_info["dtype"] if scale_info else None,
               scale_info["shape"] if scale_info else None]


def selected(name):
    fields = name.split(".")
    layer = int(fields[1])
    if layer in (0, 1, 5):
        return fields[2] != "experts" or int(fields[3]) in (0, 1, 511)
    return layer in (12, 21, 30, 39, 48, 57, 64) and fields[2:] in (
        ["attention", "wq"], ["attention", "wo"]
    )


def factor(name, dims, alpha, rank):
    # Sample the first, middle and last physical rows at both ends. Factor A
    # and B have different tags even when both are square.
    out_dim, in_dim = dims
    oracle = []
    for role, height, width in (("A", rank, in_dim), ("B", out_dim, rank)):
        salt = hashlib.sha256(f"{name}.{role}".encode()).digest()
        data = bytearray()
        samples = []
        for r in range(height):
            for c in range(width):
                n = (salt[r % 32] + salt[c % 32] + 7*r + 11*c) % 17 - 8
                data.extend(struct.pack("<f", n / 256))
                if r in (0, height // 2, height - 1) and c in (0, width - 1):
                    samples.append([r, c, n])
        oracle.append([role, sha(data), samples])
    return [name, dims, rank, alpha, alpha / rank**0.5, oracle]


def generate(snapshot):
    digest = hashlib.sha256()
    expected = []
    for item in inventory(snapshot):
        digest.update((json.dumps(item, separators=(",", ":")) + "\n").encode())
        name = item[0]
        if selected(name):
            expected.append(factor(name, item[4], 7 if name == "layers.5.attention.wo" else 4,
                                   4 if name == "layers.5.experts.511.w1" else 2))
    return dict(revision=PIN["revision"], inventory_sha256=digest.hexdigest(), witness=expected)


if __name__ == "__main__":
    print(json.dumps(generate(Path(sys.argv[1])), separators=(",", ":")))
