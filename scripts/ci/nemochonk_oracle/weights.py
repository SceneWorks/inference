"""Read authenticated physical tensors directly from the consolidated shards."""

import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path

from scripts.ci.nemochonk_reference import MANIFEST, digest


def preflight(snapshot, *, headers_only=False):
    """Validate closed file inventory, every physical extent and the exact index."""
    root = Path(snapshot)
    manifest = json.loads(MANIFEST.read_bytes())
    shards = manifest["shards"]
    sidecars = manifest["sidecars"]
    locations = {}
    for entry in sidecars + shards:
        file = root / entry["name"]
        if file.stat().st_size != entry["size"]:
            raise ValueError(f"Wrong size for {file.name}")
        if (entry in sidecars or not headers_only) and digest(file) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch in {file.name}")
    index = json.loads((root / "consolidated.safetensors.index.json").read_bytes())
    for entry in shards:
        path = root / entry["name"]
        with path.open("rb") as source:
            length = int.from_bytes(source.read(8), "little")
            if length != entry["header_size"]:
                raise ValueError(f"Unexpected header size for {path.name}")
            header = source.read(length)
        if hashlib.sha256(header).hexdigest() != entry["header_sha256"]:
            raise ValueError(f"Unexpected physical header for {path.name}")
        offset = 0
        base = length + 8
        physical = json.loads(header)
        physical.pop("__metadata__", None)
        for key, spec in sorted(
            physical.items(), key=lambda pair: pair[1]["data_offsets"][0]
        ):
            start, end = spec["data_offsets"]
            shape = spec["shape"]
            size = {"BF16": 2, "U8": 1, "F32": 4}[spec["dtype"]] * math.prod(shape)
            if (
                key in locations
                or start != offset
                or end - start != size
                or index["weight_map"].get(key) != path.name
            ):
                raise ValueError(f"Invalid or repeated tensor {key}")
            locations[key] = (path, base + start, size, spec["dtype"], shape)
            offset = end
        if base + offset != entry["size"]:
            raise ValueError(f"Inexact payload length for {path.name}")
    if locations.keys() != index["weight_map"].keys():
        raise ValueError("Shard inventory differs from the official index")
    return locations


class Checkpoint(ExitStack):
    """Read only requested rows/projections. No whole-checkpoint mapping or cache."""

    def __init__(self, locations, torch, device):
        super().__init__()
        self.files = {}
        self.locations = locations
        self.device = device
        self.dtypes = {"BF16": torch.bfloat16, "U8": torch.uint8, "F32": torch.float32}
        self.torch = torch
        self.fp4_table = None
        self.read_bytes = 0
        self.loaded = set()

    def __call__(self, name, first=0, stop=None):
        path, offset, size, code, shape = self.locations[name]
        if path not in self.files:
            self.files[path] = self.enter_context(path.open("rb", buffering=0))
        stream = self.files[path]
        width = size // shape[0]
        stop = shape[0] if stop is None else stop
        if not 0 <= first < stop <= shape[0]:
            raise ValueError(f"Bad row slice for {name}")
        stream.seek(offset + first * width)
        payload = bytearray(width * (stop - first))
        if stream.readinto(payload) != len(payload):
            raise OSError(f"Incomplete shard read for {name}")
        self.read_bytes += len(payload)
        self.loaded.add(name)
        raw = self.torch.frombuffer(payload, dtype=self.dtypes[code])
        return raw.reshape(stop - first, *shape[1:]).to(self.device)
