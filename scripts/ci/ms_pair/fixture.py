"""Deterministic, depth-reduced Mochi paired denoiser fixtures.

The SVD-XT half of this pair retired with its providers in SW-F407; its frozen receipts stay in
`scripts/ci/video_tier1_*retained.json`. Mochi bytes (weight labels, inputs, probe overlay) are
unchanged so they still match the module and fixture digests those receipts recorded.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct

from scripts.ci.flux1_pair.fixture import SEED, sha, weight_blocks
from scripts.ci.wan_pair.fixture import _write_tensors

HERE = Path(__file__).resolve().parent
MOCHI = "SceneWorks/mochi-1-mlx", "90a87786d9b5b592c3b3c083e5fcdf130007b1de"
MOCHI_DIT = "bf16/transformer/model.safetensors"
CASES = {
    "mlx-mochi-masked-euler": "mochi",
    "cuda-mochi-masked-euler": "mochi",
}


def _retained(name):
    match = re.match(r"transformer_blocks\.(\d+)\.", name)
    if not match:
        return name
    if match[1] == "47":
        return name.replace("transformer_blocks.47.", "transformer_blocks.1.", 1)
    return name if match[1] == "0" else None


def read_headers(hub):
    """Reconstruct retained rows from upstream length prefixes and headers alone."""
    observed = {}
    for variant in sorted(set(CASES.values())):
        repo, revision = MOCHI
        snapshot = Path(hub) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        files = [MOCHI_DIT]
        geometry, digests = {}, {}
        for file in files:
            with (snapshot / file).open("rb") as handle:
                size, = struct.unpack("<Q", handle.read(8))
                if not 0 < size < 16 * 1024**2:
                    raise ValueError("invalid safetensors header length")
                raw = handle.read(size)
                if len(raw) != size:
                    raise ValueError("short source header")
            digests[file] = hashlib.sha256(raw).hexdigest()
            header = json.loads(raw)
            header.pop("__metadata__", None)
            rows = {}
            for name, meta in header.items():
                key = _retained(name)
                if key is None:
                    continue
                if key in rows:
                    raise ValueError(f"ambiguous retained key {key}")
                rows[key] = {k: meta[k] for k in ("dtype", "shape")}
            geometry[file.removeprefix("bf16/")] = rows
        observed[variant] = {"source": {"repo": repo, "snapshot": revision, "header_sha256": digests},
                             "geometry": geometry}
    return observed


def verify_source_headers(hub):
    if read_headers(hub) != json.loads((HERE / "headers.json").read_bytes()):
        raise ValueError("denoiser source headers differ from frozen rows")


def _float_tensor(shape, values):
    return "F32", shape, [struct.pack(f"<{math.prod(shape)}f", *values)]


def _inputs(variant):
    rng = random.Random(SEED)
    def normal(n):
        return [rng.gauss(0, 1) for _ in range(n)]

    def context_blocks():
        for _ in range(2 * 256):
            yield struct.pack("<4096f", *normal(4096))
    if variant != "mochi":
        raise ValueError("unregistered video paired fixture variant")
    shape = [1, 12, 2, 4, 6]
    # Paired rows have different context and real-token positions; padded
    # embeddings stay nonzero so ignoring a mask changes the predictions.
    return {"noise": _float_tensor(shape, normal(math.prod(shape))),
            "context": ("F32", [2, 256, 4096], context_blocks()),
            "mask": _float_tensor([2, 256], [float(i < n) for n in (13, 37) for i in range(256)])}


def _header(variant):
    return json.loads((HERE / "headers.json").read_bytes())[variant]


def make_fixture(root, case):
    root = Path(root)
    variant = CASES[case]
    for file, rows in _header(variant)["geometry"].items():
        # The "mochi-svd/" weight label predates the SVD retirement; it seeds the frozen Mochi
        # fixture bytes that the retained receipts recorded, so it must not change.
        tensors = {key: (m["dtype"], m["shape"], weight_blocks(f"mochi-svd/{key}", m["shape"], m["dtype"]))
                   for key, m in sorted(rows.items())}
        _write_tensors(root / file, tensors)
    _write_tensors(root / "inputs.safetensors", _inputs(variant))


def fixture_identity(root, case):
    root = Path(root)
    variant = CASES[case]
    header = _header(variant)
    files = sorted([*header["geometry"], "inputs.safetensors"])
    observed = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.safetensors"))
    if files != observed:
        raise ValueError("unexpected fixture tensor files")
    return {"fixture_schema": 1, "variant": variant, "seed": SEED, "depth": 2,
            "source": header["source"], "files": {name: sha(root / name) for name in files}}


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def case_spec(case):
    if CASES[case] != "mochi":
        raise ValueError("unregistered video paired case")
    shape = [1, 12, 2, 4, 6]
    # Invert after float32 rounding, matching the public Mochi schedule.
    sigmas = [_f32(1 - _f32(v)) for v in [1, 0.9875, 0.975, 0.725]] + [1.0]
    settings = {"sampler": "flow_euler", "shift": 1.0, "guidance": 4.5, "frames": 7,
                "denoiser_dtype": "BF16", "heads": 24, "model_width": 3072, "depth": 2,
                "context_shape": [2, 256, 4096], "mask_tokens": [13, 37]}
    settings.update(seed=SEED, steps=4, latent_shape=shape, sigma_bits=[_bits(x) for x in sigmas])
    trace = [{"event": "step", "current": i + 1, "total": 4} for i in range(4)]
    return {"tensor_shape": shape, "outer_steps": 4, "trace": trace, "settings": settings}


def overlay_source(head, backend, model, arm, tracked):
    """Read complete probe source from the verified candidate's Git objects for either revision."""
    if backend not in ("mlx", "candle-cuda") or model != "mochi" or arm not in ("base", "head"):
        raise ValueError("unregistered video paired probe")
    prefix = "mlx" if backend == "mlx" else "cuda"
    def read(name):
        return tracked(head, "scripts/ci/ms_pair/" + name)
    probe = read(f"{prefix}_{model}_probe.rs.in")
    shared = tracked(head, "scripts/ci/wan_pair/common.rs.in") + b"\n" + read(f"{prefix}_common.rs.in")
    if backend == "candle-cuda":
        shared += b"\n" + tracked(head, "scripts/ci/wan_pair/cuda_pool.rs.in")
    shared += b"\n" + read(f"{model}_settings.rs.in")
    return shared + b"\n" + probe
