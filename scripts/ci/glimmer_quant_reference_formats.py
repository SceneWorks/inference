"""Tensor-neutral source identities and frozen comparisons for Glimmer quantized oracles."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "crates/llm/testdata/glimmer"
SCHEMA = ROOT / "crates/contracts/core-llm/src/glimmer"
MODES = {
    "int4": ("w4a8-q4kv", "w4a8-bf16kv", "w4a16-q4kv", "w4a16-bf16kv"),
    "nvfp4": ("mixed-bf16kv", "mixed-nvfp4kv"),
    "mlx_q8": ("native-bf16kv",),
    "candle_q8": ("w8a16-bf16kv",),
}
PAYLOAD = {"int4": 16019885056, "nvfp4": 17401086400, "mlx_q8": 40852170752,
           "candle_q8": 46594820096}
# The pinned NVFP4 index records whole shard file sizes, not just data
# extents (the other three index types record tensor payload sizes).
INDEX_TOTAL_SIZE = {**PAYLOAD, "nvfp4": 17401429896}
TENSOR_COUNT = {"int4": 2772, "nvfp4": 2778, "mlx_q8": 2664, "candle_q8": 1436}
WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "I8": 1, "U8": 1, "U32": 4}
OFFICIAL_FILE_INVENTORY = {
    "int4": "ef2bc1d653b68f97b581c0c5f5b9d66f14932535c9887a127393779172bdf4c7",
    "nvfp4": "132e97c01301a5b420c4c45342a85bba661281bc9c9f24d629a431a3bb9bc538",
}
SOURCE_SIDECARS = {"LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
                   "USAGE_POLICY.md": "d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af",
                   "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
                   "tokenizer_config.json": "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
                   "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
                   "processor_config.json": "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8",
                   "generation_config.json": "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9"}
Q8_RECIPES = {
    "candle": "Candle CPU Q8_0 v4. Pack only the decoder MLP gate and up projections in all 52 layers. "
    "Keep all attention and MLP down projections, the entire vision tower, "
    "untied token embedding and output head in BF16. "
    "Each packed row block of 32 values stores a little-endian FP16 scale "
    "followed by 32 signed bytes. Compute d=max(abs(x))/127 in FP32. Round x*(1/d) "
    "to nearest, ties away from zero. Use inverse zero for d=0.",
    "mlx": "MLX CPU affine Q8 v3. Retain the original BF16 attention output and MLP down projection "
    "weights in all 52 decoder layers. Pack every other v2 packed matrix on the same affine grid. "
    "Each row group of 32 uses FP32 intermediates. Set s=max((max-min)/255,1e-7). "
    "If abs(min)>abs(max), edge=min, else edge=max and negate s. For q=RNE(edge/s), "
    "if q is nonzero set s=edge/q and b=edge, else b=0. Store clamp(RNE((x-b)/s),0,255) "
    "low byte first in U32, four codes per word, then BF16 scales s and biases b. "
    "RNE rounds to nearest with ties to even.",
}
CALIBRATION = {"method": "same-stored-quantized-weights-primary-vs-shadow-v1",
               "max_abs_factor": 2, "rmse_factor": 2, "cosine_distance_factor": 4}
# The Q8 builds are derived from BF16, so additionally require a predeclared
# preservation target on these exact cases. QAD weights are independently
# optimized checkpoints; measure the same fidelity metrics but claim no
# BF16-equivalence gate for them.
Q8_FIDELITY = {"max_relative_rmse": 0.10, "max_cosine_distance": 0.005,
               "max_relative_abs": 0.20, "max_case_mean_kl_nats": 0.02,
               "max_case_mean_js_nats": 0.01, "max_case_mean_nll_increase_nats": 0.10}
TAP_LAYERS = (1, 13, 25, 37, 49)
M_ROWS = (1, 8, 9, 1025)
OPERATOR_WITNESSES = {
    "int4": ("fractional_q4", "vision_affine_q4", "vision_signed_q8", "per_token_int8", "global_q4kv"),
    "nvfp4": ("fp4_e2m1_e4m3", "static_w4a4", "mxfp8_e8m0", "global_nvfp4kv"),
    "mlx_q8": ("mlx_affine_q8",),
    "candle_q8": ("ggml_q8_0_w8a16",),
}


def operator_expected(build):
    """Immutable raw and exact small synthetic projection witnesses (no model execution)."""
    raw = {
        "fractional_q4": {"signed_fp16_scale": .25, "offset": -1.5,
                          "low_even_bytes": [16, 50, 84, 118, 152, 186, 220, 254],
                          "values": [(q - 1.5) * .25 for q in range(16)], "k": 256, "dot": 384.},
        "vision_affine_q4": {"signed_fp16_scale": .25, "min": -2.,
                             "low_even_bytes": [16, 50, 84, 118, 152, 186, 220, 254],
                             "values": [q * .25 - 2 for q in range(16)], "k": 32, "dot": -4.},
        "vision_signed_q8": {"signed_fp16_scale": .03125, "codes": [-127, -1, 0, 1, 127, 2, -2, 3],
                             "values": [x / 32 for x in [-127, -1, 0, 1, 127, 2, -2, 3]],
                             "k": 32, "dot": .375},
        "per_token_int8": {"input": [-127., -2.5, -1.5, -.5, 0., .5, 1.5, 2.5, 127.],
                           "codes": [-127, -2, -2, 0, 0, 0, 2, 2, 127], "stored_fp16_scale": 1.,
                           "minimum_input": [x * 2.**-24 for x in [-2.5, -.5, .5, 2.5]],
                           "minimum_codes": [-2, 0, 0, 2], "minimum_fp16_scale": 2.**-24},
        "global_q4kv": {"input": [-8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.] * 2,
                        "codes": list(range(16)) * 2, "stored_fp16_scale": 1., "stored_fp16_offset": -8.,
                        "constant_value": 2., "constant_fp16_scale": .13330078125, "constant_fp16_offset": 15.,
                        "constant_decoded_value": 1.99951171875, "zero_fp16_scale": 2.**-24},
        "fp4_e2m1_e4m3": {"codes": list(range(16)), "values": [0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1.,
                                                                 -1.5, -2., -3., -4., -6.],
                            "block_scale_codes": [56, 57, 126, 1], "block_scale_values": [1., 1.125, 448., .001953125],
                            "k": 32, "dot": 9.},
        "static_w4a4": {"input": [x * .5 for x in [-6., -5., -3.5, -2.5, -1.75, -1.25, -.75, -.25,
                                   0., .25, .75, 1.25, 1.75, 2.5, 3.5, 6.]],
                         "codes": [15, 14, 14, 12, 12, 10, 10, 8, 0, 0, 2, 2, 4, 4, 6, 7],
                         "block_scale_code": 56, "input_scale": .5, "weight_global_scale": .25,
                         "k": 32, "dot": -1., "saturated_input": 4096., "saturated_scale_code": 126,
                         "saturated_code": 7},
        "global_nvfp4kv": {"input": [0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.],
                            "codes": list(range(16)), "block_scale_code": 56, "input_scale": 1.},
        "mxfp8_e8m0": {"input": [448., -448., 224., -224., 1., 2., -1., 0.] * 4,
                       "scale_code": 127, "half_scale_code": 126, "weight_code": 56, "k": 32, "dot": 8.,
                       "raw_scale_codes": [0, 1, 127, 128, 254],
                       "raw_scale_values": [2.**-127, 2.**-126, 1., 2., 2.**127]},
        "mlx_affine_q8": {"codes": [0, 1, 127, 255], "word_le": 4286513408,
                          "stored_bf16_scale": .25, "stored_bf16_bias": -1.,
                          "values": [-1., -.75, 30.75, 62.75], "k": 64, "dot": 30.75},
        # The zero-code lane forces Q8_1 to round the sub-unit inputs.
        # Pre-rounding the decoded weights to BF16 would instead yield 15.875.
        "ggml_q8_0_w8a16": {"codes": [-127, -1, 0, 1, 127, 2, -2, 4], "stored_fp16_scale": 1025 / 4096,
                            "values": [q * (1025 / 4096) for q in [-127, -1, 0, 1, 127, 2, -2, 4]],
                            "input": [0., 0., 127., .125, .5] + [0.] * 27, "k": 32, "dot": 15.9375},
    }
    selected = []
    for name in OPERATOR_WITNESSES[build]:
        entry = dict(name=name, fixture=raw[name])
        if "dot" in raw[name]:
            # Rows are repeated in the synthetic fixture, so exact expected
            # f32le outputs are independent of the torch matmul implementation.
            cell = struct.pack("<f", raw[name]["dot"])
            entry["projections"] = [{"shape": [m, 16], "sha256": hashlib.sha256(cell * (m * 16)).hexdigest()}
                                    for m in M_ROWS]
        selected.append(entry)
    return selected


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def expand(tier):
    raw = json.loads((SCHEMA / f"{tier}.json").read_bytes())
    result = {}
    for name, value in raw.items():
        if "{}" in name:
            layers = 50 if name.startswith("model.vision_tower.layers.") else 52
            for layer in range(layers):
                result[name.format(layer)] = value
        else:
            result[name] = value
    return result


def mlx_v2_packed(name, shape):
    """The historical retention diagnostic compares v3 with this original scope."""
    vocabulary = name in {"model.language_model.embed_tokens.weight", "lm_head.weight"}
    return len(shape) == 2 and (vocabulary or name.startswith(("model.language_model.layers.", "model.vision_tower.layers.")))


def q8_packed(build, name, shape):
    layer = name.startswith("model.language_model.layers.")
    if build == "mlx_q8":
        retained = layer and name.endswith((".self_attn.o_proj.weight", ".mlp.down_proj.weight"))
        return mlx_v2_packed(name, shape) and not retained
    return len(shape) == 2 and layer and name.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight"))


def q8_precision(build):
    if build not in ("mlx_q8", "candle_q8"):
        raise ValueError("not a prepared Q8 format")
    records = {}
    for name, (dtype, shape) in expand("bf16").items():
        retained = not q8_packed(build, name, shape)
        if retained:
            parts = {name: [dtype, shape]}
        else:
            n, k = shape
            if dtype != "BF16" or not name.endswith(".weight") or k % 64:
                raise ValueError("unexpected BF16 source matrix")
            if build == "mlx_q8":
                stem = name.removesuffix(".weight")
                parts = {name: ["U32", [n, k // 4]], stem + ".scales": ["BF16", [n, k // 32]],
                         stem + ".biases": ["BF16", [n, k // 32]]}
            else:
                parts = {name: ["U8", [n, k // 32, 34]]}
        records[name] = dict(source=[dtype, shape], retained=retained, stored=parts)
    return records


def expected_headers(build):
    if build in ("int4", "nvfp4"):
        result = expand(build)
        geometry = json.loads((DATA / "geometry.json").read_bytes())["publisher"][build]
        lines = [f"{key}\t{dtype}\t{json.dumps(shape, separators=(',', ':'))}\n"
                 for key, (dtype, shape) in sorted(result.items())]
        if (hashlib.sha256("".join(lines).encode()).hexdigest() != geometry["name_dtype_shape_sha256"]
                or Counter(d for d, _ in result.values()) != geometry["dtype_counts"]):
            raise ValueError("QAD header geometry differs from independent publisher capture")
    elif build in ("mlx_q8", "candle_q8"):
        result = {key: info for source in q8_precision(build).values() for key, info in source["stored"].items()}
    else:
        raise ValueError("unsupported quantized build")
    size = sum(WIDTH[dtype] * math.prod(shape) for dtype, shape in result.values())
    if len(result) != TENSOR_COUNT[build] or size != PAYLOAD[build]:
        raise ValueError("quantized format census changed")
    return result


def pinned_model(build, manifest):
    if build not in MODES:
        raise ValueError("unknown quantized build")
    rows = [row for row in manifest["builds"] if row["build"] == build]
    if len(rows) != 1:
        raise ValueError(f"{build} requires exactly one immutable release manifest row")
    row, = rows
    files = row["files"]
    names = [f["path"] for f in files]
    if len(set(names)) != len(names) or any(
            not isinstance(f["path"], str) or not f["path"] or f["path"] in (".", "..")
            or any(c in f["path"] for c in "/\\:") or not re.fullmatch("[0-9a-f]{64}", f["sha256"])
            or type(f["size"]) is not int or f["size"] <= 0 for f in files):
        raise ValueError("invalid quantized manifest file inventory")
    if not re.fullmatch("[0-9a-f]{40}", row["revision"]):
        raise ValueError("unsealed quantized revision")
    shas = {f["path"]: f["sha256"] for f in files}
    if build in OFFICIAL_FILE_INVENTORY:
        geometry = json.loads((DATA / "geometry.json").read_bytes())["publisher"][build]
        if ((row["repository"], row["revision"]) != (geometry["repo"], geometry["revision"])
                or digest(files) != OFFICIAL_FILE_INVENTORY[build]):
            raise ValueError("QAD release differs from pinned publisher source")
        for name in ("config.json", "model.safetensors.index.json", "qat_quantization_spec.json",
                     "packed_quant_config.json" if build == "int4" else "hf_quant_config.json"):
            if shas.get(name) != geometry["sha256"][name]:
                raise ValueError(f"wrong QAD metadata: {name}")
    else:
        expected = "candle-q8-v4" if build == "candle_q8" else "mlx-q8-v3"
        if row["repository"] != f"SceneWorks/muse-glimmer-1.5-30b-{expected}":
            raise ValueError("foreign Q8 source")
        base, = [r for r in manifest["builds"] if r["build"] == "bf16"]
        shards = {f["path"] for f in base["files"] if f["path"].endswith(".safetensors")}
        required = shards | {"config.json", "model.safetensors.index.json", "PRECISION.json", "SOURCE_REVISION.json",
                             "LICENSE", "USAGE_POLICY.md", "chat_template.jinja", "tokenizer_config.json",
                             "tokenizer.json", "processor_config.json", "generation_config.json", "README.md"}
        if set(shas) != required:
            raise ValueError("incomplete or foreign prepared Q8 inventory")
    expected_headers(build)
    return dict(build=build, repo=row["repository"], revision=row["revision"], sha256=shas,
                file_sizes={f["path"]: f["size"] for f in files},
                tensor_count=TENSOR_COUNT[build], live_tensor_bytes=PAYLOAD[build])


def verify_q8_documents(build, precision, receipt, cfg, base, selected):
    """Both staged documents must agree with the independent frozen geometry and exact manifest rows."""
    backend = build.removesuffix("_q8")
    geometry = json.loads((DATA / "geometry.json").read_bytes())["publisher"]["bf16"]
    base_cfg = geometry["config"]
    quantization = {"bits": 8, "group_size": 32} if backend == "mlx" else {"bits": 8, "storage": "ggml"}
    expected = {**base_cfg, "quantization": quantization}
    if cfg != expected:
        raise ValueError("wrong prepared Q8 configuration")
    census = {"candle": (104, 1332, 13822328832, 15954297856), "mlx": (614, 822, 21372665856, 8403960832)}
    if (precision["backend"] != backend or precision["tensors"] != q8_precision(build)
            or (precision["packed"], precision["retained"], precision["packed_values"], precision["retained_values"])
            != census[backend]
            or precision["recipe"] != Q8_RECIPES[backend]):
        raise ValueError("wrong prepared Q8 precision declaration")
    prefix = "GLIMMER_Q8_RECIPE=mlx-q8-v3 " if backend == "mlx" else ""
    required = {"schema_version": 1, "source_repo": base["repo"], "source_revision": base["revision"],
                "source_config_sha256": base["sha256"]["config.json"],
                "source_index_sha256": base["sha256"]["model.safetensors.index.json"], "build": build,
                "backend": backend, "tier": "q8", "producer": "SceneWorks/inference",
                "command": f"{prefix}prepare_glimmer_{backend}_q8 <source> <output>", "recipe": precision["recipe"]}
    if any(receipt.get(key) != value for key, value in required.items()):
        raise ValueError("prepared Q8 receipt changed source, format or producer")
    if receipt["source_files"] != {**base["sha256"], **SOURCE_SIDECARS} or any(
            selected["sha256"].get(key) != val for key, val in SOURCE_SIDECARS.items()):
        raise ValueError("prepared Q8 receipt does not bind all BF16 source files")
    if (not re.fullmatch("[0-9a-f]{40}", receipt["producer_revision"])
            or not re.fullmatch("[0-9a-f]{40}", receipt["producer_tree"])
            or not re.fullmatch("[0-9a-f]{64}", receipt["cargo_lock_sha256"])
            or receipt["license"] != "Apache-2.0" or receipt["usage_policy"] != "USAGE_POLICY.md"):
        raise ValueError("unsealed Q8 conversion provenance")
    files = {f["path"]: f["sha256"] for f in receipt["files"]}
    sizes = {f["path"]: f["size"] for f in receipt["files"]}
    if len(files) != len(receipt["files"]) or files != {k: v for k, v in selected["sha256"].items()
                                                       if k != "SOURCE_REVISION.json"} or sizes != {
            k: v for k, v in selected["file_sizes"].items() if k != "SOURCE_REVISION.json"}:
        raise ValueError("Q8 converter output file identity differs from pinned release")
    return dict(producer_revision=receipt["producer_revision"], producer_tree=receipt["producer_tree"],
                cargo_lock_sha256=receipt["cargo_lock_sha256"],
                receipt_sha256=selected["sha256"]["SOURCE_REVISION.json"],
                precision_sha256=selected["sha256"]["PRECISION.json"])


def verify_q8_producer(identity, source, model):
    """Check the producer revision's tree and lock from immutable local Git objects."""
    keys = {"producer_revision", "producer_tree", "cargo_lock_sha256", "receipt_sha256", "precision_sha256"}
    if (not isinstance(identity, dict) or set(identity) != keys
            or any(not isinstance(identity[k], str) or not re.fullmatch("[0-9a-f]{40}", identity[k])
                   for k in ("producer_revision", "producer_tree"))
            or any(not isinstance(identity[k], str) or not re.fullmatch("[0-9a-f]{64}", identity[k])
                   for k in ("cargo_lock_sha256", "receipt_sha256", "precision_sha256"))
            or identity["receipt_sha256"] != model["sha256"]["SOURCE_REVISION.json"]
            or identity["precision_sha256"] != model["sha256"]["PRECISION.json"]):
        raise ValueError("invalid prepared Q8 producer identity")
    revision = identity["producer_revision"]
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, source], cwd=ROOT, check=True)
    tree = subprocess.check_output(["git", "rev-parse", f"{revision}^{{tree}}"], cwd=ROOT).decode().strip()
    lock = subprocess.check_output(["git", "show", f"{revision}:Cargo.lock"], cwd=ROOT)
    if tree != identity["producer_tree"] or hashlib.sha256(lock).hexdigest() != identity["cargo_lock_sha256"]:
        raise ValueError("Q8 converter tree or dependency lock mismatch")


def read_shard_header(path):
    """Read only the header; check its complete bounded contiguous payload geometry."""
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("short safetensors header length")
        length, = struct.unpack("<Q", raw)
        if not 0 < length <= 8 * 1024**2:
            raise ValueError("unbounded safetensors header")
        raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("short safetensors header")

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate safetensors header key")
        return result

    header = json.loads(raw, object_pairs_hook=unique)
    header.pop("__metadata__", None)
    extents = []
    result = {}
    for key, row in header.items():
        dtype, shape, offsets = row["dtype"], row["shape"], row["data_offsets"]
        if (set(row) != {"dtype", "shape", "data_offsets"} or dtype not in WIDTH
                or not isinstance(shape, list) or any(type(n) is not int or n <= 0 for n in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int or n < 0 for n in offsets)
                or offsets[1] - offsets[0] != math.prod(shape) * WIDTH[dtype]):
            raise ValueError(f"invalid safetensors geometry: {key}")
        extents.append(tuple(offsets))
        result[key] = [dtype, shape]
    end = 0
    for lo, hi in sorted(extents):
        if lo != end:
            raise ValueError("overlapping or incomplete safetensors payload")
        end = hi
    if path.stat().st_size != 8 + length + end:
        raise ValueError("safetensors payload length differs from header")
    return result


def check_headers(snapshot, model):
    expected = expected_headers(model["build"])
    index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())
    bindings = index["weight_map"]
    shards = {name for name in model["sha256"] if name.endswith(".safetensors")}
    if (set(bindings) != set(expected) or set(bindings.values()) != shards
            or index["metadata"]["total_size"] != INDEX_TOTAL_SIZE[model["build"]]):
        raise ValueError("quantized snapshot index differs from complete expected inventory")
    for shard in sorted(shards):
        if (snapshot / shard).stat().st_size != model["file_sizes"][shard]:
            raise ValueError(f"wrong pinned shard length: {shard}")
        recorded = read_shard_header(snapshot / shard)
        if recorded != {k: expected[k] for k, name in bindings.items() if name == shard}:
            raise ValueError(f"wrong source header or shard binding: {shard}")
    return bindings, shards
