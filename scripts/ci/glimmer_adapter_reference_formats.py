"""Tensor-neutral, source-pinned Glimmer serving adapter identities."""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from scripts.ci import glimmer_quant_reference_formats as quant
from scripts.ci import glimmer_reference as bf16
from scripts.ci import glimmer_quant_reference_artifact as rows

DATA = quant.DATA
MODEL_FILES = bf16.MODEL_FILES
MODES = {"bf16": ("native-bf16kv",), **quant.MODES}
ORIGINS = {"bf16": "bf16", "mlx_q8": "bf16", "candle_q8": "bf16", "int4": "int4", "nvfp4": "nvfp4"}
PREFIX = "base_model.model."
LANGUAGE = "model.language_model.layers."
TARGETS = {
    "0.self_attn.q_proj": (1, 2), "0.self_attn.k_proj": (1, 2), "0.self_attn.gate_proj": (2, 2),
    "51.self_attn.v_proj": (1, 2), "51.self_attn.o_proj": (1, 2),
    "51.mlp.gate_proj": (1, 3), "51.mlp.up_proj": (1, 2), "51.mlp.down_proj": (1, 2),
}
TARGET_REGEX = (r"model\.language_model\.layers\."
                r"(?:0\.self_attn\.(?:q|k|gate)_proj|51\.self_attn\.(?:v|o)_proj|"
                r"51\.mlp\.(?:gate|up|down)_proj)")
FIXTURE_DIGESTS = {
    "bf16": "sha256:502883fbd922181f4c334a5e6fbb4c9993eea576f7ef16d3768ba0a36479ff57",
    "int4": "sha256:4b2224a4ef3c717236af9b644fe6024db7a19c2ae6037f2e79597f098536978c",
    "nvfp4": "sha256:18604f80e5049923efa9d105e52c73148006faac32185c4a9ab0d5f0773dd187",
}
FILES = ("adapter_config.json", "adapter_model.safetensors")
CALIBRATION = dict(quant.CALIBRATION, residual="fp32-two-gemm-single-base-dtype-rounding-v1",
                   fp32_unit_roundoff=2**-24, witness_rows=1, witness_case="short")
Q8_FIDELITY = dict(quant.Q8_FIDELITY)


def target_map():
    logical = quant.expand("bf16")
    result = {}
    for suffix, (rank, alpha) in TARGETS.items():
        name = LANGUAGE + suffix
        outputs, inputs = logical[name + ".weight"][1]
        result[name] = dict(in_features=inputs, out_features=outputs, rank=rank, alpha=alpha,
                            scale=alpha / math.sqrt(rank), a_key=PREFIX+name+".lora_A.weight",
                            b_key=PREFIX+name+".lora_B.weight")
    return result


def expected_header():
    factors = {}
    for slot in target_map().values():
        rank, inputs, outputs = slot["rank"], slot["in_features"], slot["out_features"]
        factors[slot["a_key"]] = ["F32", [rank, inputs]]
        factors[slot["b_key"]] = ["F32", [outputs, rank]]
    return factors


def adapter_digest(hashes):
    if set(hashes) != set(FILES):
        raise ValueError("wrong exact adapter file inventory")
    return "sha256:" + hashlib.sha256("".join(f"{name}={hashes[name]}\n" for name in FILES).encode()).hexdigest()


def model_for(build, manifest):
    if build == "bf16":
        model = bf16.pinned_build(manifest)
        row, = [row for row in manifest["builds"] if row["build"] == "bf16"]
        return dict(model, build=build, file_sizes={f["path"]: f["size"] for f in row["files"]},
                    tensor_count=1436, live_tensor_bytes=59_553_253_376)
    return quant.pinned_model(build, manifest)


def binding(build, origin, digest, manifest, fixture_root=None):
    if build not in ORIGINS or origin != ORIGINS[build]:
        raise ValueError("no qualified BF16-origin transfer to independently optimized QAD or foreign adapter origin")
    row, = [row for row in manifest["builds"] if row["build"] == origin]
    if digest != FIXTURE_DIGESTS[origin] or row.get("reference_adapter_digest") != digest:
        raise ValueError("unqualified exact Glimmer adapter digest")
    root = (DATA / "peft" if fixture_root is None else fixture_root) / origin
    if {p.name for p in root.iterdir()} != set(FILES) or any(not p.is_file() or p.is_symlink() for p in root.iterdir()):
        raise ValueError("unexpected adapter fixture inventory")
    hashes = {name: rows.file_digest(root / name) for name in FILES}
    if adapter_digest(hashes) != digest:
        raise ValueError("adapter fixture bytes differ from immutable digest")
    config = rows.read_json(root / FILES[0])
    expected = dict(base_model_name_or_path=row["repository"], revision=row["revision"], r=1, lora_alpha=2,
                    rank_pattern={r"self_attn\.gate_proj": 2}, alpha_pattern={r"mlp\.gate_proj": 3},
                    target_modules=TARGET_REGEX, peft_type="LORA", peft_version="0.22.0", task_type="CAUSAL_LM",
                    bias="none", lora_dropout=0.0, use_rslora=True, use_dora=False, use_qalora=False,
                    fan_in_fan_out=False, lora_bias=False, inference_mode=True)
    if any(config.get(key) != val for key, val in expected.items()):
        raise ValueError("adapter origin, target regex, rank or alpha differs from frozen PEFT contract")
    header = expected_header()
    if quant.read_shard_header(root / FILES[1]) != header:
        raise ValueError("adapter factor header differs from all eight logical target shapes")
    pairing = ("same-bf16-origin" if build == "bf16" else "bf16-origin-derived-q8" if build.endswith("_q8") else "exact-qad-origin-only")
    transfer = ("same-origin" if build == "bf16" else "reference-fidelity-required" if build.endswith("_q8") else "refused-unqualified-bf16-origin-to-distinct-qad")
    return dict(origin=origin, base_repo=row["repository"], base_revision=row["revision"], adapter_digest=digest,
                sha256=hashes, file_sizes={name:(root/name).stat().st_size for name in FILES},
                targets=target_map(), tensor_count=len(header), live_tensor_bytes=sum(4*math.prod(value[1]) for value in header.values()),
                pairing=pairing, bf16_origin_transfer=transfer)


def factor_payloads(path):
    """Read exactly the small validated F32 factors, never any model tensor."""
    header = expected_header()
    if quant.read_shard_header(path) != header:
        raise ValueError("wrong adapter header")
    with path.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        fields = json.loads(stream.read(length))
        output = {}
        for name, (_, shape) in header.items():
            start, end = fields[name]["data_offsets"]
            stream.seek(8 + length + start)
            data = array("f")
            data.frombytes(stream.read(end-start))
            if sys.byteorder != "little":
                data.byteswap()
            if len(data) != math.prod(shape) or not all(math.isfinite(value) for value in data) or not any(data):
                raise ValueError("empty, short or nonfinite adapter factor: " + name)
            output[name] = data
    return output


def witness_shapes():
    return {name: {"input": [1, shape["in_features"]], "base": [1, shape["out_features"]],
                   "residual": [1, shape["out_features"]], "adapted": [1, shape["out_features"]]}
            for name, shape in target_map().items()}
