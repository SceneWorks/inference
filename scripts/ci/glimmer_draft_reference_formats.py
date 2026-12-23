"""Frozen, tensor-neutral Glimmer DFlash2 reference inputs and source identities."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

from scripts.ci import glimmer_quant_reference_formats as quant
from scripts.ci import glimmer_reference as bf16

ROOT = quant.ROOT
DATA = quant.DATA / "draft"
CONFIG = quant.SCHEMA / "draft"
DRAFT_MANIFEST = "release/glimmer-draft-manifest.json"
TIER_ROWS = {
    "bf16": "e3a048260e230fa12ba4b9a1c7f3b8cf29d8f5d41420ab082599fa93bce8f43d",
    "int4": "ba22e2dd31bdc57ecac518a6c58bc5eb6ea3860ecab3fc10c5137a71f3d22f9a",
    "nvfp4": "8e6536813136257ef713817b0e25cb5841583ea57ad08ae770ec15d2c714038c",
}
PAYLOAD = {"bf16": 5544319488, "int4": 1750399488, "nvfp4": 1870207632}
COUNTS = {"bf16": 81, "int4": 153, "nvfp4": 153}
HIDDEN, VOCAB, WINDOW, BLOCK, TOPK, RANK, MASK = 6656, 202048, 2048, 16, 16, 256, 201818
TAPS = (1, 13, 25, 37, 49)
TARGET_MODES = {"bf16": ("native-bf16kv",), **quant.MODES}
PAIRINGS = {"bf16": ("mlx", "candle-cuda"), "int4": ("mlx", "candle-cuda"),
            "nvfp4": ("candle-cuda",), "mlx_q8": ("mlx",), "candle_q8": ("candle-cuda",)}
DRAFT_PAIRING = {"bf16": "bf16", "int4": "int4", "nvfp4": "nvfp4", "mlx_q8": "bf16", "candle_q8": "bf16"}
# Fixed before any real execution. Compare native vs primary, row-wise, using all three
# bounds. A small absolute denominator floor prevents tiny reference rows becoming singular.
# Codes are compared separately; the raw logits establish top-K cutoff ties.
LIMITS = {"raw_embeddings": {"relative_rmse": 0.025, "peak_relative_abs": 0.05, "cosine_distance": 0.001},
          "context": {"relative_rmse": 0.045, "peak_relative_abs": 0.10, "cosine_distance": 0.002},
          "layer": {"relative_rmse": 0.08, "peak_relative_abs": 0.15, "cosine_distance": 0.005},
          "output": {"relative_rmse": 0.08, "peak_relative_abs": 0.15, "cosine_distance": 0.005},
          "logits": {"relative_rmse": 0.08, "peak_relative_abs": 0.12, "cosine_distance": 0.005},
          "selector": {"relative_rmse": 0.10, "peak_relative_abs": 0.18, "cosine_distance": 0.008}}
DENOMINATOR_FLOOR = 2 ** -10
# The native actual score table operates in FP32 on already compared selector
# h and unary logits. Allow the FP32 error of 256 weighted codebook products.
# This bound is independent of the body-level BF16 tolerance.
SELECTOR_AXIS_LIMIT = {"absolute_floor": 2 ** -14, "sum_abs_relative": 2 ** -14}
# Only synthetic tap rows; actual raw target embeddings/head are always used. The
# formula is exact in BF16: integer values divided by 128. No target activation is claimed.
TAP_FORMULA = "((17*p + 31*layer + 13*f + (p*f)%97)%257 - 128)/128"
CASES = (
    dict(name="short", context_end=11, block_rows=16, proposal_depth=3, anchor=2391),
    dict(name="budget", context_end=37, block_rows=5, proposal_depth=4, anchor=51),
    dict(name="window", context_end=2060, block_rows=16, proposal_depth=15, anchor=200008),
)
PUBLISHER_SOURCES = {"vllm": "db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9",
                     "sglang": "fe4a794aaf700b3800eaa78a699262dc09740e81"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exact_pair(backend, build, mode, draft):
    if (build not in PAIRINGS or backend not in PAIRINGS[build]
            or mode not in TARGET_MODES[build] or draft != DRAFT_PAIRING[build]):
        raise ValueError("unsupported exact Glimmer target/backend/mode/draft pairing")


def expected_draft(tier):
    """Derive the complete physical checkpoint schema from the published dimensions."""
    if tier not in COUNTS:
        raise ValueError("unknown original Glimmer draft tier")
    result = {}
    def dense(name, *shape):
        result[name] = ["BF16", list(shape)]
    def matrix(name, n, k):
        if tier == "bf16":
            dense(name + ".weight", n, k)
        elif tier == "int4":
            result[name + ".weight_packed"] = ["U8", [n, k // 2]]
            for part in ("scale", "offset"):
                result[name + ".weight_" + part] = ["F16", [n, k // 256]]
        else:
            result[name + ".weight"] = ["U8", [n, k // 2]]
            result[name + ".weight_scale"] = ["F8_E4M3", [n, k // 16]]
            result[name + ".weight_scale_2"] = ["F32", []]
    matrix("fc", HIDDEN, HIDDEN * len(TAPS))
    dense("hidden_norm.weight", HIDDEN)
    dense("norm.weight", HIDDEN)
    dense("candidate_selector.hidden_projection.weight", RANK, HIDDEN)
    for direction in ("predecessor", "successor"):
        dense("candidate_selector." + direction + "_codebook", VOCAB, RANK)
    for index in range(5):
        p = f"layers.{index}."
        for part, n, k in [("q", 4096, HIDDEN), ("k", 1024, HIDDEN), ("v", 1024, HIDDEN), ("o", HIDDEN, 4096)]:
            matrix(p + "self_attn." + part + "_proj", n, k)
        for part, n, k in [("gate", 19968, HIDDEN), ("up", 19968, HIDDEN), ("down", HIDDEN, 19968)]:
            matrix(p + "mlp." + part + "_proj", n, k)
        for part in ("q", "k"):
            dense(p + "self_attn." + part + "_norm.weight", 128)
        for part in ("input_layernorm", "post_attention_layernorm"):
            dense(p + part + ".weight", HIDDEN)
        for part in ("attention_conv", "mlp_conv"):
            dense(p + part + ".base_kernel", 2, 2, HIDDEN)
            dense(p + part + ".kernel_projection.weight", 4 * HIDDEN // 16, HIDDEN)
    if len(result) != COUNTS[tier] or sum(math.prod(s) * quant.WIDTH[d] for d, s in result.values()) != PAYLOAD[tier]:
        raise ValueError("wrong draft tensor inventory geometry")
    return result


def pinned_draft(tier, manifest):
    row, = [r for r in manifest["drafts"] if r["tier"] == tier]
    if manifest["schema_version"] != 1 or sha(quant.canonical(row)) != TIER_ROWS[tier]:
        raise ValueError("original assistant requires its exact reviewed manifest row")
    files = row["files"] + row["license_and_usage_files"]
    model = dict(build="draft-" + tier, tier=tier, repo=row["repository"], revision=row["revision"],
                 sha256={f["path"]: f["sha256"] for f in files}, file_sizes={f["path"]: f["size"] for f in files},
                 header=row["safetensors_header"], tensor_count=COUNTS[tier], live_tensor_bytes=PAYLOAD[tier])
    config = (CONFIG / (tier + ".json")).read_bytes()
    if sha(config) != model["sha256"]["config.json"]:
        raise ValueError("draft config fixture differs from exact publisher")
    cfg = json.loads(config)
    keys = dict(hidden_size=HIDDEN, intermediate_size=19968, num_hidden_layers=5, num_target_layers=52,
                num_attention_heads=32, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-5,
                rope_parameters={"rope_theta": 500000., "rope_type": "default"}, vocab_size=VOCAB,
                is_causal=False, sliding_window=WINDOW, layer_types=["sliding_attention"] * 5, dtype="bfloat16")
    spec = dict(block_size=BLOCK, mask_token_id=MASK, target_layer_ids=list(TAPS), conv_kernel_size=2,
                conv_group_size=16, selector_rank=RANK, selector_top_k=TOPK)
    if any(cfg[k] != v for k, v in keys.items()) or cfg["dflash_config"] != spec:
        raise ValueError("draft config disagrees with independent geometry")
    expected = expected_draft(tier)
    raw = (DATA / f"{tier}.header.json").read_bytes().rstrip(b"\n")
    padded = raw.ljust(model["header"]["size"], b" ")
    if sha(padded) != model["header"]["sha256"]:
        raise ValueError("draft header fixture differs from exact publisher")
    header = json.loads(raw)
    header.pop("__metadata__", None)
    if {k: [v["dtype"], v["shape"]] for k, v in header.items()} != expected:
        raise ValueError("independent draft geometry differs from pinned header")
    if model["file_sizes"]["model.safetensors"] != PAYLOAD[tier] + len(padded) + 8:
        raise ValueError("pinned draft extent disagrees with geometry")
    if tier != "bf16":
        for suffix, member in (("index", "model.safetensors.index.json"), ("quant", "packed_quant_config.json" if tier == "int4" else "hf_quant_config.json")):
            if sha((DATA / f"{tier}.{suffix}.json").read_bytes()) != model["sha256"][member]:
                raise ValueError("draft metadata differs from publisher sidecar")
    return model


def target_model(build, manifest):
    if build != "bf16":
        return quant.pinned_model(build, manifest)
    row, = [r for r in manifest["builds"] if r["build"] == build]
    return dict(build=build, **bf16.pinned_build(manifest), file_sizes={r["path"]: r["size"] for r in row["files"]})


def check_draft_headers(snapshot, model):
    path = snapshot / "model.safetensors"
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if size != model["header"]["size"] or sha(stream.read(size)) != model["header"]["sha256"]:
            raise ValueError("wrong original published draft header")
    tier = model["tier"]
    expected = expected_draft(tier)
    if quant.read_shard_header(path) != expected:
        raise ValueError("wrong original draft geometry")
    if tier != "bf16":
        index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())
        if index["metadata"]["total_size"] != PAYLOAD[tier] or index["weight_map"] != {k: path.name for k in expected}:
            raise ValueError("wrong original draft index")
    return expected


def context_positions(case):
    start = max(0, case["context_end"] - (WINDOW - 1))
    end = case["context_end"]
    return [start, (start + end - 1) // 2, end - 1]


def matrix_shapes(case):
    t = case["block_rows"]
    n = t - 1
    result = {"raw_embeddings": [t, HIDDEN], "context_fc": [3, HIDDEN], "context_norm": [3, HIDDEN],
              "block_hidden": [n, HIDDEN], "raw_logits": [n, VOCAB], "selector_hidden": [n, RANK],
              "selector_scores": [n, TOPK * TOPK], "candidate_ids": [n, TOPK]}
    for layer in range(5):
        p = f"layer{layer}_"
        for part, shape in {"context_k_norm": [3, 1024], "context_k_rope": [3, 1024], "context_v": [3, 1024],
                            "attn_pre": [t, HIDDEN], "q_norm": [t, 4096], "q_rope": [t, 4096],
                            "k_norm": [t, 1024], "k_rope": [t, 1024], "attn_post": [t, HIDDEN],
                            "mlp_pre": [t, HIDDEN], "mlp_post": [t, HIDDEN], "residual": [t, HIDDEN]}.items():
            result[p + part] = shape
    return result


def limits_for(name):
    if name == "candidate_ids":
        return None
    if name == "raw_embeddings":
        return LIMITS["raw_embeddings"]
    if name.startswith("context_") or "_context_" in name:
        return LIMITS["context"]
    if name.startswith("layer"):
        return LIMITS["layer"]
    if name == "raw_logits":
        return LIMITS["logits"]
    if name.startswith("selector_"):
        return LIMITS["selector"]
    return LIMITS["output"]
