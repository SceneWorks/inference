# SPDX-License-Identifier: Apache-2.0
"""Guarded equation reference over the actual stored quantized Glimmer tensors.

Only the manual quant-reference Windows job runs this child. It reuses the
independent BF16 architecture equations; no native runtime or vLLM kernel runs.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

from scripts.ci import glimmer_quant_reference_formats as fmt
from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci.glimmer_quant_reference import policy_for
from scripts.ci import glimmer_reference_artifact as bf16_artifact
from scripts.ci.glimmer_reference_model import (
    Reference, DEVICE, TILE, rms, frequencies, neox, causal_attention, write,
)
import hashlib

ROW_TILE = 1024
EMBED_TILE = 256
MIN_SCALE = 2.0 ** -24


def unpack4(raw):
    return torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2)


def e2m1(codes):
    c = codes.to(torch.int32)
    exp, mantissa = (c >> 1) & 3, (c & 1).float()
    magnitude = torch.where(exp == 0, mantissa * .5, torch.ldexp(1 + mantissa * .5, exp - 1))
    return torch.where((c & 8) != 0, -magnitude, magnitude)


def e4m3(codes):
    c = codes.to(torch.int32)
    exp, mantissa = (c >> 3) & 15, (c & 7).float()
    magnitude = torch.where(exp == 0, mantissa / 512, torch.ldexp(1 + mantissa / 8, exp - 7))
    return torch.where((c & 128) != 0, -magnitude, magnitude)


def e4m3_codes(value):
    # FP8 finite saturation and RTNE, preserving signed zero.
    return value.clamp(-448., 448.).to(torch.float8_e4m3fn).view(torch.uint8)


def e8m0_scale(code):
    # Raw code 0 denotes 2^-127, represent it by IEEE FP32 bits rather
    # than an exp2 call that may flush this one subnormal scale to zero.
    bits = code.to(torch.int32) << 23
    return torch.where(code != 0, bits, 1 << 22).view(torch.float32)


def e2m1_codes(value):
    a = value.abs()
    result = torch.full_like(a, 7, dtype=torch.uint8)
    # Alternating inclusive/exclusive midpoints implement the E2M1 even tie.
    for midpoint, inclusive, code in [(5., True, 6), (3.5, False, 5), (2.5, True, 4),
                                      (1.75, False, 3), (1.25, True, 2), (.75, False, 1), (.25, True, 0)]:
        result = torch.where(a <= midpoint if inclusive else a < midpoint, code, result)
    return result | (torch.signbit(value).to(torch.uint8) << 3)


def round_away(value):
    magnitude = value.abs()
    truncated = magnitude.floor()
    return torch.sign(value) * (truncated + ((magnitude - truncated) >= .5).float())


def per_token_int8(x):
    xf = x.float()
    scales = (xf.abs().amax(-1, keepdim=True) / 127).clamp_min(MIN_SCALE).half()
    codes = torch.round(xf / scales.float()).clamp(-127, 127).to(torch.int8)
    return codes, scales


def fractional_quant(x, group):
    rows = x.float().reshape(-1, group)
    low, high = rows.amin(-1, keepdim=True), rows.amax(-1, keepdim=True)
    span = high - low
    scale = (torch.where(span > 0, span, high.abs()) / 15).clamp_min(MIN_SCALE).half()
    offset = (low / scale.float()).half()
    q = torch.round(rows / scale.float() - offset.float()).clamp(0, 15).to(torch.uint8)
    return q, scale, offset


def fractional_cache(x):
    q, scale, offset = fractional_quant(x, 32)
    return ((q.float() + offset.float()) * scale.float()).reshape(x.shape).to(x.dtype)


def nvfp4_input(x, input_scale):
    rows = x.float().reshape(-1, 16)
    inv = np.float32(1. / input_scale).item()
    # Same order as pinned vLLM nvfp4_utils.cuh: static inverse global,
    # local E4M3 scale, then E2M1 quantization. Hardware rcp.approx.ftz
    # may differ near exact midpoint boundaries from this FP32 equation.
    sf = rows.abs().amax(-1, keepdim=True) * np.float32(1. / 6).item() * inv
    sf_codes = e4m3_codes(sf)
    local = e4m3(sf_codes)
    factor = torch.where(local != 0, (local * np.float32(1. / inv).item()).reciprocal(), 0.)
    return e2m1_codes(rows * factor), sf_codes


def nvfp4_local(x, input_scale):
    q, sf = nvfp4_input(x, input_scale)
    return (e2m1(q) * e4m3(sf)).reshape(x.shape)


def mxfp8_input(x):
    rows = x.float().reshape(-1, 32)
    amax = rows.abs().amax(-1, keepdim=True)
    exponent = (torch.ceil(torch.log2(amax / 448.)) + 127).clamp(0, 254).to(torch.int32)
    scaled = torch.ldexp(rows, 127 - exponent)
    return e4m3_codes(scaled), exponent.to(torch.uint8)


def mxfp8_dequant(x):
    codes, scale = mxfp8_input(x)
    return torch.ldexp(e4m3(codes), scale.to(torch.int32) - 127).reshape(x.shape)


def q8_1_input(x):
    rows = x.float().reshape(-1, 32)
    amax = rows.abs().amax(-1, keepdim=True)
    scale = amax / 127
    # CUDA quantize_q8_1 uses the unrounded FP32 d for codes, then stores
    # d as FP16 for the integer-dot epilogue (different from INT4's recipe).
    q = torch.where(amax > 0, round_away(rows / scale), 0.).clamp(-127, 127).to(torch.int8)
    return q, scale.half()


def q8_1_dequant(x):
    codes, scales = q8_1_input(x)
    return (codes.float() * scales.float()).reshape(x.shape)


def checked_tensor(name, tensor, dtype, shape, build):
    actual = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
              "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8, "I8": torch.int8,
              "U32": torch.uint32}[dtype]
    if tensor.dtype != actual or list(tensor.shape) != shape:
        raise ValueError(f"unexpected safetensors tensor: {name}")
    # Keep compressed arrays raw; avoid allocating an expanded model and never
    # convert a code to another precision during staging.
    if dtype in ("F8_E4M3", "U32"):
        tensor = tensor.view(torch.uint8)
    if build == "int4" and dtype == "I8" and bool((tensor == -128).any()):
        raise ValueError(f"invalid symmetric Q8 code: {name}")
    if dtype in ("BF16", "F16", "F32") and not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"nonfinite source scale/offset: {name}")
    if build == "int4" and name.endswith(".weight_scale") and bool((tensor <= 0).any()):
        raise ValueError(f"invalid fractional/vision scale: {name}")
    if build == "nvfp4" and dtype == "F8_E4M3":
        if name.endswith(".weight_scale"):
            if bool((tensor > 126).any()) or (not name.startswith("model.vision_tower.")
                                              and bool((tensor == 0).any())):
                raise ValueError(f"invalid NVFP4 scale: {name}")
        elif bool(((tensor & 127) == 127).any()):
            raise ValueError(f"invalid MXFP8 code: {name}")
    if build == "nvfp4" and name.endswith(".weight_scale_inv") and bool((tensor == 255).any()):
        raise ValueError(f"invalid E8M0 scale: {name}")
    if build == "mlx_q8" and name.endswith(".scales") and bool((tensor == 0).any()):
        raise ValueError(f"zero MLX affine scale: {name}")
    if build == "candle_q8" and dtype == "U8" and len(shape) == 3:
        for start in range(0, shape[0], ROW_TILE):
            raw = tensor[start:start + ROW_TILE]
            scale = raw[..., :2].contiguous().view(torch.float16)
            q = raw[..., 2:].contiguous().view(torch.int8)
            if bool((q == -128).any()) or not bool((scale.isfinite() & (scale >= 0)).all()):
                raise ValueError(f"invalid Q8_0 row data: {name}")
    return tensor


def checkpoint(snapshot, model, base, source_sha):
    build = model["build"]
    cfg = json.loads((snapshot / "config.json").read_bytes())
    producer = None
    if build in ("mlx_q8", "candle_q8"):
        producer = fmt.verify_q8_documents(build, json.loads((snapshot / "PRECISION.json").read_bytes()),
                                           json.loads((snapshot / "SOURCE_REVISION.json").read_bytes()), cfg, base, model)
        fmt.verify_q8_producer(producer, source_sha, model)
    elif cfg != json.loads((fmt.DATA / "geometry.json").read_bytes())["publisher"][build]["config"]:
        raise ValueError("wrong exact publisher configuration")
    bindings, shards = fmt.check_headers(snapshot, model)
    expected = fmt.expected_headers(build)
    weights, scalars, scalar_bits = {}, {}, {}
    for shard in sorted(shards):
        with safe_open(snapshot / shard, framework="pt", device="cpu", backend="pread") as source:
            for name in source.keys():
                if name in weights or bindings.get(name) != shard:
                    raise ValueError(f"wrong tensor placement: {name}")
                tensor = checked_tensor(name, source.get_tensor(name), *expected[name], build)
                if build == "nvfp4" and expected[name][0] == "F32":
                    bits = tensor.reshape(1).view(torch.uint8).numpy().tobytes()
                    value, = struct.unpack("<f", bits)
                    if not 0 < value < math.inf or not np.finfo(np.float32).tiny <= 1 / value <= np.finfo(np.float32).max:
                        raise ValueError(f"invalid NVFP4 multiplier: {name}")
                    scalar_bits[name], scalars[name] = bits.hex(), value
                weights[name] = tensor.to(DEVICE, non_blocking=False)
                del tensor
    if set(weights) != set(expected):
        raise ValueError("incomplete quantized checkpoint")
    if build == "nvfp4":
        if len(scalars) != 624:
            raise ValueError("incomplete NVFP4 scalar inventory")
        for layer in range(52):
            prefix = f"model.language_model.layers.{layer}"
            for module, parts, suffix in [("self_attn", "q k v gate".split(), "weight_scale_2"),
                                          ("mlp", ["gate", "up"], "weight_scale_2"),
                                          ("mlp", ["gate", "up"], "input_scale")]:
                if len({scalar_bits[f"{prefix}.{module}.{part}_proj.{suffix}"] for part in parts}) != 1:
                    raise ValueError(f"inconsistent fused scale: {prefix}.{module}")
    return cfg, weights, scalars, scalar_bits, producer


class QuantReference(Reference):
    def __init__(self, cfg, weights, dtype, build, mode, scalars):
        super().__init__(cfg, weights, dtype)
        self.build, self.mode, self.scalars = build, mode, scalars
        self.formats = cfg.get("quantization_config", {}).get("quantized_layers", {})
        self.dense = fmt.expand("bf16")

    def matrix(self, name, rows):
        """Select and decode only a bounded row tile of one source matrix."""
        get = lambda suffix: self.weight(f"{name}.{suffix}")[rows]
        n, k = self.dense[name + ".weight"][1]
        build = self.build
        if build == "int4" and name + ".weight_scale" in self.weights:
            scale = get("weight_scale").float().unsqueeze(-1)
            if name + ".weight_offset" in self.weights:
                q = unpack4(get("weight_packed")).float().reshape(-1, k // 256, 256)
                w = (q + get("weight_offset").float().unsqueeze(-1)) * scale
            elif name + ".weight_min" in self.weights:
                q = unpack4(get("weight_packed")).float().reshape(-1, k // 32, 32)
                w = q * scale + get("weight_min").float().unsqueeze(-1)
            else:
                w = get("weight").float().reshape(-1, k // 32, 32) * scale
            # Publisher INT4 exact trained/vision values are BF16 after dequant.
            return w.reshape(-1, k).bfloat16().float()
        if build == "nvfp4" and name in self.formats:
            algo = self.formats[name]["quant_algo"]
            if algo == "MXFP8":
                q = e4m3(get("weight")).reshape(-1, k // 32, 32)
                exponent = get("weight_scale_inv").to(torch.int32).unsqueeze(-1) - 127
                return torch.ldexp(q, exponent).reshape(-1, k)
            # Keep global out of the local decoded matrix: applied after
            # accumulation as in the NVFP4 MMA/Marlin equation.
            q = e2m1(unpack4(get("weight"))).reshape(-1, k // 16, 16)
            return (q * e4m3(get("weight_scale")).unsqueeze(-1)).reshape(-1, k)
        if build == "mlx_q8" and name + ".scales" in self.weights:
            q = get("weight").float().reshape(-1, k // 32, 32)
            return (q * get("scales").float().unsqueeze(-1) + get("biases").float().unsqueeze(-1)).reshape(-1, k)
        if build == "candle_q8" and self.weights[name + ".weight"].dtype == torch.uint8:
            raw = get("weight").contiguous()
            scale = raw[..., :2].contiguous().view(torch.float16).float()
            q = raw[..., 2:].contiguous().view(torch.int8).float()
            return (q * scale).reshape(-1, k)
        return get("weight").float()

    def global_scale(self, name):
        key = name + ".weight_scale_2"
        self.used.add(key)
        return self.scalars[key]

    def linear(self, value, name, bias=False):
        n, k = self.dense[name + ".weight"][1]
        flat = value.reshape(-1, k).float()
        if not bool(flat.isfinite().all().item()):
            raise ValueError(f"nonfinite input to quantized equation: {name}")
        # Dense retained operands use the exact existing architecture's
        # primary/shadow epilogue. All other branches consume stored planes.
        stored = self.weights.get(name + ".weight")
        if stored is not None and stored.dtype == torch.bfloat16:
            return super().linear(value, name, bias)
        factor = None
        bias_value = self.weight(name + ".bias").float() if bias else None
        if self.build == "int4" and name + ".weight_offset" in self.weights and self.mode.startswith("w4a8-"):
            codes, scale = per_token_int8(flat)
            factor, flat = scale.float(), codes.float()
        elif self.build == "nvfp4":
            algo = self.formats[name]["quant_algo"]
            if algo == "NVFP4":
                key = name + ".input_scale"
                self.used.add(key)
                input_scale = self.scalars[key]
                flat = nvfp4_local(flat, input_scale)
                factor = self.global_scale(name) * input_scale
            elif algo == "W4A16_NVFP4":
                factor = self.global_scale(name)
            else:
                flat = mxfp8_dequant(flat)
        elif self.build == "candle_q8":
            flat = q8_1_dequant(flat)
        shape = (*value.shape[:-1], n)
        output = torch.empty((flat.shape[0], n), device=DEVICE, dtype=self.dtype)
        for first in range(0, n, ROW_TILE):
            stop = min(n, first + ROW_TILE)
            selected = slice(first, stop)
            decoded = self.matrix(name, selected)
            y = F.linear(flat, decoded)
            if factor is not None:
                y = y * factor
            if bias_value is not None:
                # INT4 vision and BF16-origin Q8 use one rounding after bias.
                # Pinned vLLM NVFP4 Marlin/FlashInfer mixed vision rounds the
                # projection before adding the BF16 checkpoint bias.
                if self.build == "nvfp4":
                    y = y.to(self.dtype)
                    b = bias_value[selected].to(self.dtype)
                else:
                    b = bias_value[selected]
                y = y + b
            output[:, selected] = y.to(self.dtype)
        return output.reshape(shape)

    def embedding(self, tokens):
        name = "model.language_model.embed_tokens"
        _, k = self.dense[name + ".weight"][1]
        out = torch.empty((tokens.numel(), k), dtype=self.dtype, device=DEVICE)
        for first in range(0, tokens.numel(), EMBED_TILE):
            stop = min(tokens.numel(), first + EMBED_TILE)
            rows = tokens[first:stop]
            if self.build == "nvfp4":
                # Pinned vLLM NVFP4 embedding gather multiplies the block
                # scale by the global before the E2M1 code, unlike GEMM's
                # global post-accumulation epilogue.
                codes = self.weight(name + ".weight")[rows]
                scales = self.weight(name + ".weight_scale")[rows]
                q = e2m1(unpack4(codes)).reshape(-1, k // 16, 16)
                values = (q * (e4m3(scales) * self.global_scale(name)).unsqueeze(-1)).reshape(-1, k)
            else:
                values = self.matrix(name, rows)
            out[first:stop] = values.to(self.dtype)
        return out

    def decoder_layer(self, x, layer, positions, theta, window):
        cfg = self.text
        eps, post = cfg["rms_norm_eps"], cfg["post_norm_eps"]
        dim = cfg["head_dim"]
        attention = layer + "self_attn."
        y = rms(x, eps, self.weight(layer + "input_layernorm.weight"), 1)
        q, k, v = [self.linear(y, attention + p + "_proj").view(len(x), -1, dim) for p in "qkv"]
        q = rms(q, eps) * cfg["qk_scale_factor"]
        k = rms(k, eps)
        if window is None:
            if self.mode.endswith("-q4kv"):
                k, v = fractional_cache(k), fractional_cache(v)
            elif self.mode == "mixed-nvfp4kv":
                k, v = (nvfp4_local(t, 1.).to(t.dtype) for t in (k, v))
        if theta:
            angles = frequencies(positions, dim, theta)
            q, k = neox(q, angles), neox(k, angles)
        result = causal_attention(q, k, v, positions, window)
        result *= self.linear(y, attention + "gate_proj").sigmoid()
        result = self.linear(result, attention + "o_proj")
        x = x + rms(result, post, self.weight(layer + "post_attention_layernorm.weight"), 1)
        del q, k, v, result
        y = rms(x, eps, self.weight(layer + "pre_feedforward_layernorm.weight"), 1)
        gate = F.silu(self.linear(y, layer + "mlp.gate_proj"), inplace=True)
        gate *= self.linear(y, layer + "mlp.up_proj")
        y = self.linear(gate, layer + "mlp.down_proj")
        return x + rms(y, post, self.weight(layer + "post_feedforward_layernorm.weight"), 1)

    def forward(self, case):
        cfg = self.text
        language = "model.language_model."
        tokens = torch.tensor(case["input_ids"] + case["forced_ids"], device=DEVICE)
        positions = torch.tensor(case["position_ids"], device=DEVICE)
        x = rms(self.embedding(tokens), cfg["rms_norm_eps"])
        rows = {}
        if case["media"]:
            item, = case["media"]
            projection = self.project(item)
            indices = [idx for start, stop in item["token_ranges"] for idx in range(start, stop)]
            x[indices] = projection
            rows["projection"] = projection
        for index, kind in enumerate(cfg["layer_types"]):
            window = cfg["sliding_window"] if kind == "sliding_attention" else None
            x = self.decoder_layer(x, language + f"layers.{index}.", positions,
                                   cfg["layer_rope_theta"][index], window)
            # Exact target tap output convention (SGLang fe4a794a adds one
            # to the model's zero-based layer indices when collecting).
            # Keep only the same selected predictor rows, never all states.
            if index in fmt.TAP_LAYERS:
                rows[f"tap{index}"] = x[len(case["input_ids"])-1:].clone()
        x = rms(x[len(case["input_ids"])-1:], cfg["rms_norm_eps"], self.weight(language + "norm.weight"))
        logits = self.linear(x, "lm_head").float() * cfg["output_multiplier"]
        cap = cfg["final_logit_softcapping"]
        rows["logits"] = cap * (logits / cap).tanh()
        for key, value in rows.items():
            if value.device != DEVICE or not bool(torch.isfinite(value).all().item()):
                raise ValueError(f"invalid {key} on {value.device}")
        return {k: v.float().cpu().numpy().astype("<f4", copy=False) for k, v in rows.items()}


def operator_witnesses(build):
    """Execute the small raw-format equation witnesses on the guarded device."""
    results = []
    for witness in fmt.operator_expected(build):
        name, f = witness["name"], witness["fixture"]
        def tensor(v, dtype=torch.float32):
            return torch.tensor(v, device=DEVICE, dtype=dtype)

        def same(actual, expected):
            if actual.device != DEVICE or actual.flatten().cpu().tolist() != expected:
                raise ValueError(f"independent operator equation mismatch: {name}")

        w = x = None
        alpha = 1.
        if name in ("fractional_q4", "vision_affine_q4"):
            q = unpack4(tensor(f["low_even_bytes"], torch.uint8)).float()
            if name == "fractional_q4":
                w = (q + f["offset"]) * f["signed_fp16_scale"]
            else:
                w = q * f["signed_fp16_scale"] + f["min"]
            same(w, f["values"])
            w = w.repeat(f["k"] // w.numel())
            x = torch.ones_like(w)
        elif name == "vision_signed_q8":
            w = tensor(f["codes"], torch.int8).float() * f["signed_fp16_scale"]
            same(w, f["values"])
            w = w.repeat(f["k"] // w.numel())
            x = torch.ones_like(w)
        elif name == "per_token_int8":
            q, scale = per_token_int8(tensor(f["input"])[None])
            same(q, f["codes"])
            same(scale, [f["stored_fp16_scale"]])
            q, scale = per_token_int8(tensor(f["minimum_input"])[None])
            same(q, f["minimum_codes"])
            same(scale, [f["minimum_fp16_scale"]])
            q, scale = per_token_int8(tensor([0.] * 4)[None])
            same(q, [0] * 4)
            same(scale, [f["minimum_fp16_scale"]])
        elif name == "global_q4kv":
            q, scale, offset = fractional_quant(tensor(f["input"]), 32)
            same(q, f["codes"])
            same(scale, [f["stored_fp16_scale"]])
            same(offset, [f["stored_fp16_offset"]])
            same(fractional_cache(tensor(f["input"])), f["input"])
            const = tensor([f["constant_value"]] * 32)
            q, scale, offset = fractional_quant(const, 32)
            same(q, [0] * 32)
            same(scale, [f["constant_fp16_scale"]])
            same(offset, [f["constant_fp16_offset"]])
            same(fractional_cache(const), [f["constant_decoded_value"]] * 32)
            q, scale, offset = fractional_quant(tensor([0.] * 32), 32)
            same(q, [0] * 32)
            same(scale, [f["zero_fp16_scale"]])
            same(offset, [0.])
        elif name == "fp4_e2m1_e4m3":
            w = e2m1(tensor(f["codes"], torch.uint8))
            same(w, f["values"])
            same(e4m3(tensor(f["block_scale_codes"], torch.uint8)), f["block_scale_values"])
            w = w.repeat(2)
            x = tensor([1.] * 8 + [0.] * 8).repeat(2)
            alpha = .25
        elif name in ("static_w4a4", "global_nvfp4kv"):
            raw = tensor(f["input"])
            q, scale = nvfp4_input(raw, f["input_scale"])
            same(q, f["codes"])
            same(scale, [f["block_scale_code"]])
            if name == "static_w4a4":
                x = nvfp4_local(raw, f["input_scale"]).repeat(2)
                w = torch.ones_like(x)
                alpha = f["input_scale"] * f["weight_global_scale"]
                q, scale = nvfp4_input(tensor([0.] * 16), f["input_scale"])
                same(q, [0] * 16)
                same(scale, [0])
                q, scale = nvfp4_input(tensor([f["saturated_input"]] * 16), f["input_scale"])
                same(q, [f["saturated_code"]] * 16)
                same(scale, [f["saturated_scale_code"]])
        elif name == "mxfp8_e8m0":
            raw = tensor(f["input"])
            _, scale = mxfp8_input(raw)
            _, half = mxfp8_input(raw / 2)
            same(scale, [f["scale_code"]])
            same(half, [f["half_scale_code"]])
            same(e8m0_scale(tensor(f["raw_scale_codes"], torch.uint8)), f["raw_scale_values"])
            x = mxfp8_dequant(raw)
            w = torch.ldexp(e4m3(tensor([f["weight_code"]], torch.uint8)),
                            tensor([f["scale_code"] - 127], torch.int32)).repeat(32)
        elif name == "mlx_affine_q8":
            word = tensor([f["word_le"]], torch.int64)
            q = torch.stack([(word >> i) & 255 for i in (0, 8, 16, 24)], -1).float().flatten()
            same(q, f["codes"])
            w = q * f["stored_bf16_scale"] + f["stored_bf16_bias"]
            same(w, f["values"])
            w = w.repeat(16)
            x = torch.zeros_like(w)
            x[2] = 1.
        elif name == "ggml_q8_0":
            w = tensor(f["codes"], torch.int8).float() * f["stored_fp16_scale"]
            same(w, f["values"])
            w = w.repeat(4)
            x = q8_1_dequant(tensor([127.] * 8 + [0.] * 24))
        elif name == "ggml_q8_1_activation":
            q, scale = q8_1_input(tensor(f["input"]))
            same(q, f["codes"])
            same(scale, [f["stored_fp16_scale"]])
        else:
            raise ValueError(f"unimplemented format witness {name}")
        observed = dict(name=name, fixture=f)
        if "projections" in witness:
            if x is None or w is None or x.numel() != f["k"] or w.numel() != f["k"]:
                raise ValueError(f"incomplete projection witness {name}")
            observed["projections"] = []
            for m in fmt.M_ROWS:
                y = (F.linear(x[None].expand(m, -1).contiguous(), w[None].expand(16, -1).contiguous())
                     * alpha).bfloat16().float()
                if y.device != DEVICE or y.shape != (m, 16) or not bool(y.isfinite().all().item()):
                    raise ValueError(f"invalid projection witness {name}")
                digest = hashlib.sha256(y.cpu().numpy().astype("<f4", copy=False).tobytes()).hexdigest()
                observed["projections"].append(dict(shape=[m, 16], sha256=digest))
        if observed != witness:
            raise ValueError(f"operator projection differs from frozen equation witness {name}")
        results.append(observed)
    return results


@torch.inference_mode()
def main(plan_file, snapshot, out, bf16_root):
    if (os.name != "nt" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_ACTIONS") != "true" or sys.byteorder != "little"):
        raise RuntimeError("manual Windows CUDA quantized reference only")
    plan = json.loads(plan_file.read_bytes())
    requested = plan["request"]
    model, base = plan["model"], plan["bf16_model"]
    build, mode = requested["build"], requested["mode"]
    if mode not in fmt.MODES[build] or model["build"] != build or plan["source"]["revision"] != requested["source_sha"]:
        raise RuntimeError("wrong exact reference source or format execution mode")
    policy = plan["policy"]
    if policy != policy_for(requested["policy"]):
        raise RuntimeError("reference plan differs from its selected CUDA policy")
    if (torch.__version__ != "2.11.0+cu130" or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported() or torch.cuda.get_allocator_backend() != "native"):
        raise RuntimeError("reference requires exact PyTorch and one native CUDA device")
    info = torch.cuda.get_device_properties(DEVICE)
    uuid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    cap = tuple(torch.cuda.get_device_capability(DEVICE))
    if (uuid != policy["cudaDeviceUuid"] or uuid != os.environ["CUDA_VISIBLE_DEVICES"]
            or torch.cuda.current_device() != 0 or (build == "nvfp4" and cap < (12, 0))):
        raise RuntimeError("reference opened an unapproved CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy["childGpuCapBytes"] / info.total_memory, DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    conditions = dict(source_sha=plan["source"]["revision"], dtype="bfloat16", shadow_dtype="float32",
                      build=build, mode=mode, torch=str(torch.__version__), device=str(DEVICE), device_uuid=uuid,
                      tf32=False, teacher_forced=True, query_tile=TILE, output_row_tile=ROW_TILE,
                      reference_script_sha256=artifact.file_digest(Path(__file__)))
    if conditions["reference_script_sha256"] != plan["reference_script_sha256"]:
        raise RuntimeError("reference source changed after admission")
    ref = requested["bf16_reference"]
    bf16_sha = bf16_artifact.verify_directory(bf16_root, ref["source_sha"], ref["run_id"], ref["run_attempt"])
    witnesses = operator_witnesses(build)
    torch.cuda.empty_cache()
    cfg, weights, scalars, scalar_bits, producer = checkpoint(snapshot, model, base, requested["source_sha"])
    loaded = torch.cuda.memory_allocated()
    reference = QuantReference(cfg, weights, torch.bfloat16, build, mode, scalars)
    shadow = QuantReference(cfg, weights, torch.float32, build, mode, scalars)
    rows = []
    passes = 0
    for case in artifact.cases():
        name = case["name"]
        print(f"{build}/{mode} {name} tokens={len(case['position_ids'])}", flush=True)
        expected = artifact.matrix_shapes(case)
        primary_rows, shadow_rows = reference.forward(case), shadow.forward(case)
        if set(primary_rows) != set(expected) or set(shadow_rows) != set(expected):
            raise ValueError(f"incomplete predictor/projection/tap witness: {name}")
        passes += 2
        result = dict(case)
        for key, shape in expected.items():
            for tag, matrices in [("primary", primary_rows), ("shadow", shadow_rows)]:
                matrix = matrices[key]
                if list(matrix.shape) != shape or matrix.dtype.str != "<f4" or not np.isfinite(matrix).all():
                    raise ValueError(f"wrong reference output geometry: {name}.{key}.{tag}")
                with (out / f"{name}.{key}.{tag}.f32le").open("xb") as stream:
                    stream.write(matrix.tobytes())
            result[key] = artifact.matrix_record(out, case, key, shape, bf16_root)
        rows.append(result)
        del primary_rows, shadow_rows
    if reference.used != weights.keys() or shadow.used != weights.keys():
        raise ValueError("reference did not use every actual packed checkpoint tensor")
    torch.cuda.synchronize()
    write(out / "manifest.json", dict(schema=artifact.SCHEMA, request=requested, model=model,
                                      sources=artifact.source_metadata(), conditions=conditions,
                                      calibration=fmt.CALIBRATION, bf16_receipt_sha256=bf16_sha,
                                      bf16_fidelity_decision=artifact.fidelity_decision(build, rows),
                                      nvfp4_scalar_bits=scalar_bits, q8_producer_identity=producer,
                                      operator_witnesses=witnesses, cases=rows))
    write(out / "device.json", dict(uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(),
                                    name=info.name, cuda=torch.version.cuda, compute_capability=list(cap),
                                    total_bytes=info.total_memory, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved(), operator_witnesses=witnesses,
                                    real=dict(passes=passes, tensor_count=len(weights), allocated_after_load_bytes=loaded,
                                              live_tensor_bytes=sum(w.numel()*w.element_size() for w in weights.values()))))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
