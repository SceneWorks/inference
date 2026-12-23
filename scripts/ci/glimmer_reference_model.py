# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent single-device adaptation of vLLM's MuseGlimmer implementation.

See crates/llm/testdata/glimmer/reference.md for source revisions and changes.
Only the guarded Windows reference job invokes this file. No native provider,
model repository Python, vLLM extensions or engine cache code run here.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from uuid import UUID

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/llm/testdata/glimmer"
DEVICE = torch.device("cuda:0")
TILE = 128
CALIBRATION = {"method": "fp32-vs-bf16", "max_abs_factor": 2, "rmse_factor": 2, "cosine_distance_factor": 4}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        file.write("\n")


def tiny_checkpoint(out, config):
    """Synthetic publisher-layout tensors with a reproducible per-name byte stream."""
    out.mkdir()
    config = deepcopy(config)
    text, vision = config["text_config"], config["vision_config"]
    config.update(image_token_id=254, video_token_id=255, out_hidden_size=128, projector_hidden_size=48)
    text.update(hidden_size=96, intermediate_size=192, num_attention_heads=4, num_key_value_heads=2,
                head_dim=16, vocab_size=256, bos_token_id=251, eos_token_id=252, pad_token_id=253,
                num_hidden_layers=4, layer_types=text["layer_types"][:4], layer_rope_theta=text["layer_rope_theta"][:4])
    vision.update(hidden_size=32, num_attention_heads=2, intermediate_size=64,
                  num_hidden_layers=4, layer_types=vision["layer_types"][:4])
    write(out / "config.json", config)
    # Publisher header dimensions. The 1024x32 learned IJ table and the
    # 1176-channel two-frame RGB patch input retain the original geometry.
    sizes = {202048: 256, 6656: 96, 19968: 192, 4096: 64, 256: 32,
             1536: 32, 8960: 64, 6144: 128, 1176: 1176, 1024: 1024}
    schema = json.loads((ROOT / "crates/contracts/core-llm/src/glimmer/bf16.json").read_bytes())
    weights = {}
    for pattern, (_, full_shape) in schema.items():
        shape = [sizes[n] for n in full_shape]
        if pattern.startswith(("model.vision_adapter.", "model.vision_projection.")):
            shape = [48 if n == 4096 else sizes[n] for n in full_shape]
        for layer in range(4 if "{}" in pattern else 1):
            name = pattern.format(layer)
            data = hashlib.shake_256(("glimmer-tiny-v1/" + name).encode()).digest(math.prod(shape))
            values = torch.frombuffer(bytearray(data), dtype=torch.int8).float() / 2048
            if name.endswith(".weight") and len(shape) == 1 and ".language_model.layers." not in name:
                values += 1  # The decoder sandwich norms alone bake in +1.
            weights[name] = values.view(shape).bfloat16()
    save_file(weights, str(out / "model.safetensors"))
    hashes = {name: digest(out / name) for name in ["config.json", "model.safetensors"]}
    return {"repo": "synthetic", "revision": hashes["config.json"], "sha256": hashes}


def checkpoint(snapshot, model):
    tiny = model["repo"] == "synthetic"
    config = json.loads((snapshot / "config.json").read_bytes())
    index = None if tiny else json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    weights = {}
    for shard in sorted(name for name in model["sha256"] if name.endswith(".safetensors")):
        # safetensors 0.8.0 pread keeps the file handle after header validation
        # and reads one tensor into host memory. Release it before the next read.
        print(f"opening {shard}, CUDA allocated={torch.cuda.memory_allocated()}", flush=True)
        with safe_open(snapshot / shard, framework="pt", device="cpu", backend="pread") as source:
            for name in source.keys():
                if name in weights or (index is not None and index.get(name) != shard):
                    raise ValueError(f"unexpected tensor {name} in {shard}")
                tensor = source.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"wrong precision for {name}")
                weights[name] = tensor.to(DEVICE, non_blocking=False)
                del tensor
    if index is not None and (weights.keys() != index.keys() or len(weights) != 1436):
        raise ValueError("incomplete indexed BF16 model")
    return config, weights


def rms(x, eps, weight=None, offset=0):
    value = x.float()
    result = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        result *= weight.float() + offset
    return result.to(x.dtype)


def frequencies(positions, dim, theta):
    inv = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=DEVICE) / dim)
    return torch.outer(positions.float(), inv)


def neox(x, angles):
    a, b = x.float().chunk(2, dim=-1)
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


def causal_attention(q, k, v, positions, window):
    # Group the query heads against each KV head instead of repeating K/V.
    # No cache. Every output can attend directly to the entire legal prefix.
    tokens, heads, dim = q.shape
    kv = k.shape[1]
    out = torch.empty_like(q)
    for start in range(0, tokens, TILE):
        stop = min(tokens, start + TILE)
        first = max(0, start + 1 - window) if window else 0
        query = q[start:stop].reshape(stop-start, kv, heads//kv, dim).transpose(0, 1)
        query = query.reshape(kv, -1, dim).float()
        key = k[first:stop].transpose(0, 1).float()
        scores = torch.bmm(query, key.transpose(1, 2)).mul_(dim**-0.5)
        scores = scores.view(kv, stop-start, heads//kv, stop-first)
        delta = positions[start:stop, None] - positions[None, first:stop]
        blocked = delta < 0
        if window:
            blocked |= delta >= window
        scores.masked_fill_(blocked[None, :, None, :], -math.inf)
        probs = scores.view(kv, -1, stop-first).softmax(-1)
        result = torch.bmm(probs, v[first:stop].transpose(0, 1).float())
        out[start:stop] = result.view(kv, stop-start, heads//kv, dim).transpose(0, 1).reshape(stop-start, heads, dim)
    return out.flatten(1)


class Reference:
    """Teacher-forced PyTorch equations over the publisher's actual HF names."""

    def __init__(self, config, weights, dtype):
        self.text = config["text_config"]
        self.vision = config["vision_config"]
        self.weights = weights
        self.dtype = dtype
        self.used = set()

    def weight(self, name):
        self.used.add(name)
        return self.weights[name]

    def linear(self, value, name, bias=False):
        b = self.weight(name + ".bias").to(self.dtype) if bias else None
        # Keep one BF16 resident set. Never materialize a second FP32 model.
        return F.linear(value, self.weight(name + ".weight").to(self.dtype), b)

    def layer_norm(self, value, name):
        return F.layer_norm(value, (value.shape[-1],), self.weight(name + ".weight").to(self.dtype),
                            self.weight(name + ".bias").to(self.dtype), self.vision["layer_norm_eps"])

    def project_group(self, patches, height, width, video):
        cfg = self.vision
        prefix = "model.vision_tower."
        heads = cfg["num_attention_heads"]
        dim = cfg["hidden_size"] // heads
        ph, pw = cfg["pos_emb_height"], cfg["pos_emb_width"]
        x = self.linear(patches, prefix + "patch_embedder.patch_embedding")
        table = self.weight(prefix + "patch_embedder.position_embedding_table.weight")
        table = table.float().view(ph, pw, -1).permute(2, 0, 1).unsqueeze(0)
        # IJ grid, pixel centers, zero padding and align_corners=False.
        i, j = torch.meshgrid(torch.arange(height, device=DEVICE), torch.arange(width, device=DEVICE), indexing="ij")
        grid = torch.stack(((j.float() + 0.5) * (2 / width) - 1,
                            (i.float() + 0.5) * (2 / height) - 1), dim=-1)
        pos = F.grid_sample(table, grid[None], mode="bilinear", padding_mode="zeros", align_corners=False)
        x = self.layer_norm(x + pos[0].flatten(1).T.to(self.dtype), prefix + "ln_pre")
        theta = cfg["rope_parameters"]["rope_theta"]
        angles = torch.cat([frequencies(xy.flatten() + 1, dim // 2, theta) for xy in (j, i)], dim=1)
        # Mask by window identity in raster order, equivalent to sorting into
        # vLLM's sparse blocks then undoing its permutation after the last block.
        blocks = ((i // ph) * math.ceil(width / pw) + j // pw).flatten()
        blocked = blocks[:, None] != blocks[None, :]
        for index, kind in enumerate(cfg["layer_types"]):
            layer = prefix + f"layers.{index}."
            y = self.layer_norm(x, layer + "norm1")
            q, k, v = [self.linear(y, layer + "attn." + p + "_proj", True).view(-1, heads, dim)
                       for p in "qkv"]
            q, k = (neox(z, angles).float().transpose(0, 1) for z in (q, k))
            scores = (q @ k.transpose(1, 2)) * dim**-0.5
            if kind == "window_attention":
                scores.masked_fill_(blocked, -math.inf)
            y = (scores.softmax(-1) @ v.float().transpose(0, 1)).transpose(0, 1).flatten(1).to(self.dtype)
            x = x + self.linear(y, layer + "attn.proj", True)
            y = self.layer_norm(x, layer + "norm2")
            y = F.gelu(self.linear(y, layer + "mlp.fc1", True))
            x = x + self.linear(y, layer + "mlp.fc2", True)
        x = self.layer_norm(x, prefix + "ln_post")
        if video:
            height, width = height // 2, width // 2
            x = x.view(height, 2, width, 2, -1).float().mean(dim=(1, 3)).to(self.dtype)
        # Channel before the four sub-pixels, in row-major YX order.
        x = x.view(height//2, 2, width//2, 2, -1).permute(0, 2, 4, 1, 3).reshape(height*width//4, -1)
        for name in ["model.vision_adapter.fc1", "model.vision_adapter.fc2"]:
            x = F.gelu(self.linear(x, name))
        return rms(self.linear(x, "model.vision_projection"), self.text["rms_norm_eps"])

    def project(self, item):
        path = FIXTURES / item["patch_bytes"]
        if digest(path) != item["patch_sha256"]:
            raise ValueError("the RGB patch fixture changed")
        h, w = item["grid_hw"]
        video = item["kind"] == "video"
        raw = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)
        pixels = (raw.float() / 255 - 0.5) / 0.5
        if video:
            pixels = pixels.bfloat16()  # SGLang CPU video processor output
        groups = pixels.to(device=DEVICE, dtype=self.dtype).view(-1, h*w, 1176)
        return torch.cat([self.project_group(group, h, w, video) for group in groups])

    def decoder_layer(self, x, layer, positions, theta, window):
        cfg = self.text
        eps, post = cfg["rms_norm_eps"], cfg["post_norm_eps"]
        dim = cfg["head_dim"]
        attention = layer + "self_attn."
        y = rms(x, eps, self.weight(layer + "input_layernorm.weight"), 1)
        q, k, v = [self.linear(y, attention + p + "_proj").view(len(x), -1, dim) for p in "qkv"]
        q = rms(q, eps) * cfg["qk_scale_factor"]
        k = rms(k, eps)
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
        x = rms(self.weight(language + "embed_tokens.weight")[tokens].to(self.dtype), cfg["rms_norm_eps"])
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
        x = rms(x[len(case["input_ids"])-1:], cfg["rms_norm_eps"], self.weight(language + "norm.weight"))
        logits = self.linear(x, "lm_head").float() * cfg["output_multiplier"]
        cap = cfg["final_logit_softcapping"]
        rows["logits"] = cap * (logits / cap).tanh()
        for key, value in rows.items():
            if value.device != DEVICE or not torch.isfinite(value).all().item():
                raise ValueError(f"invalid {key} on {value.device}")
        return {k: v.float().cpu().numpy().astype("<f4", copy=False) for k, v in rows.items()}


def save_rows(out, label, bf16, fp32):
    if bf16.shape != fp32.shape or bf16.ndim != 2 or not all(bf16.shape):
        raise ValueError("reference rows are missing or misaligned")
    a, b = bf16.astype(np.float64), fp32.astype(np.float64)
    norm = np.sqrt(np.sum(a*a, axis=1) * np.sum(b*b, axis=1))
    if not np.all(norm > 0):
        raise ValueError("undefined cosine distance")
    diff = a - b
    metrics = dict(max_abs=np.abs(diff).max(), rmse=np.sqrt(np.mean(diff**2, axis=1)).max(),
                   cosine_distance=np.clip(1 - np.sum(a*b, axis=1) / norm, 0, 2).max())
    limits = {key: float(value) * CALIBRATION[key + "_factor"] for key, value in metrics.items()}

    def store(suffix, rows):
        file = out / f"{label}.{suffix}.f32le"
        with file.open("xb") as stream:
            stream.write(rows.tobytes())
        return {"file": file.name, "sha256": digest(file)}

    return dict(**store("bf16", bf16), shape=list(a.shape), dtype="f32le",
                fp32=store("fp32", fp32), limits=limits)


def render(out, snapshot, model, inputs, conditions):
    cfg, weights = checkpoint(snapshot, model)
    loaded = torch.cuda.memory_allocated()
    geometry = json.loads((FIXTURES / "geometry.json").read_bytes())
    sources = dict(vllm=geometry["vllm"], sglang=geometry["sglang"],
                   geometry_sha256=digest(FIXTURES / "geometry.json"), inputs_sha256=digest(inputs),
                   template_sha256="ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
                   tokenizer_sha256=geometry["publisher"]["bf16"]["sha256"]["tokenizer.json"])
    cases = json.loads(inputs.read_bytes())
    primary = Reference(cfg, weights, torch.bfloat16)
    shadow = Reference(cfg, weights, torch.float32)
    passes = 0
    for case in cases:
        name = case["name"]
        print(f"{model['repo']} {name} tokens={len(case['position_ids'])}", flush=True)
        bf16, fp32 = primary.forward(case), shadow.forward(case)
        passes += 2
        for key, matrix in bf16.items():
            expected_shape = ((len(case["forced_ids"]) + 1, cfg["text_config"]["vocab_size"])
                              if key == "logits" else
                              (sum(stop-start for item in case["media"] for start, stop in item["token_ranges"]),
                               cfg["text_config"]["hidden_size"]))
            if matrix.shape != expected_shape:
                raise ValueError(f"{key} unexpected shape for {name}")
            case[key] = save_rows(out, f"{name}.{key}", matrix, fp32[key])
        logits = bf16["logits"].astype(np.float64)
        top = np.partition(logits, -2, axis=1)[:, -2:]
        case["top_ids"] = np.argmax(logits, axis=1).tolist()
        case["margins"] = (top[:, 1] - top[:, 0]).tolist()
    if primary.used != weights.keys() or shadow.used != weights.keys():
        raise ValueError("reference did not use every checkpoint tensor")
    write(out / "manifest.json", dict(schema="glimmer-reference-v1", model=model, sources=sources,
                                      conditions=conditions, calibration=CALIBRATION, cases=cases))
    return {"passes": passes, "tensor_count": len(weights), "allocated_after_load_bytes": loaded,
            "live_tensor_bytes": sum(w.numel() * w.element_size() for w in weights.values())}


@torch.inference_mode()
def main(plan_file, snapshot, out):
    if (os.name != "nt" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_ACTIONS") != "true" or sys.byteorder != "little"):
        raise RuntimeError("manual Windows CUDA proof only")
    plan = json.loads(plan_file.read_bytes())
    policy = plan["policy"]
    if (torch.__version__ != "2.11.0+cu130" or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported() or torch.cuda.get_allocator_backend() != "native"):
        raise RuntimeError("reference requires the pinned PyTorch environment and one native BF16 device")
    info = torch.cuda.get_device_properties(DEVICE)
    uuid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    if (uuid != policy["cudaDeviceUuid"] or uuid != os.environ["CUDA_VISIBLE_DEVICES"]
            or torch.cuda.current_device() != 0):
        raise RuntimeError("reference opened an unapproved GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    cap = policy["childGpuCapBytes"]
    torch.cuda.set_per_process_memory_fraction(cap / info.total_memory, DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    conditions = dict(source_sha=plan["source"]["revision"], dtype="bfloat16", device=str(DEVICE),
                      device_uuid=uuid, torch=str(torch.__version__), tf32=False, query_tile=TILE,
                      teacher_forced=True, reference_script_sha256=digest(Path(__file__)))
    if conditions["reference_script_sha256"] != plan["reference_script_sha256"]:
        raise RuntimeError("reference script changed after admission")
    config = json.loads((snapshot / "config.json").read_bytes())
    tiny = tiny_checkpoint(out / "tiny", config)
    small = render(out / "tiny", out / "tiny", tiny, FIXTURES / "reference_tiny_inputs.json", conditions)
    torch.cuda.empty_cache()
    real = render(out, snapshot, plan["model"], FIXTURES / "reference_inputs.json", conditions)
    torch.cuda.synchronize()
    write(out / "device.json", dict(uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(),
                                    name=info.name, cuda=torch.version.cuda, total_bytes=info.total_memory,
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved(), tiny=small, real=real))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
