# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent differentiable Glimmer text equations. Guarded Windows CUDA child only."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as recompute

from scripts.ci import glimmer_training_contract as spec
from scripts.ci.glimmer_reference_model import (
    DEVICE, Reference, TILE, causal_attention, checkpoint, digest, frequencies, neox, rms, write,
)


class Decoder(Reference):
    """Keep the official BF16 base resident. Promote one layer for the FP32 shadow."""

    def __init__(self, config, weights, dtype, adapted=True):
        super().__init__(config, weights, dtype)
        self.params = {}
        self.slots = {}
        self.layers = []
        if adapted:
            initial = spec.initial_values()
            for key, shape in spec.factors().items():
                raw = torch.frombuffer(bytearray(initial[key]), dtype=torch.float32)
                self.params[key] = raw.view(shape).to(DEVICE).requires_grad_()
            for suffix, (_, _, rank, alpha) in spec.TARGETS.items():
                a, b = [self.params[spec.PREFIX + suffix + f".lora_{side}.weight"] for side in "AB"]
                self.slots[spec.LANG + "layers." + suffix] = a, b, alpha / math.sqrt(rank)

    def linear(self, value, name, bias=False):
        base = super().linear(value, name, bias)
        if name not in self.slots:
            return base
        a, b, scale = self.slots[name]
        return (base.float() + F.linear(F.linear(value.float(), a), b) * scale).to(self.dtype)

    def block(self, x, positions, index):
        # Reference.decoder_layer uses in-place SiLU and gate products.
        # Preserve the saved operands for the independent PyTorch backward.
        cfg = self.text
        layer = spec.LANG + f"layers.{index}."
        self.layers.append(index)
        local = cfg["layer_types"][index] == "sliding_attention"
        eps, post, dim = cfg["rms_norm_eps"], cfg["post_norm_eps"], cfg["head_dim"]
        y = rms(x, eps, self.weight(layer + "input_layernorm.weight"), 1)
        attn = layer + "self_attn."
        q, k, v = [self.linear(y, attn + p + "_proj").view(len(x), -1, dim) for p in "qkv"]
        q, k = rms(q, eps) * cfg["qk_scale_factor"], rms(k, eps)
        theta = cfg["layer_rope_theta"][index]
        if theta:
            angles = frequencies(positions, dim, theta)
            q, k = neox(q, angles), neox(k, angles)
        heads = causal_attention(q, k, v, positions, cfg["sliding_window"] if local else None)
        gated = heads * self.linear(y, attn + "gate_proj").sigmoid()
        residual = self.linear(gated, attn + "o_proj")
        x = x + rms(residual, post, self.weight(layer + "post_attention_layernorm.weight"), 1)
        y = rms(x, eps, self.weight(layer + "pre_feedforward_layernorm.weight"), 1)
        gate = F.silu(self.linear(y, layer + "mlp.gate_proj"))
        residual = self.linear(gate * self.linear(y, layer + "mlp.up_proj"), layer + "mlp.down_proj")
        return x + rms(residual, post, self.weight(layer + "post_feedforward_layernorm.weight"), 1)

    def logits(self, ids, rows):
        cfg = self.text
        if len(cfg["layer_types"]) != 52:
            raise ValueError("full decoder required")
        tokens = torch.tensor(ids, device=DEVICE)
        positions = torch.arange(len(ids), device=DEVICE)
        h = rms(self.weight(spec.LANG + "embed_tokens.weight")[tokens].to(self.dtype), cfg["rms_norm_eps"])
        for index in range(52):
            if torch.is_grad_enabled():
                h = recompute(self.block, h, positions, index, use_reentrant=False, preserve_rng_state=False)
            else:
                h = self.block(h, positions, index)
        # Only active targets contribute. Never retain a full sequence times
        # vocabulary matrix or a promoted copy of an earlier decoder layer.
        h = rms(h[-rows:], cfg["rms_norm_eps"], self.weight(spec.LANG + "norm.weight"))
        cap = cfg["final_logit_softcapping"]
        out = self.linear(h, "lm_head").float() * cfg["output_multiplier"]
        if self.layers != list(range(52)) or self.used != {
                k for k in self.weights if k.startswith(spec.LANG) or k == "lm_head.weight"}:
            raise ValueError("missing decoder pass or foreign weights")
        return cap * (out / cap).tanh()


def finish(net, name, loss, opt, values):
    loss.backward()
    if net.layers[52:] != list(reversed(range(52))):
        raise ValueError("incomplete checkpointed backward")
    grads = {key: p.grad for key, p in net.params.items()}
    if any(g is None or g.device != DEVICE or g.dtype != torch.float32 for g in grads.values()):
        raise ValueError("disconnected or misplaced factor")
    norm = math.sqrt(math.fsum(g.double().square().sum().item() for g in grads.values()))
    if not math.isfinite(norm) or norm <= opt["max_grad_norm"]:
        raise ValueError("fixture did not exercise optimizer clipping")
    scale = opt["max_grad_norm"] / norm
    values.update(loss=loss.detach(), norm=norm, clip_scale=scale)
    with torch.no_grad():
        for key, g in grads.items():
            clipped = g * scale
            m = (1 - opt["beta1"]) * clipped
            v = (1 - opt["beta2"]) * clipped.square()
            mhat, vhat = m / (1 - opt["beta1"]), v / (1 - opt["beta2"])
            updated = net.params[key] * (1 - opt["lr"] * opt["weight_decay"])
            updated = updated - opt["lr"] * (mhat / (vhat.sqrt() + opt["eps"]))
            for field, value in zip(spec.FIELDS, (g, m, v, updated), strict=True):
                values[field + "." + key] = value
        result = {}
        for key, value in values.items():
            tensor = torch.as_tensor(value, device=DEVICE, dtype=torch.float32)
            if tensor.device != DEVICE or not tensor.isfinite().all().item():
                raise ValueError(f"invalid training output {name}.{key}")
            result[name + "." + key] = tensor.detach().cpu().numpy().astype("<f4", copy=False)
        return result


def supervised(net, job):
    ids, mask = job["token_ids"], job["loss_mask"]
    labels = [i for i, active in zip(ids[1:], mask[1:], strict=True) if active]
    logits = net.logits(ids[:-1], len(labels))
    targets = torch.tensor(labels, device=DEVICE).view(-1, 1)
    loss = -F.log_softmax(logits, dim=1).gather(1, targets).mean()
    return finish(net, "sft", loss, job["optimizer"], dict(logits=logits))


def logprobs(logits, actions):
    selected = list(spec.support(logits[0].detach().cpu().tolist()))
    cols = torch.tensor(selected, device=DEVICE)
    positions = torch.tensor([selected.index(i) for i in actions["sampled_ids"]], device=DEVICE)
    lp = F.log_softmax(logits[0].index_select(0, cols) / spec.CONDITIONS["temperature"], dim=0)
    return lp.index_select(0, positions)


def group(net, job, prompt, base, actions):
    cfg = job["grpo"]
    rewards = torch.tensor(spec.CONDITIONS["rewards"], dtype=torch.float32, device=DEVICE)
    adv = (rewards - rewards.mean()) / rewards.std(correction=0)
    logits = net.logits(prompt, 1)
    lp, ref = logprobs(logits, actions), logprobs(base, actions)
    old = torch.tensor(actions["behavior_logprobs"], device=DEVICE)
    ratio = (lp - old).exp()
    clamped = ratio.clamp(1 - cfg["clip_eps_low"], 1 + cfg["clip_eps_high"])
    surrogate = torch.minimum(adv * ratio, adv * clamped)
    d = ref - lp
    kl = d.exp() - 1 - d
    loss = (-surrogate + cfg["kl_beta"] * kl).mean()
    values = dict(logits=logits, base=base, logprob=lp, reference=ref,
                  ratio=ratio, clamped=clamped, surrogate=surrogate, kl=kl)
    return finish(net, "grpo", loss, job["optimizer"], values)


def generate(job, snapshot, model, out):
    config, weights = checkpoint(snapshot, model)
    loaded = torch.cuda.memory_allocated()
    frozen = {k: w._version for k, w in weights.items()}
    prompt = job["token_ids"][:spec.CONDITIONS["prefix_length"]]
    dtypes = dict(bf16=torch.bfloat16, fp32=torch.float32)
    scores = {}
    with torch.no_grad():
        for role, dtype in dtypes.items():
            scores[role] = [Decoder(config, weights, dtype, adapted).logits(prompt, 1) for adapted in (True, False)]
    support = [spec.support(t[0].cpu().tolist()) for pair in scores.values() for t in pair]
    actions = spec.actions(support)
    paths = {}
    for role, dtype in dtypes.items():
        print("full decoder forward, reverse and clipped AdamW", role, flush=True)
        values = supervised(Decoder(config, weights, dtype), job)
        policy, base = scores[role]
        values.update(group(Decoder(config, weights, dtype), job, prompt, base, actions))
        if not torch.equal(torch.from_numpy(values["grpo.logits"]), policy.cpu()):
            raise ValueError("replayed policy changed")
        path = out / (role + ".f32le")
        with path.open("xb") as stream:
            for key, item in spec.layout().items():
                array = values.pop(key)
                if list(array.shape or (1,)) != item["shape"] or stream.tell() != 4 * item["offset"]:
                    raise ValueError("wrong training output layout")
                stream.write(array.tobytes())
        if values:
            raise ValueError("extra training output")
        paths[role] = digest(path)
    if any(w.requires_grad or w.grad is not None or w._version != frozen[k] for k, w in weights.items()):
        raise ValueError("frozen base was modified")
    write(out / "manifest.json", dict(contract=job, actions=actions, layout=spec.layout(), sha256=paths))
    return dict(tensor_count=len(weights), live_tensor_bytes=sum(w.numel()*w.element_size() for w in weights.values()),
                allocated_after_load_bytes=loaded, passes=8, backwards=4, frozen_versions=len(frozen))


def main(plan_file, snapshot, out):
    if (os.name != "nt" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_ACTIONS") != "true" or sys.byteorder != "little"):
        raise RuntimeError("manual Windows CUDA training reference only")
    plan = json.loads(plan_file.read_bytes())
    policy = plan["policy"]
    from scripts.ci.glimmer_training_reference import exact_request
    if (exact_request(plan["request"], os.environ["GITHUB_SHA"]) != policy
            or digest(Path(__file__)) != plan["reference_files"]["scripts/ci/glimmer_training_model.py"]
            or torch.__version__ != spec.CONDITIONS["torch"] or TILE != spec.CONDITIONS["query_tile"]
            or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_allocator_backend() != "native" or spec.contract() != plan["contract"]):
        raise ValueError("unapproved training source, device or runtime")
    info = torch.cuda.get_device_properties(DEVICE)
    uid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    if uid != policy["cudaDeviceUuid"] or uid != os.environ["CUDA_VISIBLE_DEVICES"] or torch.cuda.current_device() != 0:
        raise ValueError("wrong physical CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy["childGpuCapBytes"] / info.total_memory, DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    result = generate(plan["contract"], snapshot, plan["model"], out)
    torch.cuda.synchronize()
    write(out / "device.json", dict(uuid=uid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(),
          name=info.name, cuda=torch.version.cuda, torch=str(torch.__version__), total_bytes=info.total_memory,
          peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
          real=result))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))


class TinyGlimmerDecoder:
    """Device-agnostic differentiable Glimmer text decoder for arbitrary depth.

    Uses the exact same publisher equations as `Decoder` (RMSNorm with +1
    sandwich offset, QK-norm + qk_scale_factor, NeoX RoPE, sliding/full causal
    attention, attention output gate, SiLU MLP, output_multiplier, final logit
    softcapping, and LoRA A/B residuals) without the 52-layer CUDA-only gate.
    """

    def __init__(self, config, weights, dtype=torch.float32, device=None, adapters=None):
        self.text = config["text_config"]
        self.weights = weights
        self.dtype = dtype
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.num_layers = len(self.text["layer_types"])
        self.params = {}
        self.slots = {}
        if adapters is not None:
            for item in adapters:
                layer_path = item["module_path"]
                a_key, b_key = item["lora_a_key"], item["lora_b_key"]
                a = item["lora_a"].to(device=self.device, dtype=dtype).clone().detach().requires_grad_(True)
                b = item["lora_b"].to(device=self.device, dtype=dtype).clone().detach().requires_grad_(True)
                self.params[a_key] = a
                self.params[b_key] = b
                self.slots[layer_path] = (a, b, float(item["scale"]))

    def _weight(self, name):
        return self.weights[name].to(device=self.device, dtype=self.dtype)

    def _rms(self, x, eps, weight=None, offset=0.0):
        val = x.to(self.dtype)
        result = val * torch.rsqrt(val.square().mean(dim=-1, keepdim=True) + eps)
        if weight is not None:
            result = result * (weight.to(self.dtype) + offset)
        return result

    def _frequencies(self, positions, dim, theta):
        inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=self.dtype, device=self.device) / dim))
        return torch.outer(positions.to(self.dtype), inv)

    def _neox(self, x, angles):
        a, b = x.chunk(2, dim=-1)
        cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
        return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)

    def _causal_attention(self, q, k, v, positions, window):
        tokens, heads, dim = q.shape
        kv = k.shape[1]
        query = q.reshape(tokens, kv, heads // kv, dim).transpose(0, 1).reshape(kv, -1, dim)
        key = k.transpose(0, 1)
        scores = torch.bmm(query, key.transpose(1, 2)) * (dim ** -0.5)
        scores = scores.view(kv, tokens, heads // kv, tokens)
        delta = positions[:, None] - positions[None, :]
        blocked = delta < 0
        if window:
            blocked = blocked | (delta >= window)
        scores = scores.masked_fill(blocked[None, :, None, :], -math.inf)
        probs = scores.view(kv, -1, tokens).softmax(-1)
        result = torch.bmm(probs, v.transpose(0, 1))
        return result.view(kv, tokens, heads // kv, dim).transpose(0, 1).reshape(tokens, heads * dim)

    def _linear(self, x, name):
        base = F.linear(x, self._weight(name + ".weight"))
        if name not in self.slots:
            return base
        a, b, scale = self.slots[name]
        return base + F.linear(F.linear(x, a), b) * scale

    def _block(self, x, positions, index):
        cfg = self.text
        layer = spec.LANG + f"layers.{index}."
        local = cfg["layer_types"][index] == "sliding_attention"
        eps, post, dim = cfg["rms_norm_eps"], cfg["post_norm_eps"], cfg["head_dim"]
        y = self._rms(x, eps, self._weight(layer + "input_layernorm.weight"), 1.0)
        attn = layer + "self_attn."
        q, k, v = [self._linear(y, attn + p + "_proj").view(len(x), -1, dim) for p in "qkv"]
        q = self._rms(q, eps) * cfg["qk_scale_factor"]
        k = self._rms(k, eps)
        theta = cfg["layer_rope_theta"][index]
        if theta:
            angles = self._frequencies(positions, dim, theta)
            q, k = self._neox(q, angles), self._neox(k, angles)
        heads = self._causal_attention(q, k, v, positions, cfg["sliding_window"] if local else None)
        gated = heads * self._linear(y, attn + "gate_proj").sigmoid()
        residual = self._linear(gated, attn + "o_proj")
        x = x + self._rms(residual, post, self._weight(layer + "post_attention_layernorm.weight"), 1.0)
        y = self._rms(x, eps, self._weight(layer + "pre_feedforward_layernorm.weight"), 1.0)
        gate = F.silu(self._linear(y, layer + "mlp.gate_proj"))
        residual = self._linear(gate * self._linear(y, layer + "mlp.up_proj"), layer + "mlp.down_proj")
        return x + self._rms(residual, post, self._weight(layer + "post_feedforward_layernorm.weight"), 1.0)

    def logits(self, ids):
        cfg = self.text
        tokens = torch.tensor(ids, dtype=torch.long, device=self.device)
        positions = torch.arange(len(ids), device=self.device)
        h = self._rms(self._weight(spec.LANG + "embed_tokens.weight")[tokens], cfg["rms_norm_eps"])
        for index in range(self.num_layers):
            h = self._block(h, positions, index)
        h = self._rms(h, cfg["rms_norm_eps"], self._weight(spec.LANG + "norm.weight"))
        cap = cfg["final_logit_softcapping"]
        out = self._linear(h, "lm_head") * cfg["output_multiplier"]
        return cap * (out / cap).tanh()
