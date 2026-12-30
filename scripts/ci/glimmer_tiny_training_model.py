"""Device-agnostic differentiable Glimmer text decoder for SW-7705 tiny audit fixtures.

Standalone module outside `scripts/ci/glimmer_training_reference.py:CLOSURE`.
Uses the exact same publisher equations as `scripts/ci/glimmer_training_model.py:Decoder`
(RMSNorm with +1 sandwich offset, QK-norm + qk_scale_factor, NeoX RoPE, sliding/full
causal attention, attention output gate, SiLU MLP, output_multiplier, final logit
softcapping, and LoRA A/B residuals) without the 52-layer CUDA-only gate.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from scripts.ci.training_audit_contract import GLIMMER_LANG


class TinyGlimmerDecoder:
    """Device-agnostic differentiable Glimmer text decoder for arbitrary depth."""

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
        layer = GLIMMER_LANG + f"layers.{index}."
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
        h = self._rms(self._weight(GLIMMER_LANG + "embed_tokens.weight")[tokens], cfg["rms_norm_eps"])
        for index in range(self.num_layers):
            h = self._block(h, positions, index)
        h = self._rms(h, cfg["rms_norm_eps"], self._weight(GLIMMER_LANG + "norm.weight"))
        cap = cfg["final_logit_softcapping"]
        out = self._linear(h, "lm_head") * cfg["output_multiplier"]
        return cap * (out / cap).tanh()
