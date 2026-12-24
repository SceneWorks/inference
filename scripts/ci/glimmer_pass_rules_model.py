# SPDX-License-Identifier: Apache-2.0
"""Run every reference output of one v3 pass rule campaign (SW-7687). Guarded Windows CUDA child only.

The equations, weights and BF16 rounding points come from the sealed reference modules. This file adds new seeds,
the structural variants of section 3.3, the FP32 shadow of the draft and the controls. It writes raw outputs and
computes no distance, so a crash here happens before any score.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from scripts.ci import glimmer_adapter_reference_artifact as adapter_artifact, glimmer_adapter_reference_model as adapter
from scripts.ci import glimmer_draft_reference_artifact as draft_artifact, glimmer_draft_reference_formats as draft_fmt
from scripts.ci import glimmer_draft_reference_model as draft, glimmer_pass_rules as rules
from scripts.ci import glimmer_pass_rules_reference as controller, glimmer_quant_reference_model as quant
from scripts.ci import glimmer_reference_model as bf16, glimmer_second_inputs as inputs
from scripts.ci import glimmer_training_contract as spec, glimmer_training_model as training
from scripts.ci import glimmer_variants_artifact as schedules, glimmer_variants_model as variants
from scripts.ci.glimmer_nvfp4_schedule import causal_prefixes

# Every module that imported the shared reference functions by name.
MODULES = (bf16, quant, training, draft)
LAYERS = spec.LANG + "layers."
DOWN_51 = LAYERS + "51.mlp.down_proj"
# The controls that zero one projection or one attention head: {kind: module}.
SKIPPED = dict(training=LAYERS + "26.mlp.down_proj", adapter=LAYERS + "26.mlp.down_proj", draft="layers.2.mlp.down_proj")
HEAD = dict(training=LAYERS + "26.self_attn.o_proj", adapter=LAYERS + "50.self_attn.o_proj", draft="layers.2.self_attn.o_proj")
HEAD_INDEX, HEAD_WIDTH = 7, 128
FLIPPED = tuple(f"{spec.PREFIX}0.self_attn.k_proj.lora_{side}.weight" for side in "AB")
CONV_GROUP = 0  # The group that uses the coefficients of group 1 in the report-only control.


# --- Structural operations (section 3.3) ---------------------------------------------------------------------------


def spans(size, count):
    start = 0
    for length in rules.tiles(size, count):
        yield slice(start, start + length)
        start += length


def tiled(parts):
    """Add tile results one after another in FP32, in tile order."""
    total = None
    for part in parts:
        total = part if total is None else total + part
    return total


class Contract(torch.autograd.Function):
    """a[..., rows, k] times b, in tiles of the contracted dimension. The backward sums are tiled too.

    transposed: b is a weight [out, k]. Otherwise b is [..., k, out]. Each tile runs in FP32, and the total is
    rounded once to the dtype of a, where the reference rounds.
    """

    @staticmethod
    def forward(ctx, a, b, transposed, count):
        ctx.save_for_backward(a, b)
        ctx.options = transposed, count
        parts = (F.linear(a[..., k].float(), b[:, k].float()) if transposed else
                 torch.matmul(a[..., k].float(), b[..., k, :].float()) for k in spans(a.shape[-1], count))
        return tiled(parts).to(a.dtype)

    @staticmethod
    def backward(ctx, gradient):
        (a, b), (transposed, count) = ctx.saved_tensors, ctx.options
        left = right = None
        if ctx.needs_input_grad[0]:
            columns = spans(gradient.shape[-1], count)
            left = tiled(torch.matmul(gradient[..., c].float(), b[c].float() if transposed else
                                      b[..., c].float().transpose(-1, -2)) for c in columns).to(a.dtype)
        if ctx.needs_input_grad[1]:
            rows = spans(a.shape[-2], count)
            if transposed:
                right = tiled(torch.matmul(gradient[r].float().T, a[r].float()) for r in rows)
            else:
                right = tiled(torch.matmul(a[..., r, :].float().transpose(-1, -2), gradient[..., r, :].float()) for r in rows)
            right = right.to(b.dtype)
        return left, right, None, None


class Total(torch.autograd.Function):
    """The FP32 sum of the last dimension, in tiles."""

    @staticmethod
    def forward(ctx, value, count):
        ctx.size = value.shape[-1]
        return tiled(value[..., k].sum(-1, keepdim=True) for k in spans(value.shape[-1], count))

    @staticmethod
    def backward(ctx, gradient):
        return gradient.expand(*gradient.shape[:-1], ctx.size), None


class Spread(torch.autograd.Function):
    """Repeat one value over the last dimension. Its backward is a sum, so that sum is tiled."""

    @staticmethod
    def forward(ctx, value, size, count):
        ctx.count = count
        return value.expand(*value.shape[:-1], size)

    @staticmethod
    def backward(ctx, gradient):
        return tiled(gradient[..., k].sum(-1, keepdim=True) for k in spans(gradient.shape[-1], ctx.count)), None, None


class Sigmoid(torch.autograd.Function):
    """1 / (1 + exp(-x)) in FP32, rounded where the reference rounds. The backward is the reference operation."""

    @staticmethod
    def forward(ctx, value):
        result = (1 / (1 + (-value.float()).exp())).to(value.dtype)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, gradient):
        return torch.ops.aten.sigmoid_backward(gradient, ctx.saved_tensors[0])


class Silu(torch.autograd.Function):
    """x / (1 + exp(-x)) in FP32, rounded where the reference rounds. The backward is the reference operation."""

    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        x = value.float()
        return (x / (1 + (-x).exp())).to(value.dtype)

    @staticmethod
    def backward(ctx, gradient):
        return torch.ops.aten.silu_backward(gradient, ctx.saved_tensors[0])


class Structural(variants.Order):
    """The permutation of one seed, plus tiled sums and explicit exponentials."""

    def __init__(self, seed, backward):
        super().__init__(seed, backward)
        self.count = rules.tile_count(seed)

    def linear(self, value, weight, bias=None):
        if bias is not None:
            raise ValueError("no graded projection of a structural variant has a bias")
        return self.product(value, weight, lambda a, b, _: Contract.apply(a, b, True, self.count), 1,
                            self.next("linear", value.shape[-1], value.device))

    def matmul(self, a, b):
        inner, self.local.keys = self.local.keys, None
        if inner is None:
            inner = self.next("matmul", a.shape[-1], a.device)
        elif len(inner[0]) != a.shape[-1]:
            raise ValueError("attention sum does not follow its softmax")
        return self.product(a, b, lambda x, y, _: Contract.apply(x, y, False, self.count), b.ndim - 2, inner)

    def softmax(self, scores, dim):
        if dim != -1:
            raise ValueError("unexpected softmax dimension")
        self.local.keys = self.next("softmax", scores.shape[-1], scores.device)
        last, x = scores.ndim - 1, variants.take(scores, scores.ndim - 1, self.local.keys).float()
        # The maximum cancels, so its own gradient is zero and is not computed.
        weights = (x - x.detach().amax(-1, keepdim=True)).exp()
        total = Total.apply(weights, self.count)
        return variants.restore((weights / Spread.apply(total, x.shape[-1], self.count)).to(scores.dtype), last, self.local.keys)

    def rms(self, value, eps, weight, offset):
        x = value.float()
        mean = Total.apply(x * x, self.count) / x.shape[-1]
        result = x / Spread.apply((mean + eps).sqrt(), x.shape[-1], self.count)
        if weight is not None:
            result = result * (weight.float() + offset)
        return result.to(value.dtype)

    def sigmoid(self, value):
        return Sigmoid.apply(value)

    def silu(self, value, inplace=False):
        return Silu.apply(value)

    def layer_norm(self, *args):
        raise ValueError("no graded output of a structural variant uses a layer norm")

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", "")
        if name in ("sigmoid", "silu"):
            return getattr(self, name)(*args, **(kwargs or {}))
        return super().__torch_function__(func, types, args, kwargs)


# --- One output of a decoder reference -----------------------------------------------------------------------------


class SplitSum(TorchFunctionMode):
    """Each BF16 projection sums two halves, each rounded to BF16."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if getattr(func, "__name__", "") == "linear" and args[0].dtype == torch.bfloat16:
            value, weight, half = args[0], args[1], args[0].shape[-1] // 2
            if any(extra is not None for extra in (*args[2:], *(kwargs or {}).values())):
                raise ValueError("no split projection has a bias")
            return F.linear(value[..., :half], weight[:, :half]) + F.linear(value[..., half:], weight[:, half:])
        return func(*args, **(kwargs or {}))


def edited_base(parent):
    """The stored projection below the LoRA residual, for the controls that change it."""
    class Base(parent):
        split = channel = None

        def linear(self, value, name, bias=False):
            with SplitSum() if self.split is not None and name.startswith(self.split) else nullcontext():
                result = super().linear(value, name, bias)
            if self.channel is not None and name == DOWN_51:
                result = result.clone()
                result[..., self.channel] = 0
            return result

    return Base


class Output(variants.Variant):
    """One sealed decoder class with an order, a schedule or a control of the v3 method."""

    skipped = head = None

    def linear(self, value, name, bias=False):
        if name == self.head:
            value = without_head(value)
        if self.control == "wrong-row" and name in self.slots and self.capture:
            # The witnesses are the same projections of row 1.
            super().linear(value[1:2], name, bias)
            self.capture = False
            try:
                result = super().linear(value, name, bias)
            finally:
                self.capture = True
        else:
            result = super().linear(value, name, bias)
        return result * 0 if name == self.skipped else result

    def block(self, x, positions, index):
        if self.control == "position-gap":
            positions = positions + (positions > 0)
        return super().block(x, positions, index)


def without_head(value):
    keep = torch.ones(value.shape[-1], dtype=value.dtype, device=value.device)
    keep[HEAD_INDEX * HEAD_WIDTH:(HEAD_INDEX + 1) * HEAD_WIDTH] = 0
    return value * keep


def parse(role):
    """(set, seed or control name, FP32 activations) of one role."""
    name, _, rest = role.partition("-")
    fp32 = role == "s" or name == "f" or rest.endswith("-fp32")
    rest = rest.removesuffix("-fp32")
    return name, int(rest) if name in ("a", "b", "d1", "d2", "f", "v") else rest or None, fp32


def make_order(role, backward):
    name, seed, _ = parse(role)
    if name in ("s", "v0", "control"):
        return None
    if name == "d2":
        # The tile formula of section 3.3 applies unchanged to the seeds of both campaigns.
        return Structural(seed, backward)
    return variants.Order(seed, backward)


def build(kind, role, arguments, options=None, channel=None):
    """One decoder output. arguments: configuration, weights, then what the sealed class takes after its dtype."""
    name, control, fp32 = parse(role)
    sealed = variants.CLASSES[kind]
    bases = (Output, sealed)
    if control in rules.BF16_ONLY or control == "one-channel":
        bases = (Output, sealed, edited_base(sealed.__mro__[1]))
    net = type("Pass" + sealed.__name__, bases, {})(*arguments[:2], torch.float32 if fp32 else torch.bfloat16,
                                                     *arguments[2:], **(options or {}))
    net.order = make_order(role, kind == "training")
    if net.order is not None and kind != "training":
        net.seed = rules.schedule(net.order.seed)
    if name != "control":
        return net
    net.control = control
    if control == "projection-skip":
        net.skipped = SKIPPED[kind]
    elif control == "one-head":
        net.head = HEAD[kind]
    elif control == "split-sum":
        net.split = ""
    elif control == "split-sum-one":
        net.split = LAYERS + "26."
    elif control == "one-channel":
        if channel is None:
            raise ValueError("the one-channel control needs the S base plane first")
        net.channel = channel
    elif control in ("lora-scale", "lora-negated", "lora-skip"):
        # The unadapted training policy has no residual.
        if net.slots and set(net.slots) != {LAYERS + suffix for suffix in spec.TARGETS}:
            raise ValueError(f"{control} edits all eight adapter targets, and this output has others")
        for suffix, (_, _, rank, alpha) in spec.TARGETS.items() if net.slots else ():
            slot = LAYERS + suffix
            a, b, scale = net.slots[slot]
            if control == "lora-scale":
                scale = alpha / rank
            elif control == "lora-negated":
                scale = -scale
            elif slot == DOWN_51:
                scale = 0.
            net.slots[slot] = a, b, scale
    elif control == "gradient-negated":
        if net.params and not set(FLIPPED) <= set(net.params):
            raise ValueError("this output lacks a factor whose gradient changes sign")
        for key in FLIPPED if net.params else ():
            net.params[key].register_hook(torch.neg)
    elif control == "kv-unquantized":
        if not net.mode.endswith("-q4kv"):
            raise ValueError("this mode has no Q4 KV quantization to omit")
        net.mode = net.mode.removesuffix("-q4kv") + "-bf16kv"
    elif control not in ("rope-bf16", "gate-detached", "position-gap", "wrong-row"):
        raise ValueError(f"unknown {kind} control {control}")
    return net


@contextmanager
def patched(net):
    """Route the shared functions of the sealed modules through one output's order, schedule or control."""
    order, sealed_rms = net.order, bf16.rms
    sealed_attention, sealed_frequencies = bf16.causal_attention, bf16.frequencies

    def rms(x, eps, weight=None, offset=0):
        rows, last = net.rows(x), x.ndim - 1
        inner = order.next("rms", x.shape[-1], x.device)
        permuted = None if weight is None else variants.take(weight, 0, inner)
        parts = [variants.take(part, last, inner) for part in ((x,) if rows is None else x.split(rows))]
        call = order.rms if isinstance(order, Structural) else sealed_rms
        return variants.restore(torch.cat([call(part, eps, permuted, offset) for part in parts]), last, inner)

    def attention(q, k, v, positions, window):
        if isinstance(order, Structural):
            steps = net.steps or [len(q)]
            size = rules.STRUCTURAL_QUERY_TILE
            lengths = [min(size, rows - start) for rows in steps for start in range(0, rows, size)]
        elif net.steps is None:
            return sealed_attention(q, k, v, positions, window)
        else:
            lengths = schedules.attention_tiles(net.seed, net.steps)
        return causal_prefixes(torch, q, k, v, positions, window, lengths)

    def frequencies(positions, dim, theta):
        rounded = sealed_frequencies(torch.ones(1, device=positions.device), dim, theta)[0].bfloat16()
        return torch.outer(positions.float(), rounded.float())

    replaced = {} if order is None else dict(rms=rms, causal_attention=attention)
    if net.control == "rope-bf16":
        replaced["frequencies"] = frequencies
    saved = [(module, name, getattr(module, name)) for module in MODULES for name in replaced if hasattr(module, name)]
    try:
        for module, name, _ in saved:
            setattr(module, name, replaced[name])
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


# --- The draft, with its rounding points as a parameter ------------------------------------------------------------


class Draft(draft.OriginalDraft):
    """The sealed draft equations with the activation dtype as a parameter.

    draft.OriginalDraft writes .bfloat16() at each rounding point. This class rounds to `dtype` at exactly those
    points, so V0 must reproduce the sealed bytes through it. The rounding of decoded INT4 weights belongs to the
    weight format and stays. The BF16 taps are exact inputs and stay.
    """

    def __init__(self, weights, tier, role, which):
        super().__init__(weights, tier)
        name, control, fp32 = parse(role)
        self.dtype = torch.float32 if fp32 else torch.bfloat16
        self.order = make_order(role, False)
        self.control = control if name == "control" else None
        if self.control not in (None, *rules.CONTROLS["draft"]):
            raise ValueError(f"unknown draft control {self.control}")
        self.which = which

    def scope(self, name, **options):
        return nullcontext() if self.order is None else self.order.scope(name, **options)

    def rows(self, value):
        return None

    def linear(self, value, module):
        if self.control == "one-head" and module == HEAD["draft"]:
            value = without_head(value)
        with self.scope(module):
            result = self.project(value, module)
        return result * 0 if self.control == "projection-skip" and module == SKIPPED["draft"] else result

    def project(self, value, module):
        n, k = self.logical[module + ".weight"][1]
        stored = self.weights.get(module + ".weight")
        if stored is not None and stored.dtype == torch.bfloat16:
            return F.linear(value.to(self.dtype), self.weight(module + ".weight").to(self.dtype))
        if self.tier == "int4":
            packed, scale, offset = [self.weight(module + part) for part in (".weight_packed", ".weight_scale", ".weight_offset")]
        elif self.tier == "nvfp4":
            packed, scale, multiplier = [self.weight(module + part) for part in (".weight", ".weight_scale", ".weight_scale_2")]
        else:
            raise ValueError("foreign draft projection")
        flat = value.reshape(-1, k).float()
        result = torch.empty((flat.shape[0], n), dtype=self.dtype, device=flat.device)
        for start in range(0, n, draft.ROW_TILE):
            stop = min(n, start + draft.ROW_TILE)
            codes = draft.unpack4(packed[start:stop])
            if self.tier == "int4":
                decoded = (codes.float().reshape(-1, k // 256, 256) + offset[start:stop].float().unsqueeze(-1))
                decoded = (decoded * scale[start:stop].float().unsqueeze(-1)).bfloat16().float()
                out = F.linear(flat, decoded.reshape(-1, k))
            else:
                decoded = draft.e2m1(codes).reshape(-1, k // 16, 16) * draft.e4m3(scale[start:stop]).unsqueeze(-1)
                out = F.linear(flat, decoded.reshape(-1, k)) * multiplier.float()
            result[:, start:stop] = out.to(self.dtype)
        return result.reshape(*value.shape[:-1], n)

    def norm(self, x, module):
        with self.scope(module):
            return super().norm(x, module)

    def convolve(self, x, state, module, stage):
        base = self.weight(module + ".base_kernel")[stage].float()
        state = state[:, stage].float()
        if self.control == "conv-group" and module == "layers.4.attention_conv":
            state = state.clone()
            state[..., CONV_GROUP] = state[..., CONV_GROUP + 1]
        coeff = state.repeat_interleave(16, dim=-1) + base[None, :, :]
        previous = F.pad(x[:-1].float(), (0, 0, 1, 0))
        if self.control == "no-previous-row" and module == "layers.3.mlp_conv":
            previous = previous * 0
        return (x.float() * coeff[:, 0] + previous * coeff[:, 1]).to(self.dtype)

    def taps(self, positions):
        """The synthetic BF16 tap rows. A context-row defect reads the tap of the row before."""
        if self.control == "context-row":
            positions = (positions - 1).clamp(min=0)
        row, tap, feature, modulus = inputs.TAPS[self.which]
        p = positions[:, None, None]
        layers = torch.tensor(draft_fmt.TAPS, dtype=torch.int64, device=positions.device)[None, :, None]
        f = torch.arange(draft_fmt.HIDDEN, dtype=torch.int64, device=positions.device)[None, None, :]
        return (((row*p + tap*layers + feature*f + (p*f) % modulus) % 257 - 128).float() / 128).bfloat16()

    def selector(self, hidden, logits, candidates, anchor):
        """The score table for given candidate IDs, on both the previous and the next token axis."""
        unary = logits.gather(1, candidates)
        senders = torch.cat((torch.full_like(candidates[:1], anchor), candidates[:-1]))
        pred = self.weight("candidate_selector.predecessor_codebook")[senders].float()
        succ = self.weight("candidate_selector.successor_codebook")[candidates].float()
        with self.scope("candidate_selector.scores"):
            edges = torch.bmm(pred * hidden[:, None, :], succ.transpose(1, 2))
        return (edges + unary[:, None, :]).flatten(1)

    def forward(self, case, embedding, heads, sealed):
        """The body once, then every target head. sealed: {head: candidate IDs of V0, or None while V0 itself runs}."""
        end, t = case["context_end"], case["block_rows"]
        start = max(0, end - draft_fmt.WINDOW + 1)
        device = draft.DEVICE
        context_pos = torch.arange(start, end, dtype=torch.int64, device=device)
        block_pos = torch.arange(end, end + t, dtype=torch.int64, device=device) + (self.control == "block-position")
        sample = torch.tensor([p - start for p in draft_fmt.context_positions(case)], device=device)
        context_fc = self.linear(self.taps(context_pos).flatten(1).to(self.dtype), "fc")
        context = self.norm(context_fc, "hidden_norm")
        report = {"context_fc": context_fc[sample], "context_norm": context[sample]}
        del context_fc
        ids = torch.tensor([case["anchor"], *([draft_fmt.MASK] * (t - 1))], dtype=torch.long, device=device)
        if isinstance(embedding, quant.QuantReference):
            x = embedding.embedding(ids)
        else:
            x = embedding.weight("model.language_model.embed_tokens.weight")[ids].to(self.dtype)
        report["raw_embeddings"] = x
        context_angles = draft.frequencies(context_pos, 128, 500000.)
        block_angles = draft.frequencies(block_pos, 128, 500000.)
        window = draft_fmt.WINDOW - (self.control == "window")
        visible = torch.cat((block_pos[:, None] - context_pos[None, :] < window,
                             torch.ones((t, t), dtype=torch.bool, device=device)), dim=1)
        for index in range(5):
            with self.scope(f"draft.layers.{index}", root=True):
                x = self.layer(x, index, context, sample, context_angles, block_angles, visible, report)
        rows = self.norm(x[1:], "norm")
        report["block_hidden"] = rows
        hidden = self.linear(rows, "candidate_selector.hidden_projection").float()
        report["selector_hidden"] = hidden
        outputs = {}
        for name, target in heads.items():
            with self.scope("lm_head", root=True):
                logits = target.linear(rows, "lm_head").float()
            # Stable lower-ID tie rule, then ascending numeric candidate order.
            own = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :draft_fmt.TOPK].sort(dim=-1).values
            graded = own if sealed[name] is None else sealed[name]
            outputs[name] = dict(raw_logits=logits, candidate_ids=own,
                                 selector_scores=self.selector(hidden, logits, graded, case["anchor"]),
                                 actual_selector_scores=self.selector(hidden, logits, own, case["anchor"]))
        return report, outputs

    def layer(self, x, index, context, sample, context_angles, block_angles, visible, report):
        layer, prefix, t = f"layers.{index}.", f"layer{index}_", len(x)
        a = layer + "self_attn."
        ctx_k = self.norm(self.linear(context, a + "k_proj").reshape(-1, 8, 128), a + "k_norm")
        report[prefix + "context_k_norm"] = ctx_k[sample].flatten(1)
        ctx_k = draft.neox(ctx_k, context_angles)
        ctx_v = self.linear(context, a + "v_proj").reshape(-1, 8, 128)
        report[prefix + "context_k_rope"] = ctx_k[sample].flatten(1)
        report[prefix + "context_v"] = ctx_v[sample].flatten(1)
        normed = self.norm(x, layer + "input_layernorm")
        conv = layer + "attention_conv"
        state = self.conv_state(normed, conv)
        h = self.convolve(normed, state, conv, 0)
        report[prefix + "attn_pre"] = h
        q = self.qk(h, a + "q", block_angles, 32, report, prefix + "q")
        k = self.qk(h, a + "k", block_angles, 8, report, prefix + "k")
        v = self.linear(h, a + "v_proj").reshape(t, 8, 128)
        keys = torch.cat((ctx_k, k)).transpose(0, 1).float()
        values = torch.cat((ctx_v, v)).transpose(0, 1).float()
        query = q.reshape(t, 8, 4, 128).transpose(0, 1).reshape(8, t * 4, 128).float()
        scores = torch.bmm(query, keys.transpose(1, 2)).mul_(128 ** -0.5).reshape(8, t, 4, -1)
        scores.masked_fill_(~visible[None, :, None, :], -math.inf)
        probs = scores.flatten(1, 2).softmax(-1)
        attn = torch.bmm(probs, values).reshape(8, t, 4, 128).transpose(0, 1).reshape(t, 4096).to(self.dtype)
        attn = self.linear(attn, a + "o_proj")
        attn = self.convolve(attn, state, conv, 1)
        report[prefix + "attn_post"] = attn
        x = x + attn
        normed = self.norm(x, layer + "post_attention_layernorm")
        conv = layer + "mlp_conv"
        state = self.conv_state(normed, conv)
        h = self.convolve(normed, state, conv, 0)
        report[prefix + "mlp_pre"] = h
        gate = F.silu(self.linear(h, layer + "mlp.gate_proj"))
        up = self.linear(h, layer + "mlp.up_proj")
        mlp = self.linear(gate * up, layer + "mlp.down_proj")
        mlp = self.convolve(mlp, state, conv, 1)
        report[prefix + "mlp_post"] = mlp
        x = x + mlp
        report[prefix + "residual"] = x
        return x


# --- Campaigns -----------------------------------------------------------------------------------------------------


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def floats(tensor):
    return tensor.float().cpu().numpy().astype("<f4", copy=False).tobytes()


class Seconds(dict):
    """Wall time of every role. A rehearsal uses it to predict a campaign."""

    def __init__(self):
        super().__init__()
        self.last = time.monotonic()

    def lap(self, role):
        now = time.monotonic()
        self[role], self.last = round(self.get(role, 0.) + now - self.last, 3), now


def same(sealed, data, label):
    """The child must reproduce sealed bytes before any other output counts."""
    sha = hashlib.sha256(data).hexdigest()
    if sha != schedules.quant.file_digest(sealed):
        raise ValueError(f"the rerun differs from the sealed reference: {label}")
    return sha


def training_output(role, config, weights, job, actions):
    """The supervised and GRPO updates of one role in the sealed layout, and the objectives that stopped."""
    prompt = job["token_ids"][:spec.CONDITIONS["prefix_length"]]
    values, reasons = {}, {}

    def decoder(adapted=True):
        return build("training", role, (config, weights), dict(adapted=adapted))

    net = decoder(False)
    with torch.no_grad(), patched(net):
        base = net.logits(prompt, 1)
    for objective, run in zip(spec.OBJECTIVES, (lambda net: training.supervised(net, job),
                                                lambda net: training.group(net, job, prompt, base, actions)), strict=True):
        net = decoder()
        try:
            with patched(net):
                values.update(run(net))
        except ValueError as error:
            if role in ("s", "v0"):
                raise
            # Section 3.2 refuses such a variant outright. A control records the missing objective (section 4.4).
            reasons[objective] = str(error)
    parts = []
    for key, item in spec.layout().items():
        array = values.pop(key, None)
        if array is not None and list(array.shape or (1,)) != item["shape"]:
            raise ValueError("wrong training layout")
        parts.append(bytes(4 * math.prod(item["shape"])) if array is None else array.tobytes())
    if values:
        raise ValueError("extra training output")
    return b"".join(parts), reasons


def policies(config, weights, job):
    """V0 and S, adapted and unadapted, in the order the sealed producer gives to actions()."""
    prompt, result = job["token_ids"][:spec.CONDITIONS["prefix_length"]], []
    with torch.no_grad():
        for role in ("v0", "s"):
            for adapted in (True, False):
                net = build("training", role, (config, weights), dict(adapted=adapted))
                with patched(net):
                    result.append(spec.support(net.logits(prompt, 1)[0].cpu().tolist()))
    return result


def training_campaign(plan, paths, out):
    request, which = plan["request"], plan["request"]["input"]
    sealed = Path(paths["sealed"]["training"])
    config, weights, _, _, _ = adapter.checkpoint(Path(paths["snapshot"]), plan["model"], plan["bf16_model"],
                                                  plan["source"]["revision"])
    loaded = torch.cuda.memory_allocated()
    manifest = json.loads((sealed / "manifest.json").read_bytes())
    job, actions = manifest["contract"], manifest["actions"]
    if job != spec.contract():
        raise ValueError("the sealed training contract changed")
    frozen = {name: weight._version for name, weight in weights.items()}
    reproduced, incomplete, passes = {}, {}, 0
    first = {}
    for role, name in (("s", "fp32"), ("v0", "bf16")):
        first[role], _ = training_output(role, config, weights, job, actions)
        reproduced[f"{name}.f32le"] = same(sealed / f"{name}.f32le", first[role], name)
        passes += 3
    if which == "second":
        job = inputs.training_contract("second")
        actions = spec.actions(policies(config, weights, job))  # Raises when fewer than four IDs exist.
        passes += 4
    seconds = Seconds()
    for role in rules.child_roles("training", "", which, "rehearsal" in request):
        print(f"{role} supervised and GRPO updates", flush=True)
        if which == "first" and role in first:
            data, reasons = first[role], {}
        else:
            data, reasons = training_output(role, config, weights, job, actions)
            passes += 3
        store(out / "raw" / role / "training.f32le", data)
        if reasons:
            incomplete[role] = reasons
        seconds.lap(role)
    if any(weight.requires_grad or weight.grad is not None or weight._version != frozen[name]
           for name, weight in weights.items()):
        raise ValueError("a training output modified the frozen base")
    return dict(reproduced=reproduced, incomplete=incomplete, contract=job, actions=actions), dict(
        seconds=seconds, passes=passes, tensor_count=len(weights), live_tensor_bytes=draft.live_bytes(weights), allocated_after_load_bytes=loaded)


HEAD_FILES = ("raw_logits", "candidate_ids", "selector_scores")


def write_draft(root, case, body, heads):
    shapes = draft_fmt.matrix_shapes(case)
    if set(body) != set(shapes) - set(HEAD_FILES):
        raise ValueError("incomplete draft output")
    for name, matrix in body.items():
        if list(matrix.shape) != shapes[name]:
            raise ValueError(f"wrong draft output {name}")
        store(root / draft_artifact.matrix_file(case, name), floats(matrix))
    for head, outputs in heads.items():
        axes, scores = draft_artifact.actual_selector_files(case)
        for name in HEAD_FILES:
            matrix = outputs[name]
            if list(matrix.shape) != shapes[name]:
                raise ValueError(f"wrong draft output {name}")
            data = matrix.cpu().numpy().astype("<i4", copy=False).tobytes() if name == "candidate_ids" else floats(matrix)
            store(root / head / draft_artifact.matrix_file(case, name), data)
        store(root / head / scores, floats(outputs["actual_selector_scores"]))
        own = outputs["candidate_ids"].cpu().tolist()
        senders = [[case["anchor"]] * draft_fmt.TOPK, *own[:-1]]
        store(root / head / axes, json.dumps(dict(senders=senders, receivers=own), separators=(",", ":")).encode() + b"\n")


def check_used(nets, targets):
    """All heads share the embedding of the first one, so only their own tensors are checked for each head.

    nets: {dtype: {head: network}}. Every stored target tensor must be used once per dtype.
    """
    own = {name for name in targets if name.startswith("lm_head.")}
    for group in nets.values():
        if not own or any(not own <= net.used for net in group.values()) or set().union(*(net.used for net in group.values())) != set(targets):
            raise ValueError("a draft campaign did not use every paired target tensor")


@torch.inference_mode()
def draft_campaign(plan, paths, out):
    request, which = plan["request"], plan["request"]["input"]
    config, targets, scalars, _ = draft.target_checkpoint(Path(paths["snapshot"]), plan["model"], plan["bf16_model"],
                                                         plan["source"]["revision"])
    tier = plan["draft"]["tier"]
    weights = draft.draft_checkpoint(Path(paths["draft"]), plan["draft"])
    loaded = torch.cuda.memory_allocated()
    pairs = controller.BODIES[request["build"]]
    nets, passes, reproduced = {}, 0, {}
    for dtype in (torch.bfloat16, torch.float32):
        nets[dtype] = {name: bf16.Reference(config, targets, dtype) if pair[1] == "bf16" else
                       quant.QuantReference(config, targets, dtype, pair[1], pair[2], scalars) for name, pair in pairs.items()}

    def run(role, cases, sealed, source):
        net = Draft(weights, tier, role, source)
        heads = nets[net.dtype]
        for case in cases:
            with patched(net):
                yield case, *net.forward(case, next(iter(heads.values())), heads, sealed[case["name"]])
        if net.used != set(weights):
            raise ValueError("a draft output did not use every draft tensor")

    # V0 on the first input, through the same class as every variant.
    pinned = {case["name"]: dict.fromkeys(pairs) for case in draft_fmt.CASES}
    for case, body, heads in run("v0", draft_fmt.CASES, pinned, "first"):
        write_draft(out / "check", case, body, heads)
        passes += 1
        for head in pairs:
            sealed = Path(paths["sealed"][head])
            for name in draft_fmt.matrix_shapes(case):
                file = draft_artifact.matrix_file(case, name)
                path = out / "check" / (f"{head}/{file}" if name in HEAD_FILES else file)
                reproduced[f"{head}/{file}"] = same(sealed / file, path.read_bytes(), f"{head}/{file}")
            pinned[case["name"]][head] = heads[head]["candidate_ids"]
    cases = inputs.draft_cases(which)
    if which == "second":
        # The first V0 run of the second input chooses the IDs that every other output scores.
        unset = {case["name"]: dict.fromkeys(pairs) for case in cases}
        for case, _, heads in run("v0", cases, unset, which):
            pinned[case["name"]] = {head: outputs["candidate_ids"] for head, outputs in heads.items()}
            passes += 1
    seconds = Seconds()
    for role in rules.child_roles("draft", "", which, "rehearsal" in request):
        print(f"{role} {request['build']}", flush=True)
        for case, body, heads in run(role, cases, pinned, which):
            write_draft(out / "raw" / role, case, body, heads)
            passes += 1
        seconds.lap(role)
        if role == "v0":
            # S and V0 have used both dtypes. A missing tensor must not wait for the last role.
            check_used(nets, targets)
    check_used(nets, targets)
    return dict(reproduced=reproduced, incomplete={}), dict(
        seconds=seconds, passes=passes, tensor_count=len(weights) + len(targets), allocated_after_load_bytes=loaded,
        live_tensor_bytes=draft.live_bytes(weights) + draft.live_bytes(targets))


@torch.inference_mode()
def adapter_campaign(plan, paths, out):
    request, which = plan["request"], plan["request"]["input"]
    sealed = Path(paths["sealed"]["adapter"])
    config, weights, scalars, _, _ = adapter.checkpoint(Path(paths["snapshot"]), plan["model"], plan["bf16_model"],
                                                       plan["source"]["revision"])
    fixture = adapter.fmt.DATA / "peft" / plan["adapter"]["origin"]
    factors, slots = adapter.load_factors(request, plan["adapter"], fixture)
    loaded, passes, reproduced, channel = torch.cuda.memory_allocated(), 0, {}, None

    def run(role, case):
        net = build("adapter", role, (config, weights, request["build"], request["mode"], scalars, dict(slots)), channel=channel)
        net.capture = True
        with patched(net):
            rows = net.forward(case)
        if set(net.witnesses) != set(slots) or net.used_slots != set(slots):
            raise ValueError("missing adapter witness")
        return rows, {adapter_artifact.witness_file(target, plane): matrix.tobytes()
                      for target, planes in net.witnesses.items() for plane, matrix in planes.items()}

    case = inputs.adapter_case("first")
    first = {}
    for role, tag in (("s", "shadow"), ("v0", "primary")):
        rows, first[role] = run(role, case)
        passes += 1
        for key, matrix in rows.items():
            name = f"{case['name']}.{key}.{tag}.f32le"
            reproduced[name] = same(sealed / name, matrix.tobytes(), name)
    for name, data in first["v0"].items():
        reproduced[name] = same(sealed / name, data, name)
    case, seconds = inputs.adapter_case(which), Seconds()
    for role in rules.child_roles("adapter", request["mode"], which, "rehearsal" in request):
        print(f"{role} {request['build']}/{request['mode']}", flush=True)
        if which == "first" and role in first:
            witnesses = first[role]
        else:
            _, witnesses = run(role, case)
            passes += 1
        if role == "s":
            plane = torch.frombuffer(bytearray(witnesses[adapter_artifact.witness_file(DOWN_51, "base")]), dtype=torch.float32)
            channel = int(plane.abs().argmax())
        for name, data in witnesses.items():
            store(out / "raw" / role / name, data)
        seconds.lap(role)
    return dict(reproduced=reproduced, incomplete={}, channel=channel), dict(
        seconds=seconds, passes=passes, tensor_count=len(weights), live_tensor_bytes=draft.live_bytes(weights), allocated_after_load_bytes=loaded)


CAMPAIGNS = dict(training=training_campaign, draft=draft_campaign, adapter=adapter_campaign)


def main(plan_file, paths_file, out):
    if (os.name != "nt" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_ACTIONS") != "true" or sys.byteorder != "little"):
        raise RuntimeError("manual Windows CUDA pass rule campaigns only")
    plan, paths = (json.loads(path.read_bytes()) for path in (plan_file, paths_file))
    policy, request = plan["policy"], plan["request"]
    if (controller.document(request, plan["source"]) != plan or torch.__version__ != "2.11.0+cu130"
            or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_allocator_backend() != "native"):
        raise RuntimeError("a pass rule campaign requires its exact plan and one native BF16 device")
    info = torch.cuda.get_device_properties(bf16.DEVICE)
    uuid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    if (uuid != policy["cudaDeviceUuid"] or uuid != os.environ["CUDA_VISIBLE_DEVICES"] or torch.cuda.current_device() != 0
            or request["build"] == "nvfp4" and torch.cuda.get_device_capability(bf16.DEVICE) < (12, 0)):
        raise RuntimeError("a pass rule campaign opened an unapproved GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy["childGpuCapBytes"] / info.total_memory, bf16.DEVICE)
    torch.cuda.reset_peak_memory_stats(bf16.DEVICE)
    child, result = CAMPAIGNS[request["kind"]](plan, paths, out)
    torch.cuda.synchronize()
    bf16.write(out / "child.json", dict(schema=controller.SCHEMA, request=request, **child))
    bf16.write(out / "device.json", dict(
        uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(), name=info.name,
        cuda=torch.version.cuda, torch=str(torch.__version__), total_bytes=info.total_memory,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(), **result))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
