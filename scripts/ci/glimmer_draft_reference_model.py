# SPDX-License-Identifier: Apache-2.0
"""Independent eager DFlash2 equations over the original pinned assistant weights.

The full trained noncausal block reads a separately encoded committed context. This
implements the pinned publisher DFlash2 equations with PyTorch, without the native
runtime. Frozen deterministic taps isolate the body from the target decoder. The raw
target input embedding and unscaled, uncapped output head use the actual paired build.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

from scripts.ci import glimmer_draft_reference_formats as fmt
from scripts.ci import glimmer_draft_reference_artifact as artifact
from scripts.ci import glimmer_quant_reference_formats as quant_fmt
from scripts.ci import glimmer_draft_reference as controller
from scripts.ci.glimmer_quant_reference_model import QuantReference, checked_tensor, unpack4, e2m1, e4m3
from scripts.ci.glimmer_reference_model import Reference, DEVICE, rms, frequencies, neox
from scripts.ci.sensenova_loop_assets import write

ROW_TILE = 256
EPS = 1e-5


def target_checkpoint(snapshot, target, base, source):
    build = target["build"]
    cfg = json.loads((snapshot / "config.json").read_bytes())
    producer = None
    if build in ("mlx_q8", "candle_q8"):
        producer = quant_fmt.verify_q8_documents(build, json.loads((snapshot / "PRECISION.json").read_bytes()),
            json.loads((snapshot / "SOURCE_REVISION.json").read_bytes()), cfg, base, target)
        quant_fmt.verify_q8_producer(producer, source, target)
    elif cfg != json.loads((quant_fmt.DATA / "geometry.json").read_bytes())["publisher"][build]["config"]:
        raise ValueError("wrong exact Glimmer target configuration")
    if build == "bf16":
        inventory = quant_fmt.expand(build)
        bindings = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
        if set(bindings) != set(inventory):
            raise ValueError("incomplete BF16 target index")
    else:
        inventory = quant_fmt.expected_headers(build)
        bindings, _ = quant_fmt.check_headers(snapshot, target)
    needed = {name: shape for name, shape in inventory.items()
              if name.startswith(("model.language_model.embed_tokens.", "lm_head."))}
    if not needed:
        raise ValueError("missing paired target embedding and LM head")
    weights, scalars = {}, {}
    for shard in sorted({bindings[name] for name in needed}):
        if shard not in target["sha256"]:
            raise ValueError("target head shard is outside the pinned release")
        if build == "bf16" and quant_fmt.read_shard_header(snapshot / shard) != {
                k: inventory[k] for k, name in bindings.items() if name == shard}:
            raise ValueError("wrong BF16 target shard geometry")
        with safe_open(snapshot / shard, framework="pt", device="cpu", backend="pread") as handle:
            for name, geometry in needed.items():
                if bindings[name] != shard:
                    continue
                tensor = checked_tensor(name, handle.get_tensor(name), *geometry, build)
                if geometry[0] == "F32":
                    value = float(tensor.item())
                    if not math.isfinite(value) or value <= 0 or not np.finfo(np.float32).tiny <= 1 / value <= np.finfo(np.float32).max:
                        raise ValueError(f"invalid target global scale: {name}")
                    scalars[name] = value
                weights[name] = tensor.to(DEVICE)
    if set(weights) != set(needed):
        raise ValueError("incomplete raw target operand inventory")
    return cfg, weights, scalars, producer


def draft_checkpoint(snapshot, model):
    expected = fmt.check_draft_headers(snapshot, model)
    weights = {}
    tier = model["tier"]
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu", backend="pread") as handle:
        if set(handle.keys()) != set(expected):
            raise ValueError("wrong original draft tensor keys")
        for name, geometry in expected.items():
            tensor = checked_tensor(name, handle.get_tensor(name), *geometry, tier)
            if geometry[0] == "F32":
                value = float(tensor.item())
                if not math.isfinite(value) or value <= 0 or not np.finfo(np.float32).tiny <= 1 / value <= np.finfo(np.float32).max:
                    raise ValueError(f"invalid draft global scale: {name}")
            weights[name] = tensor.to(DEVICE)
    if sum(w.numel() * w.element_size() for w in weights.values()) != model["live_tensor_bytes"]:
        raise ValueError("incorrect draft resident source bytes")
    return weights


class OriginalDraft:
    def __init__(self, weights, tier):
        self.weights, self.tier = weights, tier
        self.used = set()
        self.logical = fmt.expected_draft("bf16")

    def weight(self, name):
        self.used.add(name)
        return self.weights[name]

    def linear(self, value, module):
        n, k = self.logical[module + ".weight"][1]
        weight = self.weights.get(module + ".weight")
        if weight is not None and weight.dtype == torch.bfloat16:
            return F.linear(value, self.weight(module + ".weight"))
        # Fractional INT4 reconstructs trained BF16 weights. ModelOpt W4A16
        # decodes E2M1 times E4M3 per group and applies the global after the dot.
        if self.tier == "int4":
            packed, scale, offset = [self.weight(module + part) for part in (".weight_packed", ".weight_scale", ".weight_offset")]
        elif self.tier == "nvfp4":
            packed, scale, multiplier = [self.weight(module + part) for part in (".weight", ".weight_scale", ".weight_scale_2")]
        else:
            raise ValueError("foreign draft projection")
        flat = value.reshape(-1, k).float()
        result = torch.empty((flat.shape[0], n), dtype=torch.bfloat16, device=DEVICE)
        for start in range(0, n, ROW_TILE):
            stop = min(n, start + ROW_TILE)
            codes = unpack4(packed[start:stop])
            if self.tier == "int4":
                decoded = (codes.float().reshape(-1, k // 256, 256) + offset[start:stop].float().unsqueeze(-1))
                decoded = (decoded * scale[start:stop].float().unsqueeze(-1)).bfloat16().float()
                out = F.linear(flat, decoded.reshape(-1, k))
            else:
                decoded = e2m1(codes).reshape(-1, k // 16, 16) * e4m3(scale[start:stop]).unsqueeze(-1)
                out = F.linear(flat, decoded.reshape(-1, k)) * multiplier.float()
            result[:, start:stop] = out.bfloat16()
        return result.reshape(*value.shape[:-1], n)

    def norm(self, x, module):
        return rms(x, EPS, self.weight(module + ".weight"))

    def conv_state(self, x, module):
        return self.linear(x, module + ".kernel_projection").reshape(len(x), 2, 2, fmt.HIDDEN // 16)

    def convolve(self, x, state, module, stage):
        base = self.weight(module + ".base_kernel")[stage].float()
        coeff = state[:, stage].float().repeat_interleave(16, dim=-1) + base[None, :, :]
        previous = F.pad(x[:-1].float(), (0, 0, 1, 0))
        return (x.float() * coeff[:, 0] + previous * coeff[:, 1]).bfloat16()

    def qk(self, x, module, angles, heads, report, name):
        projected = self.linear(x, module + "_proj").reshape(len(x), heads, 128)
        normalized = self.norm(projected, module + "_norm")
        rotated = neox(normalized, angles)
        report[name + "_norm"] = normalized.flatten(1)
        report[name + "_rope"] = rotated.flatten(1)
        return rotated

    def forward(self, case, target):
        end, t = case["context_end"], case["block_rows"]
        start = max(0, end - fmt.WINDOW + 1)
        context_pos = torch.arange(start, end, dtype=torch.int64, device=DEVICE)
        block_pos = torch.arange(end, end + t, dtype=torch.int64, device=DEVICE)
        sample = torch.tensor([p - start for p in fmt.context_positions(case)], device=DEVICE)
        # Five independently defined post-layer tap fixtures in the exact configured
        # ordering. This is deliberately not a target decoder trace.
        p = context_pos[:, None, None]
        layers = torch.tensor(fmt.TAPS, dtype=torch.int64, device=DEVICE)[None, :, None]
        f = torch.arange(fmt.HIDDEN, dtype=torch.int64, device=DEVICE)[None, None, :]
        taps = (((17*p + 31*layers + 13*f + (p*f) % 97) % 257 - 128).float() / 128).bfloat16()
        context_fc = self.linear(taps.flatten(1), "fc")
        del taps
        context = self.norm(context_fc, "hidden_norm")
        report = {"context_fc": context_fc[sample], "context_norm": context[sample]}
        del context_fc
        ids = torch.tensor([case["anchor"], *([fmt.MASK] * (t - 1))], dtype=torch.long, device=DEVICE)
        if isinstance(target, QuantReference):
            x = target.embedding(ids)
        else:
            x = target.weight("model.language_model.embed_tokens.weight")[ids]
        report["raw_embeddings"] = x
        context_angles = frequencies(context_pos, 128, 500000.)
        block_angles = frequencies(block_pos, 128, 500000.)
        visible = torch.cat((block_pos[:, None] - context_pos[None, :] < fmt.WINDOW,
                             torch.ones((t, t), dtype=torch.bool, device=DEVICE)), dim=1)
        for index in range(5):
            layer, prefix = f"layers.{index}.", f"layer{index}_"
            a = layer + "self_attn."
            # Context K/V are projections of the same FC/norm context for every layer.
            ctx_k = self.norm(self.linear(context, a + "k_proj").reshape(-1, 8, 128), a + "k_norm")
            report[prefix + "context_k_norm"] = ctx_k[sample].flatten(1)
            ctx_k = neox(ctx_k, context_angles)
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
            attn = torch.bmm(probs, values).reshape(8, t, 4, 128).transpose(0, 1).reshape(t, 4096).bfloat16()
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
        rows = self.norm(x[1:], "norm")
        report["block_hidden"] = rows
        logits = target.linear(rows, "lm_head").float()
        report["raw_logits"] = logits
        # Stable lower-ID tie rule, then ascending numeric candidate order.
        candidates = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :fmt.TOPK].sort(dim=-1).values
        report["candidate_ids"] = candidates
        unary = logits.gather(1, candidates)
        senders = torch.cat((torch.full_like(candidates[:1], case["anchor"]), candidates[:-1]))
        selector = self.linear(rows, "candidate_selector.hidden_projection").float()
        pred = self.weight("candidate_selector.predecessor_codebook")[senders].float()
        succ = self.weight("candidate_selector.successor_codebook")[candidates].float()
        edges = torch.bmm(pred * selector[:, None, :], succ.transpose(1, 2))
        report["selector_hidden"] = selector
        report["selector_scores"] = (edges + unary[:, None, :]).flatten(1)
        return report


def live_bytes(weights):
    return sum(x.numel() * x.element_size() for x in weights.values())


def main(plan_file, target_snapshot, draft_snapshot, out):
    if (os.name != "nt" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_ACTIONS") != "true" or sys.byteorder != "little"):
        raise RuntimeError("manual Windows CUDA DFlash2 reference only")
    plan = json.loads(plan_file.read_bytes())
    request = plan["request"]
    source = plan["source"]["revision"]
    controller.require_manual(os.environ, request, source)
    controller.require_checkout(os.environ)
    if controller.plan(request, source) != plan:
        raise RuntimeError("draft reference child plan changed after guarded admission")
    policy = controller.POLICIES[request["policy"]]
    if plan["policy"] != policy or artifact.file_digest(Path(__file__)) != plan["reference_script_sha256"]:
        raise RuntimeError("draft equation source or policy differs after admission")
    if (torch.__version__ != "2.11.0+cu130" or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported() or torch.cuda.get_allocator_backend() != "native"):
        raise RuntimeError("draft reference requires exact PyTorch and one native CUDA device")
    info = torch.cuda.get_device_properties(DEVICE)
    uuid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    if (uuid != policy["cudaDeviceUuid"] or uuid != os.environ["CUDA_VISIBLE_DEVICES"] or torch.cuda.current_device() != 0):
        raise RuntimeError("wrong physically admitted CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(min(1., policy["childGpuCapBytes"] / info.total_memory), DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    cfg, target_weights, scalars, producer = target_checkpoint(target_snapshot, plan["target"], plan["bf16_model"], request["source_sha"])
    draft_weights = draft_checkpoint(draft_snapshot, plan["draft"])
    target = (Reference(cfg, target_weights, torch.bfloat16) if request["build"] == "bf16" else
              QuantReference(cfg, target_weights, torch.bfloat16, request["build"], request["mode"], scalars))
    draft = OriginalDraft(draft_weights, request["draft_tier"])
    loaded = torch.cuda.memory_allocated()
    cases = []
    for case in fmt.CASES:
        print(f"{request['build']}/{request['mode']} {case['name']}", flush=True)
        matrices = draft.forward(case, target)
        shapes = fmt.matrix_shapes(case)
        if set(matrices) != set(shapes):
            raise ValueError("incomplete DFlash2 reference output")
        for name, matrix in matrices.items():
            if matrix.device != DEVICE or list(matrix.shape) != shapes[name] or not bool(matrix.isfinite().all()):
                raise ValueError(f"invalid draft reference output: {name}")
            path = out / artifact.matrix_file(case, name)
            array = matrix.cpu().numpy().astype("<i4", copy=False) if name == "candidate_ids" else matrix.float().cpu().numpy().astype("<f4", copy=False)
            with path.open("xb") as stream:
                stream.write(array.tobytes())
        cases.append(artifact.case_record(out, case))
        del matrices
    if draft.used != set(draft_weights) or target.used != set(target_weights):
        raise ValueError("reference did not use every original draft and paired target operand")
    torch.cuda.synchronize()
    write(out / "manifest.json", dict(schema=artifact.SCHEMA, request=request, target=plan["target"], draft=plan["draft"],
          cases=cases, inputs=artifact.input_contract(), numeric_limits=fmt.LIMITS, q8_producer_identity=producer,
          reference_script_sha256=plan["reference_script_sha256"]))
    write(out / "device.json", dict(uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(),
          name=info.name, cuda=torch.version.cuda, torch=str(torch.__version__), tf32=False,
          total_bytes=info.total_memory, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
          peak_reserved_bytes=torch.cuda.max_memory_reserved(), allocated_after_load_bytes=loaded,
          completed_cases=[case["name"] for case in fmt.CASES], draft_keys=sorted(draft.used), target_keys=sorted(target.used),
          draft_live_tensor_bytes=live_bytes(draft_weights), target_live_tensor_bytes=live_bytes(target_weights)))


if __name__ == "__main__":
    with torch.inference_mode():
        main(*(Path(arg) for arg in sys.argv[1:]))
