"""Guarded independent diagnostic body. Uses only the sealed Torch equations."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapter_reference_model as adapted
from scripts.ci import glimmer_mlx_q8_retention as diag
from scripts.ci import glimmer_quant_reference_model as quant
from scripts.ci.sensenova_loop_assets import write
from safetensors import safe_open
import torch
import torch.nn.functional as F


class RetainedQuantReference(quant.QuantReference):
    """Use the same dense equation for one deliberately retained BF16 projection."""

    replacements = None

    def linear(self, value, name, bias=False):
        key = name + ".weight"
        if self.replacements is None or key not in self.replacements:
            return super().linear(value, name, bias)
        if bias or value.dtype != self.dtype:
            raise ValueError("unexpected retained decoder projection input")
        with safe_open(self.original / self.bindings[key], framework="pt", device="cpu", backend="pread") as shard:
            dense = shard.get_tensor(key)
            if dense.dtype != torch.bfloat16 or list(dense.shape) != self.replacements[key]:
                raise ValueError("wrong retained BF16 shape or dtype")
            # Exactly the ordinary dense teacher's one GEMM, preserving its token
            # geometry. One matrix lives on CUDA at a time; no merged package.
            result = F.linear(value, dense.to(quant.DEVICE).to(self.dtype))
        self.replaced.add(key)
        return result

    def embedding(self, tokens):
        key = "model.language_model.embed_tokens.weight"
        if self.replacements is None or key not in self.replacements:
            return super().embedding(tokens)
        shape = self.replacements[key]
        out = torch.empty((tokens.numel(), shape[1]), dtype=self.dtype, device=quant.DEVICE)
        # Gather only token rows on the host. Even this vocabulary matrix never
        # becomes a second resident CUDA embedding.
        with safe_open(self.original / self.bindings[key], framework="pt", device="cpu", backend="pread") as shard:
            dense = shard.get_tensor(key)
            if dense.dtype != torch.bfloat16 or list(dense.shape) != shape:
                raise ValueError("wrong retained BF16 embedding")
            for first in range(0, tokens.numel(), quant.EMBED_TILE):
                stop = min(first + quant.EMBED_TILE, tokens.numel())
                out[first:stop] = dense[tokens[first:stop].cpu()].to(quant.DEVICE, dtype=self.dtype)
        self.replaced.add(key)
        return out


class DiagnosticReference(adapted.AdaptedReference, RetainedQuantReference):
    """Reuse the exact PEFT epilogue over either unchanged or retained base."""


def run_cases(raw, name, cfg, weights, scalars, slots, original=None, replacements=None):
    count, visited = 0, set()
    build = "bf16" if name == "bf16" else "mlx_q8"
    expected = {key for key in (replacements or {}) if key.startswith(diag.fmt.LANGUAGE) or key in
                ("lm_head.weight", "model.language_model.embed_tokens.weight")}
    bindings = json.loads((original/"model.safetensors.index.json").read_bytes())["weight_map"] if original is not None else None
    for state in diag.STATES:
        for tag, dtype in (("primary", torch.bfloat16), ("shadow", torch.float32)):
            for case_name, case in diag.cases().items():
                active = slots if state == "adapted" else {}
                reference = DiagnosticReference(cfg, weights, dtype, build, "native-bf16kv", scalars, active)
                reference.original, reference.bindings, reference.replacements = original, bindings, replacements
                reference.replaced = set()
                rows = reference.forward(case)
                shapes = diag.quant_artifact.matrix_shapes(case)
                if set(rows) != set(shapes) or reference.used_slots != set(active) or reference.replaced != expected:
                    raise ValueError("incomplete exact case, adapter or retained family execution")
                for key, matrix in rows.items():
                    adapted.write_matrix(diag.row_file(raw, name, state, tag, case_name, key), matrix, shapes[key])
                visited |= reference.replaced
                count += 1
                del reference, rows
                torch.cuda.synchronize()
                print(f"diagnostic {name} {state} {tag} {case_name} complete", flush=True)
    return count, visited


def counters(weights):
    return dict(tensor_count=len(weights), live_bytes=sum(t.numel()*t.element_size() for t in weights.values()),
                allocated=torch.cuda.memory_allocated())


def peak():
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())


def release_stage():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


@torch.inference_mode()
def main(plan_path, original, packed, raw):
    document = diag.quant_artifact.read_json(plan_path)
    request, source, policy = document["request"], document["source"]["revision"], document["policy"]
    diag.require_caller(os.environ, request, source)
    if (os.name != "nt" or sys.byteorder != "little" or not raw.is_dir() or any(raw.iterdir())
            or diag.plan(request, source) != document
            or diag.oracle.plan_sha256(document) != os.environ.get("GLIMMER_Q8_RETENTION_PLAN_SHA256")):
        raise ValueError("diagnostic body requires exact manual plan and empty run-owned rows directory")
    if (torch.__version__ != "2.11.0+cu130" or torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0
            or not torch.cuda.is_bf16_supported() or torch.cuda.get_allocator_backend() != "native"):
        raise ValueError("unexpected CUDA or Torch device")
    info = torch.cuda.get_device_properties(quant.DEVICE)
    uuid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    if uuid != policy["cudaDeviceUuid"] or uuid != os.environ["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("wrong requested registered physical CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy["childGpuCapBytes"]/info.total_memory, quant.DEVICE)
    torch.cuda.reset_peak_memory_stats()
    fixture = diag.fmt.DATA / "peft" / "bf16"
    factors, slots = adapted.load_factors(request, document["adapter"], fixture)
    idle = torch.cuda.memory_allocated()
    stages, passes = {}, {}

    cfg, weights, scalars, _, _ = adapted.checkpoint(original, document["bf16_model"], document["bf16_model"], source)
    stages["bf16"] = counters(weights)
    passes["bf16"], _ = run_cases(raw, "bf16", cfg, weights, scalars, slots)
    del cfg, weights, scalars
    stages["bf16"].update(peak())
    stages["bf16"]["after_release"] = release_stage()
    if stages["bf16"]["after_release"] > idle + diag.RELEASE_WORKSPACE_BYTES:
        raise ValueError("BF16 resident checkpoint survived release before Q8 staging")

    torch.cuda.reset_peak_memory_stats()
    cfg, weights, scalars, _, _ = adapted.checkpoint(packed, document["model"], document["bf16_model"], source)
    stages["q8"] = counters(weights)
    passes["q8"], _ = run_cases(raw, "q8", cfg, weights, scalars, slots)
    stages["q8"].update(peak())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    passes["retained"], visited = run_cases(raw, "retained", cfg, weights, scalars, slots,
                                           original, document["retained_tensors"])
    retained_peak = peak()
    del cfg, weights, scalars
    stages["q8"]["after_release"] = release_stage()
    torch.cuda.synchronize()
    write(raw/"device.json", dict(uuid=uuid, visible=torch.cuda.device_count(), ordinal=torch.cuda.current_device(),
                                 name=info.name, total_bytes=info.total_memory, torch=str(torch.__version__), cuda=torch.version.cuda,
                                 compute_capability=list(torch.cuda.get_device_capability(quant.DEVICE)), allocator=torch.cuda.get_allocator_backend(),
                                 tf32=torch.backends.cuda.matmul.allow_tf32,
                                 deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                 bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                                 peak_allocated_bytes=max(x["peak_allocated_bytes"] for x in (*stages.values(), retained_peak)),
                                 peak_reserved_bytes=max(x["peak_reserved_bytes"] for x in (*stages.values(), retained_peak)), retained_peak=retained_peak,
                                 adapter_tensor_count=len(factors), adapter_live_bytes=sum(t.numel()*t.element_size() for t in factors.values()),
                                 idle_allocated=idle, stages=stages, passes=passes, retained_text_tensors=sorted(visited)))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
