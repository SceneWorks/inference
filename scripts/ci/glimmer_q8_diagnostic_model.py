# SPDX-License-Identifier: Apache-2.0
"""Isolated Windows CUDA child for the Candle v4 weight-only diagnostic."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from scripts.ci import glimmer_adapter_reference_model as peft
from scripts.ci import glimmer_q8_diagnostic as contract
from scripts.ci import glimmer_quant_reference_model as quant
from scripts.ci.sensenova_loop_assets import write


class WeightOnly(quant.QuantReference):
    """Override only the 104 stored gate/up projections, keeping the exact Q8_0 decode."""

    def linear(self, value, name, bias=False):
        if name not in contract.PACKED:
            if self.weights[name + ".weight"].dtype != torch.bfloat16:
                raise ValueError("unexpected packed projection outside the v4 MLP expansions")
            return super().linear(value, name, bias)
        if (self.build != "candle_q8" or self.mode != contract.MODE or bias or value.dtype != self.dtype
                or self.weights[name + ".weight"].dtype != torch.uint8):
            raise ValueError("invalid Candle v4 projection")
        n, k = self.dense[name + ".weight"][1]
        flat = value.reshape(-1, k).float()
        if not bool(flat.isfinite().all().item()):
            raise ValueError("nonfinite projection input")
        output = torch.empty((flat.shape[0], n), device=value.device, dtype=self.dtype)
        for first in range(0, n, quant.ROW_TILE):
            rows = slice(first, min(first + quant.ROW_TILE, n))
            # Widen the original BF16 input exactly. Neither operand is rounded
            # before FP32 accumulation. Round the primary output once.
            output[:, rows] = F.linear(flat, self.matrix(name, rows)).to(self.dtype)
        self.projected.add(name)
        return output.reshape(*value.shape[:-1], n)


class AdaptedWeightOnly(peft.AdaptedReference, WeightOnly):
    """Apply the existing PEFT residual to the weight-only base via super().linear."""


def phase(out, request, cfg, weights, scalars, factors, slots):
    out.mkdir()
    loaded = torch.cuda.memory_allocated()
    model, extra = (AdaptedWeightOnly, (slots,)) if slots else (WeightOnly, ())
    primary, shadow = [model(cfg, weights, dtype, request["build"], request["mode"], scalars, *extra)
                       for dtype in (torch.bfloat16, torch.float32)]
    passes = 0
    for case in contract.raw.cases():
        print(f"{out.name} {case['name']} tokens={len(case['position_ids'])}", flush=True)
        expected = contract.raw.matrix_shapes(case)
        if slots:
            primary.capture = case["name"] == peft.fmt.CALIBRATION["witness_case"]
        for tag, reference in (("primary", primary), ("shadow", shadow)):
            reference.projected = set()
            result = reference.forward(case)
            if set(result) != set(expected) or sorted(reference.projected) != contract.PACKED:
                raise ValueError("incomplete diagnostic case or projection coverage")
            for key, shape in expected.items():
                peft.write_matrix(out / f"{case['name']}.{key}.{tag}.f32le", result[key], shape)
            passes += 1
    if primary.used != set(weights) or shadow.used != set(weights):
        raise ValueError("incomplete model operand coverage")
    real = dict(passes=passes, tensor_count=len(weights), allocated_after_load_bytes=loaded,
                live_tensor_bytes=sum(t.numel()*t.element_size() for t in weights.values()))
    if slots:
        if primary.used_slots != set(slots) or shadow.used_slots != set(slots) or set(primary.witnesses) != set(slots):
            raise ValueError("incomplete PEFT operand coverage")
        for target, shapes in peft.fmt.witness_shapes().items():
            for plane, shape in shapes.items():
                peft.write_matrix(out / contract.peft.witness_file(target, plane), primary.witnesses[target][plane], shape)
        real.update(adapter_tensor_count=len(factors),
                    adapter_live_tensor_bytes=sum(t.numel()*t.element_size() for t in factors.values()))
    torch.cuda.synchronize()
    return dict(real=real, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), projections=sorted(primary.projected),
                operator_witnesses=sorted(primary.used_slots if slots else primary.projected))


@torch.inference_mode()
def main(plan_path, snapshot, out):
    if os.name != "nt" or sys.byteorder != "little":
        raise RuntimeError("manual Windows CUDA diagnostic only")
    doc = contract.raw.read_json(plan_path)
    request, source, policy = doc["request"], doc["source"]["revision"], doc["policy"]
    contract.require_caller(os.environ, request, source)
    if (contract.plan(request, source) != doc
            or os.environ.get("GLIMMER_DIAGNOSTIC_PLAN_SHA256") != contract.quant.plan_sha256(doc)):
        raise RuntimeError("diagnostic plan differs from the exact hosted plan")
    if (torch.__version__ != "2.11.0+cu130" or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported() or torch.cuda.get_allocator_backend() != "native"):
        raise RuntimeError("diagnostic requires one reviewed CUDA device")
    info = torch.cuda.get_device_properties(peft.bf16.DEVICE)
    uuid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    if uuid != policy["cudaDeviceUuid"] or uuid != os.environ["CUDA_VISIBLE_DEVICES"] or torch.cuda.current_device() != 0:
        raise RuntimeError("diagnostic opened unapproved CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy["childGpuCapBytes"] / info.total_memory, peft.bf16.DEVICE)
    torch.cuda.reset_peak_memory_stats()
    base = peft.fmt.bf16.pinned_build(contract.raw.read_json(ROOT / peft.fmt.MODEL_FILES))
    cfg, weights, scalars, _, producer = quant.checkpoint(snapshot, doc["model"], base, source)
    execution = dict(producer=producer, mode=request["mode"], torch=str(torch.__version__),
                     tf32=torch.backends.cuda.matmul.allow_tf32, deterministic=torch.are_deterministic_algorithms_enabled())
    for step in ("base", "adapted"):
        factors = slots = None
        if step == "adapted":
            factors, slots = peft.load_factors(request, doc["adapter"], peft.fmt.DATA / "peft" / request["adapter_origin"])
        device = phase(out / step, request, cfg, weights, scalars, factors, slots)
        device.update(uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(),
                      name=info.name, total_bytes=info.total_memory, cuda=torch.version.cuda,
                      compute_capability=list(torch.cuda.get_device_capability(peft.bf16.DEVICE)))
        execution[step] = device
    write(out / "execution.json", execution)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
