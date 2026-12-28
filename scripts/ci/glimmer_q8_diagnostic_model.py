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

from scripts.ci import glimmer_adapter_reference_model as peft
from scripts.ci import glimmer_q8_diagnostic as contract
from scripts.ci import glimmer_quant_reference_model as quant
from scripts.ci.sensenova_loop_assets import write
from scripts.ci.glimmer_nvfp4_schedule import chunked_reference


class WeightOnly(quant.QuantReference):
    """Observe the selected stored projections in each diagnostic pass."""

    def matrix(self, name, rows):
        result = super().matrix(name, rows)
        if self.weights[name + ".weight"].dtype == torch.uint8:
            self.projected.add(name)
        return result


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


def schedule_phase(out, anchor, doc, cfg, weights, scalars, execution, info, uuid):
    """Run all unchanged teacher rows first, then replay only their row geometry."""
    request, adapter = doc["request"], doc["adapter"]
    build = request["build"]
    cases = contract.schedule.cases(build)
    factors, slots = {}, {}
    if adapter:
        factors, slots = peft.load_factors(request, adapter, peft.fmt.DATA / "peft" / "bf16")
    loaded = torch.cuda.memory_allocated()
    expected = {key for key in weights if key.startswith(("model.language_model.", "lm_head."))}
    passes = []
    for phase_name in contract.schedule.PASSES:
        for case in cases:
            geom = contract.schedule.geometry(case)
            for tag, dtype in (("primary", torch.bfloat16), ("shadow", torch.float32)):
                args = (cfg, weights, dtype, build, request["mode"], scalars)
                reference = peft.AdaptedReference(*args, slots) if slots else WeightOnly(*args)
                reference.projected = set()
                print(phase_name, case["name"], tag, flush=True)
                if phase_name == "full":
                    result = reference.forward(case)
                else:
                    with chunked_reference(quant, geom["chunks"], len(geom["head_rows"]), static_attention=True):
                        result = reference.forward(case)
                witnesses = sorted(reference.used_slots if slots else reference.projected)
                if (reference.used != expected or witnesses != (sorted(slots) if slots else contract.PACKED)
                        or set(result) != set(contract.raw.matrix_shapes(case))):
                    raise ValueError("incomplete schedule operands or outputs")
                for key, shape in contract.raw.matrix_shapes(case).items():
                    name = f"{case['name']}.{key}.{tag}.f32le"
                    peft.write_matrix(out / f"{phase_name}.{name}", result[key], shape)
                    if phase_name == "full" and result[key].tobytes() != (anchor / name).read_bytes():
                        raise ValueError("full teacher is not byte-identical to frozen anchor: " + name)
                passes.append([phase_name, case["name"], tag])
    torch.cuda.synchronize()
    execution.update(uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(),
                     name=info.name, total_bytes=info.total_memory, cuda=torch.version.cuda, passes=passes,
                     reduced_bf16=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                     loaded_bytes=loaded, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(), operator_witnesses=witnesses,
                     tensor_count=len(weights), live_tensor_bytes=sum(t.numel()*t.element_size() for t in weights.values()),
                     adapter_tensor_count=len(factors),
                     adapter_live_tensor_bytes=sum(t.numel()*t.element_size() for t in factors.values()))
    write(out / "execution.json", execution)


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
    cfg, weights, scalars, _, producer = peft.checkpoint(snapshot, doc["model"], base, source)
    execution = dict(producer=producer, mode=request["mode"], torch=str(torch.__version__),
                     tf32=torch.backends.cuda.matmul.allow_tf32, deterministic=torch.are_deterministic_algorithms_enabled())
    if "diagnostic" in request:
        return schedule_phase(out, plan_path.parent/"anchor", doc, cfg, weights, scalars, execution, info, uuid)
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
