# SPDX-License-Identifier: Apache-2.0
"""Independent guarded PyTorch serving equations over exact pinned PEFT factors."""
from __future__ import annotations

import json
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

from scripts.ci import glimmer_adapter_reference_formats as fmt
from scripts.ci import glimmer_adapter_reference_artifact as artifact
from scripts.ci import glimmer_adapter_reference as controller
from scripts.ci import glimmer_reference_model as bf16
from scripts.ci import glimmer_quant_reference_model as quant
from scripts.ci.sensenova_loop_assets import write


class AdaptedReference(quant.QuantReference):
    """Preserve the exact stored base projection and apply FP32 PEFT residuals."""

    def __init__(self, cfg, weights, dtype, build, mode, scalars, slots):
        super().__init__(cfg, weights, dtype, build, mode, scalars)
        self.slots = slots
        self.used_slots = set()
        self.capture = False
        self.witnesses = {}

    def linear(self, value, name, bias=False):
        base = super().linear(value, name, bias)
        if name not in self.slots:
            return base
        if bias:
            raise ValueError("logical adapter projection unexpectedly acquired a bias")
        a, b, scale = self.slots[name]
        # The packed base may quantize its input. The PEFT branch instead sees
        # the original input and performs both GEMMs and the addition in FP32.
        self.used_slots.add(name)
        flat_x = value.reshape(-1, value.shape[-1])
        flat_base = base.reshape(-1, base.shape[-1])
        result = torch.empty_like(flat_base)
        for first in range(0, flat_x.shape[0], quant.ROW_TILE):
            selected = slice(first, min(first+quant.ROW_TILE, flat_x.shape[0]))
            residual = F.linear(F.linear(flat_x[selected].float(), a), b) * scale
            adapted = (flat_base[selected].float() + residual).to(self.dtype)
            result[selected] = adapted
            if self.capture and name not in self.witnesses:
                self.witnesses[name] = {key: tensor[:1].float().cpu().numpy().astype("<f4", copy=True)
                                        for key, tensor in [("input", flat_x[selected]), ("base", flat_base[selected]), ("residual", residual), ("adapted", adapted)]}
        return result.reshape(base.shape)


def load_factors(request, adapter, fixture):
    manifest = json.loads((ROOT / fmt.MODEL_FILES).read_bytes())
    if fmt.binding(request["build"], adapter["origin"], adapter["adapter_digest"], manifest) != adapter:
        raise ValueError("adapter source changed before reference load")
    path = fixture / "adapter_model.safetensors"
    expected = fmt.expected_header()
    factors = {}
    with safe_open(path, framework="pt", device="cpu", backend="pread") as handle:
        if set(handle.keys()) != set(expected):
            raise ValueError("wrong reference adapter factor inventory")
        for name, (_, shape) in expected.items():
            tensor = handle.get_tensor(name)
            if tensor.dtype != torch.float32 or list(tensor.shape) != shape or not bool(torch.isfinite(tensor).all().item()) or not bool(tensor.any().item()):
                raise ValueError("invalid exact reference F32 adapter factor")
            factors[name] = tensor.to(bf16.DEVICE)
    slots = {target: (factors[slot["a_key"]], factors[slot["b_key"]], slot["scale"]) for target, slot in adapter["targets"].items()}
    return factors, slots


def checkpoint(snapshot, model, base, source):
    build = model["build"]
    if build != "bf16":
        return quant.checkpoint(snapshot, model, base, source)
    cfg = json.loads((snapshot / "config.json").read_bytes())
    if cfg != json.loads((fmt.DATA / "geometry.json").read_bytes())["publisher"]["bf16"]["config"]:
        raise ValueError("wrong exact BF16 target config")
    inventory = fmt.quant.expand("bf16")
    bindings = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    shards = {name for name in model["sha256"] if name.endswith(".safetensors")}
    if set(bindings) != set(inventory) or set(bindings.values()) != shards:
        raise ValueError("wrong BF16 checkpoint placement")
    for shard in shards:
        if fmt.quant.read_shard_header(snapshot / shard) != {name: inventory[name] for name, owner in bindings.items() if owner == shard}:
            raise ValueError("wrong BF16 checkpoint header")
    cfg, weights = bf16.checkpoint(snapshot, base)
    return cfg, weights, {}, {}, None


def write_matrix(path, matrix, shape):
    if list(matrix.shape) != shape or matrix.dtype.str != "<f4" or not np.isfinite(matrix).all():
        raise ValueError("invalid independent adapted matrix: " + path.name)
    with path.open("xb") as stream:
        stream.write(matrix.tobytes())


@torch.inference_mode()
def main(plan_path, snapshot, out, base_root, bf16_root, adapted_bf16_root):
    if (os.name != "nt" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_ACTIONS") != "true" or sys.byteorder != "little"):
        raise RuntimeError("manual Windows CUDA adapter reference only")
    plan = json.loads(plan_path.read_bytes())
    request, source, model, adapter = plan["request"], plan["source"]["revision"], plan["model"], plan["adapter"]
    policy = controller.exact_request(request, source)
    files, expected_model, expected_adapter = controller.closure(request)
    if (files, expected_model, expected_adapter, policy) != (plan["reference_files"], model, adapter, plan["policy"]):
        raise RuntimeError("adapter reference plan changed before device allocation")
    if torch.__version__ != "2.11.0+cu130" or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported() or torch.cuda.get_allocator_backend() != "native":
        raise RuntimeError("adapter reference requires one reviewed CUDA device")
    info = torch.cuda.get_device_properties(bf16.DEVICE)
    uuid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    cap = torch.cuda.get_device_capability(bf16.DEVICE)
    if (uuid != policy["cudaDeviceUuid"] or uuid != os.environ["CUDA_VISIBLE_DEVICES"] or torch.cuda.current_device() != 0
            or request["build"] == "nvfp4" and cap < (12, 0)):
        raise RuntimeError("adapter reference opened unapproved CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy["childGpuCapBytes"] / info.total_memory, bf16.DEVICE)
    torch.cuda.reset_peak_memory_stats(bf16.DEVICE)
    bindings = artifact.reference_bindings(request, base_root, bf16_root, adapted_bf16_root)
    base_model = fmt.bf16.pinned_build(json.loads((ROOT / fmt.MODEL_FILES).read_bytes()))
    cfg, weights, scalars, scalar_bits, producer = checkpoint(snapshot, model, base_model, source)
    fixture = fmt.DATA / "peft" / adapter["origin"]
    factors, slots = load_factors(request, adapter, fixture)
    loaded = torch.cuda.memory_allocated()
    primary = AdaptedReference(cfg, weights, torch.bfloat16, request["build"], request["mode"], scalars, slots)
    shadow = AdaptedReference(cfg, weights, torch.float32, request["build"], request["mode"], scalars, slots)
    rows, passes = [], 0
    for case in artifact.cases():
        print(f"adapted {request['build']}/{request['mode']} {case['name']} tokens={len(case['position_ids'])}", flush=True)
        primary.capture = case["name"] == fmt.CALIBRATION["witness_case"]
        expected = artifact.matrix_shapes(case)
        for tag, model_reference in [("primary", primary), ("shadow", shadow)]:
            result = model_reference.forward(case)
            if set(result) != set(expected):
                raise ValueError("missing adapted reference case outputs")
            for key, shape in expected.items():
                write_matrix(out / f"{case['name']}.{key}.{tag}.f32le", result[key], shape)
            passes += 1
        result = dict(case)
        for key, shape in expected.items():
            result[key] = artifact.matrix_record(out, request, case, key, shape, base_root, adapted_bf16_root)
        rows.append(result)
    if primary.used_slots != set(slots) or shadow.used_slots != set(slots) or primary.used != set(weights) or shadow.used != set(weights):
        raise ValueError("not every stored model and adapter operand was used in both reference equations")
    if set(primary.witnesses) != set(slots):
        raise ValueError("missing actual per-target PEFT residual witness")
    for target, shapes in fmt.witness_shapes().items():
        for plane, shape in shapes.items():
            write_matrix(out / artifact.witness_file(target,plane), primary.witnesses[target][plane], shape)
    witnesses = artifact.verify_witnesses(out, adapter, fixture)
    decisions = artifact.decisions(request, rows)
    conditions = dict(source_sha=source, dtype="bfloat16", shadow_dtype="float32", torch=str(torch.__version__), device=str(bf16.DEVICE),
                      device_uuid=uuid, tf32=False, teacher_forced=True, query_tile=bf16.TILE, output_row_tile=quant.ROW_TILE,
                      reference_script_sha256=artifact.quant.file_digest(Path(__file__)))
    torch.cuda.synchronize()
    write(out / "manifest.json", dict(schema=artifact.SCHEMA, request=request, model=model, adapter=adapter, sources=artifact.quant.source_metadata(),
                                      calibration=fmt.CALIBRATION, conditions=conditions, **bindings, q8_producer_identity=producer,
                                      nvfp4_scalar_bits=scalar_bits, cases=rows, witnesses=witnesses, decisions=decisions))
    write(out / "device.json", dict(uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(), name=info.name,
                                     cuda=torch.version.cuda, compute_capability=list(cap), total_bytes=info.total_memory,
                                     peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                     operator_witnesses=sorted(primary.used_slots),
                                     real=dict(passes=passes,tensor_count=len(weights),live_tensor_bytes=sum(t.numel()*t.element_size() for t in weights.values()),
                                               allocated_after_load_bytes=loaded, adapter_tensor_count=len(factors),
                                               adapter_live_tensor_bytes=sum(t.numel()*t.element_size() for t in factors.values()))))


if __name__ == "__main__":
    plan, snapshot, out, base_root, bf16_root, adapted = sys.argv[1:]
    main(Path(plan), Path(snapshot), Path(out), Path(base_root), Path(bf16_root), None if adapted == "none" else Path(adapted))
