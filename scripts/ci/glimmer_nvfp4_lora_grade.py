"""Guarded PyTorch child that grades the native capture of the NVFP4 LoRA layer check (SW-7687).

Every number comes from the locked arithmetic in glimmer_nvfp4_lora_steps.py, on the operands that native code exported.
This file adds only the first refused value of each native step, which section 11 asks to publish.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from uuid import UUID
import weakref

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from scripts.ci import glimmer_nvfp4_lora as tables
from scripts.ci import glimmer_nvfp4_lora_model as child
from scripts.ci import glimmer_nvfp4_lora_steps as check
from scripts.ci.sensenova_loop_assets import digest, write

quant, bf16 = child.quant, child.bf16


class Refusals:
    """Keep the first refused value of every captured tensor of a place. It changes no result.

    A tensor is recognized by its storage, so values that the check computes itself are never recorded.
    """

    def __init__(self, path):
        self.path, self.known, self.found = path, {}, []

    def name(self, tensor, name):
        self.known[tensor.untyped_storage().data_ptr()] = weakref.ref(tensor), name
        return tensor

    def reader(self, original):
        def make(q, folder, stem):
            read = original(q, folder, stem)
            return lambda key, width: self.name(read(key, width), f'{stem}.{key}')
        return make

    def test(self, original, kind):
        def run(*args):
            bad, value, limit = original(*args), *args[-2:]
            owner, name = self.known.get(value.untyped_storage().data_ptr(), (lambda: None, None))
            if owner() is not None and bool(bad.any()):
                at = int(bad.flatten().int().argmax())
                limits = limit if isinstance(limit, tuple) else (limit,)
                self.found.append(dict(test=kind, tensor=name, index=at, value=value.flatten()[at].item(),
                                       **dict(zip(('exact', 'bound'), (part.flatten()[at].item() for part in limits)))))
            return bad
        return run

    def install(self):
        check.reader = self.reader(check.reader)
        for kind in ('refused', 'outside', 'differs'):
            setattr(check, kind, self.test(getattr(check, kind), kind))

    def publisher(self, publish):
        """A value that differs from the rounded exact sum is ordinary, so only a place that fails keeps its records."""
        def run(adapter, place, result):
            publish(adapter, place, result)
            found, self.found = self.found, []
            if failing(result):
                with self.path.open('a', encoding='ascii') as stream:
                    stream.write(json.dumps(dict(adapter=adapter, place=place, first=found)) + '\n')
        return run


def failing(result):
    return any(bad for bad, _ in result['native'].values()) or any(row['native'] > row['permitted'] for row in result['rounding'].values())


def native_probe(folder, names):
    """The native attention of each probe block, in the order in which check_probe asks for it."""
    blocks = iter([(name, rows) for name in tables.PROBE for rows in tables.PROBE_ROWS])

    def attend(queries, *_):
        name, rows = next(blocks)
        data = bytearray((folder / f'{name}.{rows}').read_bytes())
        if len(queries) != rows or len(data) != 2*queries.numel():
            tables.fail(f'wrong probe output: {name} {rows}')
        value = torch.frombuffer(data, dtype=torch.bfloat16).to(quant.DEVICE).reshape(rows, -1)
        if not bool(value.isfinite().all()):
            tables.fail(f'nonfinite probe output: {name} {rows}')
        return names(value, f'probe {name}.{rows}')
    return attend


def probe_files(folder):
    names = {f'{name}.{rows}' for name in tables.PROBE for rows in tables.PROBE_ROWS}
    if {path.name for path in folder.iterdir()} != names:
        tables.fail('incomplete or unexpected probe output')
    return {name: digest(folder / name) for name in sorted(names)}


def grade(model, folders, captures, started, publish, names=lambda tensor, _: tensor):
    """Bind every captured file, call `started` once, and check the probe and every place.

    Returns {'files': digests}, or {'missing': kinds} before anything is graded if a kind of broken version has no required place.
    """
    cfg, weights, scalars = model
    ref, files, factors = quant.QuantReference(cfg, weights, torch.bfloat16, tables.BUILD, tables.MODE, scalars), {}, {}
    files['probe'] = probe_files(captures['probe'])
    for adapter in tables.ADAPTERS:
        slots = child.load_slots(folders[adapter], adapter)
        factors[adapter] = {place: slots[tables.name_of(*place)] for place in tables.targets(adapter)}
        files[adapter] = check.verify_files(captures[adapter], adapter)
        check.verify_finite(quant, captures[adapter], adapter)
        check.verify_chain(captures[adapter], adapter)
    missing = tables.missing({adapter: check.capture_facts(quant, ref, factors[adapter], adapter, captures[adapter]) for adapter in tables.ADAPTERS})
    if missing:
        return dict(missing=missing)
    started()
    check.check_probe(quant, native_probe(captures['probe'], names), publish)
    for adapter in tables.ADAPTERS:
        check.check_capture(quant, ref, factors[adapter], adapter, captures[adapter], publish)
    return dict(files=files)


@torch.inference_mode()
def main(plan_path, paths_path, out):
    if (os.name != 'nt' or os.environ.get('GITHUB_EVENT_NAME') != 'workflow_dispatch'
            or os.environ.get('GITHUB_ACTIONS') != 'true' or sys.byteorder != 'little'):
        raise RuntimeError('manual Windows CUDA grading only')
    plan, paths = json.loads(plan_path.read_bytes()), json.loads(paths_path.read_bytes())
    policy, device = plan['policies']['grading'], bf16.DEVICE
    if (torch.__version__ != '2.11.0+cu130' or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_allocator_backend() != 'native'):
        raise RuntimeError('grading requires the pinned PyTorch and one CUDA device')
    info = torch.cuda.get_device_properties(device)
    uuid, cap = 'GPU-' + str(UUID(bytes=bytes(info.uuid.bytes))), torch.cuda.get_device_capability(device)
    if uuid != policy['cudaDeviceUuid'] or uuid != os.environ['CUDA_VISIBLE_DEVICES'] or cap < (12, 0):
        raise RuntimeError('grading opened an unapproved GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy['childGpuCapBytes'] / info.total_memory, device)
    torch.cuda.reset_peak_memory_stats(device)
    cfg, weights, scalars, _, _ = quant.checkpoint(Path(paths['snapshot']), plan['model'], plan['bf16_model'], plan['source']['revision'])
    loaded, places = torch.cuda.memory_allocated(), {}
    refusals = Refusals(out / 'refused.jsonl')
    refusals.install()
    result = grade((cfg, weights, scalars), *({key: Path(value) for key, value in paths[name].items()} for name in ('adapters', 'captures')),
                   lambda: [child.mark(path, paths['run']) for path in (Path(paths['marker']), out / 'graded.json')],
                   refusals.publisher(child.publisher(out / 'places.jsonl', places)), refusals.name)
    if 'missing' in result:
        write(out / 'missing.json', result['missing'])
        return
    torch.cuda.synchronize()
    write(out / 'report.json', dict(schema=tables.SCHEMA, places=places, **result))
    write(out / 'device.json', dict(
        uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(), name=info.name, torch=str(torch.__version__),
        cuda=torch.version.cuda, compute_capability=list(cap), total_bytes=info.total_memory, tensor_count=len(weights),
        allocated_after_load_bytes=loaded, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    main(*(Path(arg) for arg in sys.argv[1:]))
