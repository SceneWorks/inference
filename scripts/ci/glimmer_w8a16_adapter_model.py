"""Private, guarded CUDA replay of the observed window operands with the frozen PEFT factors."""
import hashlib
import os
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.ci import glimmer_adapter_reference_model as original
from scripts.ci import glimmer_native as native
from scripts.ci import glimmer_w8a16_adapter as test
from scripts.ci.sensenova_loop_assets import digest, write


def sha(a):
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def diff(a, b):
    # Bitwise counts include the sign of zero. Error magnitudes use actual values.
    bits = np.uint16 if a.itemsize == 2 else np.uint32
    unequal = a.view(bits) != b.view(bits)
    def wide(t):
        return (t.astype(np.uint32) << 16).view('<f4') if bits == np.uint16 else t
    delta = np.abs(wide(a) - wide(b))
    if not np.isfinite(delta).all():
        raise ValueError('nonfinite PEFT comparison')
    return dict(changed=int(unequal.sum()), max_abs=float(delta.max()),
                first_row=int(unequal.any(1).argmax()) if unequal.any() else None,
                predictor_changed=int(unequal[-7:].sum()), predictor_max_abs=float(delta[-7:].max()))


def compare(folder, inputs, key, width, factors):
    a, b, scale = factors
    base = np.fromfile(folder / f'{key}.base.bf16', dtype='<u2').reshape(test.N, width)
    base_cuda = torch.from_numpy(base).view(torch.bfloat16).to('cuda')
    residual = np.empty((test.N, width), dtype='<f4')
    adapted = np.empty_like(base)
    pairs = {}
    # The reference passes source A[rank,K], B[N,rank] directly to F.linear.
    # A double transpose around contiguous() matches the native packed strides.
    for label in test.ARMS:
        def physical(t):
            return t if label.endswith('view') else t.t().contiguous().t()
        wa, wb = physical(a), physical(b)
        lengths = test.ORACLE if label.startswith('scheduled') else test.CHUNKS
        start = 0
        for count in lengths:
            span = slice(start, start + count)
            value = F.linear(F.linear(inputs[span].float(), wa), wb) * scale
            rounded = (base_cuda[span].float() + value).bfloat16()
            residual[span] = value.cpu().numpy()
            adapted[span] = rounded.view(torch.uint16).cpu().numpy()
            start += count
        if start != test.N:
            raise ValueError('incomplete teacher row coverage')
        comparisons = {}
        for arm in (test.ARMS if label == 'scheduled-view' else (label,)):
            observed = np.fromfile(folder / f'{arm}.{key}.f32le', dtype='<f4').reshape(test.N, width)
            rounded = np.empty_like(base)
            for first in range(0, test.N, original.quant.ROW_TILE):
                span = slice(first, first + original.quant.ROW_TILE)
                added = base_cuda[span].float() + torch.from_numpy(observed[span]).to('cuda')
                rounded[span] = added.bfloat16().view(torch.uint16).cpu().numpy()
            if sha(rounded) != (folder / f'{arm}.{key}.sha256').read_bytes().hex():
                raise ValueError('native BF16 add does not bind its observed base and FP32 residual')
            comparisons[arm] = dict(residual=diff(observed, residual), adapted=diff(rounded, adapted))
        pairs[label] = dict(residual=sha(residual), adapted=sha(adapted), comparisons=comparisons)
    return pairs


@torch.inference_mode()
def main(plan_path, fixture, folder, report):
    if (os.name != 'nt' or os.environ.get('GITHUB_EVENT_NAME') != 'workflow_dispatch'
            or os.environ.get('GITHUB_ACTIONS') != 'true' or sys.byteorder != 'little'):
        raise RuntimeError('manual Windows CUDA adapter diagnostic only')
    doc = native.quant_art.read_json(plan_path)
    source = doc['source']['revision']
    native.require_caller('adapter', os.environ, doc['request'], source)
    native.require_checkout('adapter', doc, os.environ)
    if (original.quant.ROW_TILE != test.ORACLE[0] or doc.get(test.FIELD) != test.geometry() or native.plan('adapter', doc['request'], source) != doc
            or fixture != original.fmt.DATA / 'peft' / 'bf16' or report.exists()):
        raise ValueError('wrong exact W8A16 plan, fixture or output')
    prior = test.files(folder)
    if (torch.__version__ != '2.11.0+cu130' or torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0
            or torch.cuda.get_allocator_backend() != 'native' or not torch.cuda.is_bf16_supported()):
        raise ValueError('wrong adapter control CUDA environment')
    info = torch.cuda.get_device_properties(0)
    uid = 'GPU-' + str(UUID(bytes=bytes(info.uuid.bytes)))
    if uid != doc['policy']['cudaDeviceUuid'] or uid != os.environ['CUDA_VISIBLE_DEVICES']:
        raise ValueError('foreign adapter observer device')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(test.EXTRA_BYTES / info.total_memory, 0)
    torch.cuda.reset_peak_memory_stats()
    factors, slots = original.load_factors(doc['request'], doc['adapter'], fixture)
    loaded = sum(t.numel()*t.element_size() for t in factors.values())
    inputs = np.fromfile(folder / 'x.bf16', dtype='<u2').reshape(test.N, 6656)
    inputs = torch.from_numpy(inputs).view(torch.bfloat16).to('cuda')
    results = {key: compare(folder, inputs, key, width,
                            slots[f'model.language_model.layers.0.self_attn.{key}_proj'])
               for key, width in test.SITES.items()}
    torch.cuda.synchronize()
    if test.files(folder) != prior:
        raise ValueError('changed native observations')
    device = dict(torch=str(torch.__version__), uuid=uid, ordinal=torch.cuda.current_device(),
                  tf32=torch.backends.cuda.matmul.allow_tf32,
                  reduced_bf16=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                  deterministic=torch.are_deterministic_algorithms_enabled(), loaded_bytes=loaded,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    write(report, dict(plan_sha256=digest(plan_path), files=prior, device=device, results=results))
    print(test.MARKER.decode('ascii'), flush=True)


if __name__ == '__main__':
    main(*(Path(p) for p in sys.argv[1:]))
