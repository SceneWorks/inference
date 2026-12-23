"""Manual NVFP4 schema diagnostic. Captures the actual serving operands and never qualifies a model."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci import glimmer_w4a8_components as shared
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-nvfp4-components-v1'
SCRIPT = 'scripts/ci/glimmer_nvfp4_components.py'
SOURCES = (*shared.SOURCES, SCRIPT,
           'crates/llm/candle-llm/src/modelopt/glimmer.rs',
           'crates/llm/candle-llm/src/models/glimmer_source.rs',
           'crates/llm/candle-llm/src/models/llama/glimmer_rms.rs',
           'crates/llm/candle-llm/src/primitives/rope.rs',
           'crates/kernels/candle-quant-kernels/src/cublaslt.rs',
           'crates/kernels/candle-quant-kernels/src/nvfp4_weight.rs',
           'crates/kernels/candle-quant-kernels/src/nvfp4_gemv.rs',
           'crates/kernels/candle-quant-kernels/src/nvfp4.rs',
           'crates/kernels/candle-quant-kernels/src/flux3_quant.cu',
           'crates/kernels/candle-quant-kernels/src/nvfp4_gemv.cu')
POLICIES = {f'glimmer-nvfp4-components-gpu{i}-v1': shared.POLICIES[f'glimmer-w4a8-components-gpu{i}-v1']
            for i in (0, 1)}
LAYERS = (0, 1, 3, 13, 25, 37)
TEXT_LAYERS = 52
ROWS = 215
FIRST = 205
PREDICTORS = ROWS - FIRST
TEXT_WIDTH = 6656
WIDTHS = {key: width for key, width in shared.WIDTHS.items() if key not in ('codes', 'scale')}
PACKS = dict(mlp_gate=6656, up=6656, down=19968)
SEALED = ('logits', 'tap1', 'tap13', 'tap25', 'tap37', 'tap49')
MAX_SCRATCH = 420 * 1024**2
MAX_REPORT = 4 * 1024**2


def selected(request):
    return request['policy'] in POLICIES


def validate_request(request):
    if (not selected(request) or request['backend'] != 'candle-cuda' or request['build'] != 'nvfp4'
            or request['mode'] != 'mixed-bf16kv' or request['layer_residency'] != 'resident'
            or request['offload_policy'] != 'resident'):
        raise ValueError('component diagnostic requires exact resident Candle NVFP4 mixed BF16KV')


def case():
    value, = [c for c in artifact.cases() if c['name'] == 'schema']
    if (len(value['input_ids']) != FIRST + 1 or len(value['forced_ids']) != PREDICTORS - 1
            or value['media'] or value['position_ids'] != list(range(ROWS))):
        raise ValueError('unexpected frozen schema geometry')
    return value


def inventory():
    names = {f'predictor.{i}': 2 * PREDICTORS * TEXT_WIDTH for i in range(TEXT_LAYERS)}
    for i in LAYERS:
        names.update({f'{i}.{key}': 2 * ROWS * width for key, width in WIDTHS.items()})
        for name, k in PACKS.items():
            names.update({f'{i}.{name}.codes': ROWS * k // 2,
                          f'{i}.{name}.scales': ROWS * k // 16,
                          f'{i}.{name}.globals': 8})
    return {f'schema.current/{name}': size for name, size in names.items()}


def verify_scratch(root):
    runtime, rows = root / 'runtime.json', root / 'schema.current'
    sizes = inventory()
    if (linked(root) or linked(rows) or linked(runtime) or not rows.is_dir() or not runtime.is_file()
            or runtime.stat().st_nlink != 1 or not 0 < runtime.stat().st_size <= 16384
            or {p.name for p in root.iterdir()} != {'runtime.json', 'schema.current'}
            or {f'schema.current/{p.name}' for p in rows.iterdir()} != set(sizes)):
        raise ValueError('wrong NVFP4 diagnostic output inventory')
    if sum(sizes.values()) + runtime.stat().st_size > MAX_SCRATCH:
        raise ValueError('NVFP4 diagnostic exceeds scratch cap')
    for name, size in sizes.items():
        path = root / name
        if linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size != size:
            raise ValueError('linked or wrong-sized NVFP4 diagnostic component')
    return sizes


def scratch_hashes(root):
    sizes = verify_scratch(root)
    return {'runtime.json': artifact.file_digest(root / 'runtime.json'),
            **{name: artifact.file_digest(root / name) for name in sizes}}


def sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def verify_witness(witness, n, width, row=None):
    if (not isinstance(witness, dict) or set(witness) != {'row', 'col', 'expected', 'actual'}
            or type(witness['row']) is not int or not 0 <= witness['row'] < n
            or (row is not None and witness['row'] != row)
            or type(witness['col']) is not int or not 0 <= witness['col'] < width
            or any(not finite(witness[key]) for key in ('actual', 'expected'))):
        raise ValueError('wrong NVFP4 diagnostic witness')


def verify_metrics(value, n, width):
    fields = {'shape', 'actual_sha256', 'expected_sha256', 'actual_predictor_sha256',
              'expected_predictor_sha256', 'mismatched_values', 'mismatched_rows',
              'first', 'worst', 'max_abs', 'rmse', 'predictor_errors', 'predictor_max_abs',
              'predictor_rmse', 'predictor_worst'}
    if (not isinstance(value, dict) or set(value) != fields or value['shape'] != [n, width]
            or any(not sha(value[k]) for k in fields if k.endswith('_sha256'))
            or type(value['mismatched_values']) is not int or not 0 <= value['mismatched_values'] <= n * width
            or type(value['mismatched_rows']) is not int or not 0 <= value['mismatched_rows'] <= n
            or (value['mismatched_values'] == 0) != (value['mismatched_rows'] == 0)
            or value['mismatched_rows'] > value['mismatched_values']
            or any(not isinstance(value[k], list) or len(value[k]) != PREDICTORS
                   for k in ('predictor_errors', 'predictor_max_abs', 'predictor_rmse', 'predictor_worst'))
            or any(type(count) is not int or not 0 <= count <= width for count in value['predictor_errors'])
            or sum(value['predictor_errors']) > value['mismatched_values']
            or any(not finite(v) or v < 0 for v in
                   [value['max_abs'], value['rmse'], *value['predictor_max_abs'], *value['predictor_rmse']])
            or any(v > value['max_abs'] for v in value['predictor_max_abs'])
            or (value['first'] is None) != (value['mismatched_rows'] == 0)):
        raise ValueError('wrong NVFP4 diagnostic component metrics')
    if value['first'] is not None:
        verify_witness(value['first'], n, width)
    verify_witness(value['worst'], n, width)
    for i, witness in enumerate(value['predictor_worst'], n - PREDICTORS):
        verify_witness(witness, n, width, i)
    if n == PREDICTORS and any(value[a] != value[b] for a, b in
                              [('actual_sha256', 'actual_predictor_sha256'),
                               ('expected_sha256', 'expected_predictor_sha256')]):
        raise ValueError('predictor-only NVFP4 row digest differs')


def same_native(a, b):
    return all(a[k] == b[k] for k in ('actual_sha256', 'actual_predictor_sha256'))


def scalar_keys(i, name):
    projection = shared.PROJECTIONS[name][0]
    prefix = f'model.language_model.layers.{i}.{projection}'
    return prefix + '.input_scale', prefix + '.weight_scale_2'


def verify_report(plan, report, plan_sha, quant_root, scratch):
    validate_request(plan['request'])
    frozen = case()
    fields = {'schema', 'accepted', 'plan_sha256', 'device_uuid', 'torch', 'peak_allocated_bytes',
              'peak_reserved_bytes', 'case_sha256', 'quant_reference_receipt_sha256', 'sealed',
              'scratch', 'layers', 'predictors'}
    sealed = {key: artifact.file_digest(quant_root / f'schema.{key}.primary.f32le') for key in SEALED}
    if (not isinstance(report, dict) or set(report) != fields or len(canonical(report)) > MAX_REPORT
            or report['schema'] != SCHEMA or report['accepted'] is not False
            or report['plan_sha256'] != plan_sha or report['torch'] != '2.11.0+cu130'
            or report['device_uuid'] != plan['policy']['cudaDeviceUuid']
            or any(type(report[k]) is not int for k in ('peak_allocated_bytes', 'peak_reserved_bytes'))
            or not 0 < report['peak_allocated_bytes'] <= report['peak_reserved_bytes'] <= plan['policy']['childGpuCapBytes']
            or report['case_sha256'] != hashlib.sha256(canonical(frozen)).hexdigest()
            or report['quant_reference_receipt_sha256'] != artifact.file_digest(quant_root / 'receipt.json')
            or report['sealed'] != sealed or report['scratch'] != scratch_hashes(scratch)
            or set(report['layers']) != {str(i) for i in LAYERS}
            or set(report['predictors']) != {str(i) for i in range(TEXT_LAYERS)}):
        raise ValueError('wrong NVFP4 diagnostic identity or inventory')
    scalar_bits = artifact.read_json(quant_root / 'manifest.json')['nvfp4_scalar_bits']
    for i in range(TEXT_LAYERS):
        value = report['predictors'][str(i)]
        verify_metrics(value, PREDICTORS, TEXT_WIDTH)
        key = f'tap{i}'
        if key in sealed and value['expected_sha256'] != sealed[key]:
            raise ValueError('NVFP4 teacher differs from sealed predictor rows')
    for i in LAYERS:
        layer = report['layers'][str(i)]
        if (set(layer) != {'observed', 'same_input', 'packs'} or set(layer['observed']) != set(WIDTHS)
                or set(layer['same_input']) != set(WIDTHS) - {'input'}
                or set(layer['packs']) != set(PACKS)):
            raise ValueError('missing NVFP4 diagnostic component')
        for group in ('observed', 'same_input'):
            for key, value in layer[group].items():
                verify_metrics(value, ROWS, WIDTHS[key])
                if not same_native(value, layer['observed'][key]):
                    raise ValueError('NVFP4 comparison substituted the native operand')
        tap, predictor = layer['observed']['tap'], report['predictors'][str(i)]
        if any(tap[f'{side}_predictor_sha256'] != predictor[f'{side}_sha256']
               for side in ('actual', 'expected')):
            raise ValueError('NVFP4 layer tap differs from the predictor trace')
        for name, k in PACKS.items():
            pack = layer['packs'][name]
            globals_ = (scratch / 'schema.current' / f'{i}.{name}.globals').read_bytes().hex()
            if (set(pack) != {'globals', 'codes', 'scales', 'same_packed_projection'}
                    or pack['globals'] != globals_
                    or globals_ != ''.join(scalar_bits[key] for key in scalar_keys(i, name))):
                raise ValueError('NVFP4 static multipliers differ from sealed checkpoint')
            verify_metrics(pack['codes'], ROWS, k)
            verify_metrics(pack['scales'], ROWS, k // 16)
            verify_metrics(pack['same_packed_projection'], ROWS, WIDTHS[name])
            if not same_native(pack['same_packed_projection'], layer['observed'][name]):
                raise ValueError('NVFP4 packed GEMM comparison substituted the native projection')


def compare(torch, actual, expected, n, width):
    shape = [n, width]
    first = n - PREDICTORS
    result = shared.compare_rows(torch, actual, expected, shape, first)
    a, b = (t.reshape(shape).float() for t in (actual, expected))
    diff = (a[first:] - b[first:]).abs()
    result['predictor_rmse'] = diff.square().mean(-1).sqrt().tolist()
    cols = diff.argmax(-1).tolist()
    result['predictor_worst'] = [
        dict(row=row, col=col, actual=a[row, col].item(), expected=b[row, col].item())
        for row, col in enumerate(cols, first)
    ]
    return result


def read_tensor(q, path, dtype, width):
    return q.torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype).view(-1, width).to(q.DEVICE)


def packed_projection(q, ref, codes, scales, i, name, k, input_global, weight_global):
    """Use the captured activation planes with the unchanged checkpoint projection equation."""
    projection = f'model.language_model.layers.{i}.{shared.PROJECTIONS[name][0]}'
    value = (q.e2m1(codes.reshape(-1, k // 16, 16)) * q.e4m3(scales).unsqueeze(-1)).reshape(-1, k)
    n = WIDTHS[name]
    output = q.torch.empty((ROWS, n), device=q.DEVICE, dtype=ref.dtype)
    for start in range(0, n, q.ROW_TILE):
        stop = min(n, start + q.ROW_TILE)
        decoded = ref.matrix(projection, slice(start, stop))
        output[:, start:stop] = (q.F.linear(value, decoded) * (weight_global * input_global)).to(ref.dtype)
    return output


def main(plan_path, snapshot, quant_root, scratch, report_path):
    plan, plan_sha, q, uuid, checkpoint = shared.guarded_reference(
        plan_path, snapshot, scratch, POLICIES, validate_request, verify_scratch, min_cuda_cap=(12, 0),
    )
    torch = q.torch
    cfg, weights, scalars, scalar_bits, _ = checkpoint
    frozen = case()
    manifest = artifact.read_json(quant_root / 'manifest.json')
    text = cfg['text_config']
    if (manifest['nvfp4_scalar_bits'] != scalar_bits
            or len(text['layer_types']) != TEXT_LAYERS
            or (text['hidden_size'], text['intermediate_size'], text['head_dim'],
                text['num_attention_heads'], text['num_key_value_heads']) != (6656, 19968, 128, 32, 2)):
        raise ValueError('NVFP4 diagnostic differs from independent checkpoint')
    ref = q.QuantReference(cfg, weights, torch.bfloat16, 'nvfp4', 'mixed-bf16kv', scalars)
    folder = scratch / 'schema.current'
    with torch.inference_mode():
        teacher, predictors, result = shared.capture_teacher(q, ref, frozen, LAYERS)
        sealed = {}
        for key in SEALED:
            actual = result[key].tobytes()
            path = quant_root / f'schema.{key}.primary.f32le'
            if actual != path.read_bytes():
                raise ValueError(f'instrumented NVFP4 teacher differs from sealed {key}')
            sealed[key] = hashlib.sha256(actual).hexdigest()
        if set(predictors) != set(range(TEXT_LAYERS)):
            raise ValueError('missing independent NVFP4 predictor layer')
        compared_predictors = {}
        for i, expected in predictors.items():
            actual = read_tensor(q, folder / f'predictor.{i}', torch.bfloat16, TEXT_WIDTH)
            compared_predictors[str(i)] = compare(torch, actual, expected, PREDICTORS, TEXT_WIDTH)
        del predictors, result
        compared_layers = {}
        for i, expected in teacher.items():
            if set(expected) != set(WIDTHS):
                raise ValueError('missing independent NVFP4 component')
            actual = {key: read_tensor(q, folder / f'{i}.{key}', torch.bfloat16, width)
                      for key, width in WIDTHS.items()}
            local = shared.replay(q, ref, actual, frozen, i, w4a8=False)
            layer = {label: {key: compare(torch, actual[key], target, ROWS, WIDTHS[key])
                             for key, target in rows.items()}
                     for label, rows in [('observed', expected), ('same_input', local)]}
            layer['packs'] = {}
            for name, k in PACKS.items():
                stem = f'{i}.{name}'
                nibbles = read_tensor(q, folder / f'{stem}.codes', torch.uint8, k // 2)
                codes = q.unpack4(nibbles)
                scales = read_tensor(q, folder / f'{stem}.scales', torch.uint8, k // 16)
                if not bool((scales <= 0x7e).all().item()):
                    raise ValueError('invalid native NVFP4 E4M3 activation scale code')
                input_key, weight_key = scalar_keys(i, name)
                globals_ = (folder / f'{stem}.globals').read_bytes().hex()
                if globals_ != scalar_bits[input_key] + scalar_bits[weight_key]:
                    raise ValueError('native NVFP4 activation scalars differ from sealed source')
                before = shared.PROJECTIONS[name][1]
                expected_codes, expected_scales = q.nvfp4_input(actual[before], scalars[input_key])
                same_packed = packed_projection(q, ref, codes, scales, i, name, k,
                                                scalars[input_key], scalars[weight_key])
                layer['packs'][name] = dict(
                    globals=globals_,
                    codes=compare(torch, codes, expected_codes, ROWS, k),
                    scales=compare(torch, scales, expected_scales, ROWS, k // 16),
                    same_packed_projection=compare(torch, actual[name], same_packed, ROWS, WIDTHS[name]),
                )
                del codes, scales, same_packed, expected_codes, expected_scales
            compared_layers[str(i)] = layer
            del local, actual
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, device_uuid=uuid,
                  torch=str(torch.__version__), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  case_sha256=hashlib.sha256(canonical(frozen)).hexdigest(),
                  quant_reference_receipt_sha256=artifact.file_digest(quant_root / 'receipt.json'),
                  sealed=sealed, scratch=scratch_hashes(scratch),
                  layers=compared_layers, predictors=compared_predictors)
    verify_report(plan, report, plan_sha, quant_root, scratch)
    report_path.write_bytes(canonical(report))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
