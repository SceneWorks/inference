"""Proof-only GPU1 A/B/A on Candle's owned handle. Never a qualification."""
from __future__ import annotations

import hashlib
import math

from scripts.ci import glimmer_nvfp4_components as metrics
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import glimmer_schedule_diagnostic as schedule
from scripts.ci import glimmer_w4a8_components as shared
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

SOURCES = ('scripts/ci/glimmer_w8a16_workspace.py', 'scripts/ci/glimmer_schedule_diagnostic.py',
           'crates/llm/candle-llm/src/provider/glimmer/tests/workspace.rs')
ARMS = ('stock', 'workspace', 'restored')
CASES = ('short', 'window', 'tool')
N = 57
TAIL = slice(-63, -6)  # Last prefill call, ending at predictor zero.
# The actual (unaccepted) 18 native matrices of run 51312923254/1.
STOCK = 'b81ba46d90595c1e95d09e0076183aa98fdc76a038e281c4bb2e1d042174ea52'
PLANES = {f'{key}.bf16': metrics.WIDTHS[key] for key in shared.PROJECTIONS}
PLANES.update({f'{key}.f32': metrics.WIDTHS[key] for key in ('mlp_gate', 'up')})


def cases():
    for case in schedule.cases('candle_q8'):
        schedule.geometry(case)
        yield case


def inventory():
    files = {f'{case["name"]}.{key}.f32le': 4 * math.prod(shape)
             for case in cases() for key, shape in raw.matrix_shapes(case).items()}
    files.update({key: N * width * (2 if key.endswith('.bf16') else 4) for key, width in PLANES.items()})
    return {f'{arm}.{name}': size for arm in ARMS for name, size in files.items()}


def verify_handle(state):
    if (not isinstance(state, dict) or type(state.get('version')) is not int
            or not 120000 <= state['version'] < 130000
            or state.get('config') not in (None, ':4096:8') or state.get('tf32_override') not in (None, '0')
            or canonical(state) != canonical(dict(version=state['version'], math=16, stream='own',
                proof_pool=False, config=state.get('config'), tf32_override=state.get('tf32_override'),
                workspace_bytes=32 << 20, restored=True))):
        raise ValueError('unexpected Candle cuBLAS workspace settings or failed restoration')


def verify_root(root):
    sizes = inventory()
    handles = {f'{case}.handle.json' for case in CASES}
    if {p.name for p in root.iterdir()} != {'runtime.json', 'window.current', *handles, *sizes}:
        raise ValueError('wrong native workspace inventory')
    paths = []
    for key in sorted(handles | sizes.keys()):
        path = root / key
        if (linked(path) or not path.is_file() or path.stat().st_nlink != 1
                or (not 0 < path.stat().st_size <= 1024 if key in handles else path.stat().st_size != sizes[key])):
            raise ValueError('linked or wrong-sized native workspace witness')
        paths.append(path)
    return paths


def verify_baseline(hashes):
    all_stock = {key.removeprefix('stock.'): value for key, value in hashes.items() if key.startswith('stock.')}
    if any(hashes.get('restored.' + key) != value for key, value in all_stock.items()):
        raise ValueError('Candle restored cuBLAS arm differs from stock')
    outputs = {key.removesuffix('.f32le'): value for key, value in all_stock.items() if key.endswith('.f32le')}
    if hashlib.sha256(canonical(outputs)).hexdigest() != STOCK:
        raise ValueError('native workspace baseline differs from preserved GPU1 stock outputs')


def compare(q, folder, plane, full, matched):
    width = PLANES[plane]
    dtype = q.torch.bfloat16 if plane.endswith('.bf16') else q.torch.float32
    observed = {arm: metrics.read_tensor(q, folder / f'{arm}.{plane}', dtype, width)
                for arm in ('stock', 'workspace')}
    targets = dict(full=full.reshape(-1, width)[TAIL], matched=matched.reshape(-1, width)[TAIL])
    return {arm: {label: metrics.compare(q.torch, x, target, N, width, 1)
                  for label, target in targets.items()} for arm, x in observed.items()}


def verify_projections(root, report, widened, round_bf16):
    if set(report) != set(PLANES):
        raise ValueError('wrong native workspace projection planes')
    for plane, width in PLANES.items():
        if set(report[plane]) != {'stock', 'workspace'}:
            raise ValueError('wrong native workspace arms')
        for arm, rows in report[plane].items():
            if set(rows) != {'full', 'matched'}:
                raise ValueError('wrong native workspace geometry')
            data = (root / f'{arm}.{plane}').read_bytes()
            name, dtype = plane.split('.')
            if dtype == 'bf16':
                if arm == 'stock':
                    with (root / f'window.current/0.{name}').open('rb') as f:
                        f.seek(2304 * width * 2)
                        if data != f.read(N * width * 2):
                            raise ValueError('stock projection differs from actual window prefill')
                data = widened(data)
            elif round_bf16(data) != widened((root / f'{arm}.{name}.bf16').read_bytes()):
                raise ValueError('native FP32 workspace output changed at BF16 cast')
            for geometry, metric in rows.items():
                metrics.verify_metrics(metric, N, width, 1)
                if (metric['actual_sha256'] != hashlib.sha256(data).hexdigest()
                        or metric['actual_predictor_sha256'] != hashlib.sha256(data[-4 * width:]).hexdigest()
                        or not metrics.same_side(metric, 'expected', report[plane]['stock'][geometry], 'expected')):
                    raise ValueError('substituted native workspace operands or predictor')


def gates(root, quant, bf16, hashes):
    """Run the original CPU verifier on all affected matrices before cleanup."""
    result = {}
    for case in cases():
        for key, shape in raw.matrix_shapes(case).items():
            label = f'{case["name"]}.{key}'
            primary = quant / f'{label}.primary.f32le'
            limits = raw.analyze_matrix(primary, quant / f'{label}.shadow.f32le', shape)[0]
            result[label] = dict(limits=limits)
            for arm in ('stock', 'workspace'):
                observed = root / f'{arm}.{label}.f32le'
                if raw.file_digest(observed) != hashes[observed.name]:
                    raise ValueError('changed workspace matrix after independent comparison')
                try:
                    gate = raw.verify_native_rows(observed, quant, case, key, shape, bf16)
                except ValueError as error:
                    if not str(error).startswith((f'{label} native row ', f'{case["name"]} native stable top ID')):
                        raise
                    gate = dict(failure=str(error))
                    if key == 'logits':
                        gate['bf16_fidelity'] = raw.analyze_matrix(
                            observed, quant / f'{label}.shadow.f32le', shape,
                            bf16 / f'{label}.bf16.f32le', case['forced_ids'])[3]
                result[label][arm] = dict(native_gate=gate, rows=schedule.compare(primary, observed, shape))
    return result
