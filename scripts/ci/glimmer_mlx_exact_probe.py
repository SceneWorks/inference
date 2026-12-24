"""Nonqualifying comparison of every BF16 draft product with its exact value, sealed by glimmer_kernel_probe.

It also reports what MLX holds over a long reply. It has no limits, always records accepted=false,
and cannot be read as a proof.
"""
import math

from scripts.ci import glimmer_mlx_speed_probe as speed

POLICY = 'glimmer-draft-native-mlx-q8-exact-cv-v1'
GUARD, LABELS = speed.GUARD, speed.LABELS
CASES = ('short', 'budget', 'window')
NAMES = ('fc', *(f'layer{i}_context_{n}' for i in range(5) for n in 'kv'),
         *(f'layer{i}_{n}' for i in range(5) for n in ('attn_kernel', 'q', 'k', 'v', 'o', 'mlp_kernel', 'gate', 'up', 'down')))
LINES, KEPT = ('mlx', 'fp32', 'once'), ('mlx_kept', 'reference_kept', 'once_kept')
FOOTPRINT, SAMPLES = ('checked', 'unchecked'), 8
SOURCES = ('scripts/ci/glimmer_kernel_probe.py', 'scripts/ci/glimmer_mlx_speed_probe.py', 'scripts/ci/glimmer_mlx_exact_probe.py',
           'crates/layers/mlx-layers/src/block_gemv.rs', 'crates/layers/mlx-layers/src/attention.rs',
           'crates/llm/mlx-llm/src/decode/step_memory.rs', 'crates/llm/mlx-llm/src/models/block_draft.rs',
           'crates/llm/mlx-llm/src/models/dflash2.rs', 'crates/llm/mlx-llm/src/primitives/kv_cache.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/record.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/body.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/speed.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/exact.rs')
NOTES = ('error is the RMS distance from the FP64 product, divided by that of the FP64 product rounded once to BF16. 1 is the best possible.',
         'other is the share of values that differ from the FP64 product rounded once.',
         'fp32 is one FP32 sum on the CPU, rounded once. It stands in for the CUDA product, which cannot run here.',
         'kept lines use the three rows that the CUDA reference stored, each against the exact product of its own input.',
         'footprint samples are taken just before each release after 256 tokens, relative to the end of the prefill.')


def route(kind, request):
    speed.route(kind, request)
    return dict(cases=list(CASES), products=list(NAMES), footprint=list(FOOTPRINT))


def read_product(part, case, name):
    from scripts.ci.glimmer_kernel_probe import count, exact
    exact(part, ('case', 'name', 'ran', 'rows', 'values', 'lines'), 'product')
    if (part['case'], part['name']) != (case, name):
        raise ValueError('wrong exact probe products')
    count(part['ran'], 1)
    count(part['rows'], 1)
    count(part['values'], 1)
    names = (*LINES, *(KEPT if name == 'fc' or name.endswith('_context_v') else ()))
    exact(part['lines'], names, 'product lines')
    values = {}
    for key, line in part['lines'].items():
        exact(line, ('other', 'squares', 'sum'), 'product line')
        count(line['other'], 0, part['values'])
        if any(type(line[k]) not in (int, float) or not math.isfinite(line[k]) for k in ('squares', 'sum')) or line['squares'] < 0:
            raise ValueError('wrong exact probe error')
        values[key] = part['values']*3//part['rows'] if key in KEPT else part['values']
    result = dict(case=case, name=name, ran=part['ran'], rows=part['rows'])
    for key, line in part['lines'].items():
        if key.startswith('once'):
            continue
        best = part['lines']['once_kept' if key in KEPT else 'once']['squares']
        result[key] = dict(error=round(math.sqrt(line['squares']/best), 4) if best else None, other=round(line['other']/values[key], 5),
                           mean=line['sum']/values[key])
    return result


def read_footprint(part, name):
    from scripts.ci.glimmer_kernel_probe import count, exact
    exact(part, ('name', 'start', 'limit_bytes', 'releases', 'samples'), 'footprint')
    count(part['limit_bytes'])
    count(part['releases'])
    if (part['name'] != name or (part['limit_bytes'] == 0) != (name == FOOTPRINT[-1]) or len(part['start']) != 2
            or [s[0] for s in part['samples']] != [256*(i+1) for i in range(SAMPLES)] or any(len(s) != 3 for s in part['samples'])):
        raise ValueError('wrong exact probe footprint')
    for value in (*part['start'], *(v for s in part['samples'] for v in s)):
        count(value, 1)
    grown = [dict(tokens=tokens, mlx_mb=round((mlx-part['start'][0])/1e6), process_mb=round((process-part['start'][1])/1e6))
             for tokens, mlx, process in part['samples']]
    return dict(name=name, limit_mb=round(part['limit_bytes']/1e6), releases=part['releases'], grown=grown)


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    from scripts.ci.glimmer_kernel_probe import exact
    route('draft', request)
    exact(generation, ('accepted', 'products', 'footprint'), 'generation')
    wanted = [(case, name) for case in CASES for name in NAMES]
    if generation['accepted'] is not False or len(generation['products']) != len(wanted) or len(generation['footprint']) != len(FOOTPRINT):
        raise ValueError('wrong exact probe result')
    return dict(accepted=False, products=[read_product(p, *key) for p, key in zip(generation['products'], wanted)],
                footprint=[read_footprint(p, name) for p, name in zip(generation['footprint'], FOOTPRINT)], notes=NOTES)
