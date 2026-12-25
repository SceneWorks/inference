"""Nonqualifying comparison of every BF16 draft operation with its exact value, sealed by glimmer_kernel_probe.

It always records accepted=false and cannot be read as a proof. fault() says what counts as a fault of an
operation. It was fixed before the run that first measured the steps between the products.
"""
import math

from scripts.ci import glimmer_mlx_speed_probe as speed

POLICY = 'glimmer-draft-native-mlx-q8-exact-cv-v1'
GUARD, LABELS = speed.GUARD, speed.LABELS
CASES = ('short', 'budget', 'window')
NAMES = ('fc', *(f'layer{i}_context_{n}' for i in range(5) for n in 'kv'),
         *(f'layer{i}_{n}' for i in range(5) for n in ('attn_kernel', 'q', 'k', 'v', 'o', 'mlp_kernel', 'gate', 'up', 'down')))
STEPS = ('context_norm', *(f'layer{i}_context_k_norm' for i in range(5)),
         *(f'layer{i}_{n}' for i in range(5) for n in ('input_norm', 'attn_in_conv', 'q_norm', 'k_norm', 'attention', 'attn_out_conv',
                                                        'mlp_norm', 'mlp_in_conv', 'silu', 'mlp_out_conv')), 'final_norm')
# A second BF16 rounding of every value raises the error to about 1.4, and of 2 in 100 values to about 1.01.
ERROR, OTHER, BIAS = 1.01, .01, .05
LINES, KEPT = ('mlx', 'fp32', 'once'), ('mlx_kept', 'reference_kept', 'once_kept')
SOURCES = ('scripts/ci/glimmer_kernel_probe.py', 'scripts/ci/glimmer_mlx_speed_probe.py', 'scripts/ci/glimmer_mlx_exact_probe.py',
           'crates/layers/mlx-layers/src/block_gemv.rs', 'crates/layers/mlx-layers/src/attention.rs',
           'crates/llm/mlx-llm/src/decode/step_memory.rs', 'crates/llm/mlx-llm/src/models/block_draft.rs',
           'crates/llm/mlx-llm/src/models/dflash2.rs', 'crates/llm/mlx-llm/src/primitives/kv_cache.rs',
           'crates/llm/mlx-llm/src/primitives/decode_kernels.rs', 'crates/llm/mlx-llm/src/primitives/nn.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/record.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/body.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/speed.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/exact.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/exact/steps.rs')
NOTES = ('error is the RMS distance from the FP64 product, divided by that of the FP64 product rounded once to BF16. 1 is the best possible.',
         'other is the share of values that differ from the FP64 product rounded once.',
         'fp32 is the operation in FP32 on the CPU, rounded once. It stands in for the CUDA one, which cannot run here.',
         f'an operation is at fault if its error is above {ERROR}, if more than {OTHER} of its values differ and that is over 4 times the share'
         f' of fp32, or if its mean error is more than {BIAS} of a rounding error away from that of one rounding.',
         'kept lines use the three rows that the CUDA reference stored, each against the exact product of its own input.')


def route(kind, request):
    speed.route(kind, request)
    return dict(cases=list(CASES), products=list(NAMES), steps=list(STEPS))


def fault(result):
    """Whether an operation is less accurate than FP32 with one rounding."""
    mlx = result['mlx']
    return (mlx['error'] or 0) > ERROR or mlx['other'] > max(OTHER, 4*result['fp32']['other']) or abs(result['bias']) > BIAS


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
    # The mean error beside that of one rounding, in units of its RMS error.
    best, n = part['lines']['once'], part['values']
    apart = (part['lines']['mlx']['sum']-best['sum'])/n
    result['bias'] = round(apart/math.sqrt(best['squares']/n), 5) if best['squares'] else 0. if apart == 0 else math.copysign(1, apart)
    return result


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    from scripts.ci.glimmer_kernel_probe import exact
    route('draft', request)
    exact(generation, ('accepted', 'products', 'steps'), 'generation')
    if generation['accepted'] is not False:
        raise ValueError('wrong exact probe result')
    result = {}
    for part, names in (('products', NAMES), ('steps', STEPS)):
        wanted = [(case, name) for case in CASES for name in names]
        if len(generation[part]) != len(wanted):
            raise ValueError('wrong exact probe result')
        result[part] = [read_product(p, *key) for p, key in zip(generation[part], wanted)]
    faults = [f"{r['case']} {r['name']}" for part in result.values() for r in part if fault(r)]
    return dict(accepted=False, **result, faults=faults, notes=NOTES)
