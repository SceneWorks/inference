"""Nonqualifying probe of one-row and four-row Glimmer kernels on CUDA (SW-7682).

It reports how many output values change with the row count, the row position
and the neighbouring rows, and where the time of a verified block goes. It has
no limits, always records accepted=false, and cannot be read as a proof.
"""
import json
import math
import shutil
import statistics

from scripts.ci import glimmer_mlx_exact_probe as mlx_exact
from scripts.ci import glimmer_mlx_speed_probe as mlx_speed
from scripts.ci import glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-kernel-probe-diagnostic-v1'
FIELD = 'kernel_probe'
SAMPLES = 41
INPUTS = 16
BLOCK = 4
CASES = [dict(case='short', max_new_tokens=48), dict(case='long', max_new_tokens=32)]
DRAFT_ROWS = 16
LAYER = 'model.language_model.layers.0.'
MLP, ATTENTION = LAYER+'mlp.', LAYER+'self_attn.'
WIDTHS = {ATTENTION+'q_proj.weight': (4096, 6656), ATTENTION+'k_proj.weight': (256, 6656), ATTENTION+'o_proj.weight': (6656, 4096),
          MLP+'gate_proj.weight': (19968, 6656), MLP+'up_proj.weight': (19968, 6656),
          MLP+'down_proj.weight': (6656, 19968), 'lm_head.weight': (202048, 6656)}
DENSE = [ATTENTION+'q_proj.weight', ATTENTION+'k_proj.weight', ATTENTION+'o_proj.weight']
Q8 = (MLP+'gate_proj.weight', MLP+'up_proj.weight')
# Every base product the by-row verification runs, with its shape.
PRODUCTS = {'self_attn.q_proj': (4096, 6656), 'self_attn.gate_proj': (4096, 6656), 'self_attn.k_proj': (256, 6656),
            'self_attn.v_proj': (256, 6656), 'self_attn.o_proj': (6656, 4096), 'mlp.gate_proj': (19968, 6656),
            'mlp.up_proj': (19968, 6656), 'mlp.down_proj': (6656, 19968), 'lm_head': (202048, 6656)}
COVERAGE_NOTE = ('A tested layer 0 matrix stands for other products and layers only by shape and storage; their own weights were not '
                 'multiplied. W8A16 dense products are measured with its cuBLAS workspace, not taken from the BF16 run. Adapter '
                 'residuals, draft model products and the attention contractions are not in the one-matrix test. NVFP4 packs every listed '
                 'product and verifies them in one batch, so its run tests none.')
FOUR_READS_NOTE = ('This kernel reads the whole matrix once per row, four times here. It does not measure a kernel that reads the '
                   'weights once per block.')
BOUNDS_NOTE = ('Derived, not measured: a fixed-order kernel reading the weights once per four-row block. Best is the measured one-row '
               'time and worst is the measured four-read time of the existing kernel.')
PHASE_NOTES = ('Split runs add two device waits per decoded KV tile, so kv_tiles and attention shares are not absolute times.',
               'KV packing is counted under remaining.', 'The lm_head phase includes the final norm.',
               'Prefill also includes tokenizing and request setup.')
# Policy: physical card, build, mode, draft tier and the matrices of the one-matrix test.
POLICIES = {
    'glimmer-draft-native-kernel-probe-bf16-gpu1-v1':
        (1, 'bf16', 'native-bf16kv', 'bf16', [*DENSE, MLP+'gate_proj.weight', MLP+'down_proj.weight', 'lm_head.weight']),
    'glimmer-draft-native-kernel-probe-w8a16-gpu1-v1':
        (1, 'candle_q8', 'w8a16-bf16kv', 'bf16', [*DENSE, *Q8, MLP+'down_proj.weight', 'lm_head.weight']),
    'glimmer-draft-native-kernel-probe-nvfp4kv-gpu1-v1': (1, 'nvfp4', 'mixed-nvfp4kv', 'nvfp4', []),
}
FIXED = ('fixed_order_1_row', 'fixed_order_1_row_4_calls', 'fixed_order_4_rows')
Q8_COMPARISONS = {'fixed_order_1_row_repeated', 'fixed_order_4_rows'}
DENSE_COMPARISONS = Q8_COMPARISONS | {'cublas_1_row_repeated', 'cublas_4_rows', 'batched_4_by_1_row',
                                      'fixed_order_1_row_against_cublas_1_row'} | {
    f'padded_{neighbours}_{position}_against_{base}' for neighbours in ('zeros', 'other', 'large')
    for position in range(BLOCK) for base in ('1_row', 'padded_zeros_0')}
# How often each call reads the whole matrix.
Q8_READS = dict(zip(FIXED, (1, BLOCK, BLOCK), strict=True))
DENSE_READS = dict(Q8_READS, cublas_1_row=1, cublas_1_row_4_calls=BLOCK, cublas_4_rows=1, cublas_padded_to_4_rows=1,
                   batched_4_by_1_row=BLOCK)
PHASES = {'remaining', 'base_projections', 'attention', 'kv_tiles', 'lm_head', 'draft_forward', 'draft_context', 'readback'}
REPORT_BYTES = 16*1024**2
SOURCES = ('scripts/ci/glimmer_kernel_probe.py', 'scripts/ci/glimmer_nvfp4_draft_parity.py',
           'crates/llm/candle-llm/src/glimmer_phases.rs', 'crates/llm/candle-llm/src/provider/glimmer/tests/native.rs',
           'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe.rs',
           'crates/kernels/candle-quant-kernels/src/moe_gemv.cu', 'crates/kernels/candle-quant-kernels/src/moe_gemv.rs')


# The probes of the MLX builds, and the registered guard of each.
MLX = {**{policy: mlx_speed for policy in mlx_speed.BUILDS}, mlx_exact.POLICY: mlx_exact}
MLX_GUARDS = {**mlx_speed.GUARDS, mlx_exact.POLICY: mlx_exact.GUARD}


def route(kind, request):
    if request['policy'] in MLX:
        return MLX[request['policy']].route(kind, request)
    if request['policy'] not in POLICIES:
        return None
    _, build, mode, tier, matrices = POLICIES[request['policy']]
    if (kind != 'draft' or request['backend'] != 'candle-cuda'
            or (request['build'], request['mode'], request['draft_tier']) != (build, mode, tier)
            or (request['layer_residency'], request['offload_policy']) != ('resident', 'resident')
            or any(request[k] is not None for k in ('adapter_origin', 'adapter_digest', 'adapter_reference', 'adapted_bf16_reference'))):
        raise ValueError('the Glimmer kernel probe requires its exact resident draft build without an adapter')
    return dict(matrices=matrices, cases=CASES, samples=SAMPLES, inputs=INPUTS)


def guard_policy(policy):
    return MLX_GUARDS[policy] if policy in MLX else f'glimmer-quant-native-gpu{POLICIES[policy][0]}-v1'


def build(proof, policy):
    """The proof as this probe builds it. Only a release timing is built as the app is, and not as the proofs are."""
    return dict(proof, **mlx_speed.APP_BUILD) if mlx_speed.release(policy) else proof


def extra_labels(policy):
    return MLX[policy].LABELS if policy in MLX else ()


def sources(policy):
    return MLX[policy].SOURCES if policy in MLX else SOURCES


def active(document):
    return FIELD in document or document.get('request', {}).get('policy') in (*POLICIES, *MLX)


def refuse(document):
    if active(document):
        raise ValueError('the Glimmer kernel probe cannot qualify a native proof')


def exact(value, keys, what):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError('wrong kernel probe fields: '+what)


def count(value, low=0, high=2**63-1):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('wrong kernel probe integer')
    return value


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('wrong kernel probe number')
    return value


def packed(key, build):
    return build == 'candle_q8' and key in Q8


def stands_for(key, build):
    """The by-row products with the tested matrix's shape and storage. Each Q8 product is tested itself."""
    own = key.removeprefix(LAYER).removesuffix('.weight')
    return [own] if packed(key, build) else [name for name, shape in PRODUCTS.items() if shape == WIDTHS[key]]


def coverage(keys, build):
    tested = {name for key in keys for name in stands_for(key, build)}
    return dict(untested=[name for name in PRODUCTS if name not in tested], note=COVERAGE_NOTE)


def read_matrix(result, key, build):
    exact(result, ('tensor', 'dtype', 'rows', 'columns', 'weight_bytes', 'comparisons', 'timings'), 'matrix')
    rows, columns = WIDTHS[key]
    dense = not packed(key, build)
    size = 2*rows*columns if dense else rows*columns//32*34
    if [result[k] for k in ('tensor', 'dtype', 'rows', 'columns', 'weight_bytes')] != [key, 'BF16' if dense else 'U8', rows, columns, size]:
        raise ValueError('wrong kernel probe matrix')
    reads = DENSE_READS if dense else Q8_READS
    exact(result['comparisons'], DENSE_COMPARISONS if dense else Q8_COMPARISONS, 'comparisons')
    exact(result['timings'], reads, 'timings')
    for value in result['comparisons'].values():
        exact(value, ('values', 'differing', 'max_abs', 'max_ulps', 'expected_rms'), 'comparison')
        count(value['values'], INPUTS*rows, INPUTS*rows)
        different = count(value['differing'], 0, value['values']) > 0
        # -0 and +0 differ in bits only, so differing values may have no distance.
        if (count(value['max_ulps']) > 0) != (number(value['max_abs']) > 0) or value['max_ulps'] > 0 and not different:
            raise ValueError('kernel probe difference disagrees with its count')
        number(value['expected_rms'])
    timings = {}
    for name, value in result['timings'].items():
        exact(value, ('samples', 'median_ns', 'min_ns', 'max_ns', 'weight_bytes_read'), 'timing')
        count(value['samples'], SAMPLES, SAMPLES)
        median = count(value['median_ns'], count(value['min_ns'], 1), count(value['max_ns']))
        if value['weight_bytes_read'] != reads[name]*size:
            raise ValueError('wrong kernel probe weight reads')
        timings[name] = dict(median_ns=median, min_ns=value['min_ns'], max_ns=value['max_ns'],
                             weight_gb_per_second=value['weight_bytes_read']/median)
    timings['fixed_order_4_rows']['note'] = FOUR_READS_NOTE
    bounds = dict(derived=True, best_ns=timings['fixed_order_1_row']['median_ns'],
                  worst_ns=timings['fixed_order_4_rows']['median_ns'], note=BOUNDS_NOTE)
    return dict(tensor=key, shape=[rows, columns], stands_for=stands_for(key, build), timings=timings, one_weight_read_per_block=bounds,
                differing={name: value['differing'] for name, value in result['comparisons'].items()})


def read_clock(value, split, extra=()):
    exact(value, {'total_ns', 'tiles', 'phases', *extra}, 'clock')
    total = count(value['total_ns'], 1)
    count(value['tiles'])
    if not split:
        if value['phases'] is not None:
            raise ValueError('an unsplit kernel probe run has phases')
        return
    exact(value['phases'], PHASES, 'phases')
    if sum(count(spent) for spent in value['phases'].values()) > total:
        raise ValueError('kernel probe phases exceed their step')


def median_steps(steps):
    """The median of each time over equal steps, or None when the run had no such step."""
    if not steps:
        return None
    phases = None if steps[0]['phases'] is None else {
        name: statistics.median(step['phases'][name] for step in steps) for name in sorted(PHASES)}
    return dict(steps=len(steps), total_ns=statistics.median(step['total_ns'] for step in steps),
                tiles=statistics.median(step['tiles'] for step in steps), draft_rows=[step['draft_rows'] for step in steps], phases=phases)


def read_case(result, case):
    exact(result, ('case', 'same_tokens', 'runs'), 'case')
    if result['case'] != case['case'] or type(result['same_tokens']) is not bool or not isinstance(result['runs'], list):
        raise ValueError('wrong kernel probe case')
    arms = [(draft, split) for draft in (False, True) for split in (False, True)]
    summary = {}
    for (draft, split), run in zip(arms, result['runs'], strict=True):
        exact(run, ('draft', 'clock', 'prompt_tokens', 'generated_tokens', 'proposed_tokens', 'accepted_tokens', 'elapsed_ns'), 'run')
        clock = run['clock']
        exact(clock, ('split', 'prefill', 'steps'), 'run clock')
        if run['draft'] is not draft or clock['split'] is not split or not isinstance(clock['steps'], list):
            raise ValueError('wrong kernel probe run order')
        count(run['prompt_tokens'], 1)
        count(run['generated_tokens'], 1, case['max_new_tokens'])
        count(run['accepted_tokens'], 0, count(run['proposed_tokens']))
        count(run['elapsed_ns'], 1)
        read_clock(clock['prefill'], split)
        for step in clock['steps']:
            read_clock(step, split, ('rows', 'accepted', 'draft_rows'))
            count(step['accepted'], 0, count(step['rows'], 1, BLOCK if draft else 1)-1)
            count(step['draft_rows'], step['rows'] if step['rows'] > 1 else 0, DRAFT_ROWS if draft else 0)
        name = ('draft' if draft else 'plain')+('_split' if split else '')
        rows = BLOCK if draft else 1
        summary[name] = dict(prefill=clock['prefill'], step=median_steps([s for s in clock['steps'] if s['rows'] == rows]))
    block, token = summary['draft']['step'], summary['plain']['step']
    ratio = block['total_ns']/token['total_ns'] if block and token else None
    return dict(case=case['case'], same_tokens=result['same_tokens'], block_in_plain_tokens=ratio, **summary)


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    if request['policy'] in MLX:
        return MLX[request['policy']].summarize(request, generation)
    plan = route('draft', request)
    exact(generation, ('accepted', 'one_matrix', 'requests'), 'generation')
    one = generation['one_matrix']
    exact(one, ('environment', 'matrices'), 'one matrix')
    environment = one['environment']
    exact(environment, ('cublas_version', 'gpu', 'compute_capability'), 'environment')
    count(environment['cublas_version'], 1)
    if (generation['accepted'] is not False or not isinstance(environment['gpu'], str) or not environment['gpu']
            or not isinstance(environment['compute_capability'], list) or len(environment['compute_capability']) != 2):
        raise ValueError('wrong kernel probe result')
    for part in environment['compute_capability']:
        count(part)
    matrices = [read_matrix(result, key, request['build']) for key, result in zip(plan['matrices'], one['matrices'], strict=True)]
    cases = [read_case(result, case) for case, result in zip(CASES, generation['requests'], strict=True)]
    return dict(accepted=False, environment=environment, coverage=coverage(plan['matrices'], request['build']), matrices=matrices,
                requests=cases, phase_notes=PHASE_NOTES)


def verify_child(document, child, bindings, plan_sha):
    from scripts.ci import glimmer_native as g

    request = document['request']
    if route('draft', request) is None or document.get(FIELD) != route('draft', request):
        raise ValueError('wrong exact kernel probe plan')
    expected = dict(schema='glimmer-draft-native-child-v1', request=request, source=document['source'], model=document['model'],
                    proof=document['proof'], plan_sha256=plan_sha, bindings=bindings, inputs={}, rows={})
    exact(child, set(expected) | {'runtime', 'generation'}, 'child')
    if any(child[k] != value for k, value in expected.items()):
        raise ValueError('kernel probe child source, reference or scope changed')
    runtime = child['runtime']
    if request['policy'] in MLX:
        mlx_speed.verify_runtime(runtime)
    else:
        parity.exact_keys(runtime, parity.RUNTIME_STRINGS | parity.RUNTIME_INTEGERS-{'parity_extra_bytes'} | parity.RUNTIME_NULLS, 'kernel probe runtime')
    g.quant_native.verify_identity(document, runtime)
    g.verify_pair(document, runtime)
    return summarize(request, child['generation'])


def retain(out, folder, error):
    """Keep the measurements of a refused run beside its logs. Never masks the refusal."""
    path = out/'rows/native.json'
    try:
        if not path.exists():
            return
        if native.linked(path) or not path.is_file() or path.stat().st_size > REPORT_BYTES:
            raise ValueError('unsafe or oversized measurements')
        shutil.copyfile(path, folder/'native.json')
    except (OSError, ValueError) as problem:
        error.add_note(f'Kernel probe measurements not retained: {type(problem).__name__}: {problem}')


def seal(out, document, run, attempt, *, bindings, plan_sha, **execution):
    from scripts.ci import glimmer_native as g

    path = out/'rows/native.json'
    if (native.linked(path) or not path.is_file() or {entry.name for entry in path.parent.iterdir()} != {'native.json'}
            or digest(out/'plan.json') != plan_sha or (out/'receipt.json').exists()):
        raise ValueError('kernel probe may publish only its measurements')
    result = verify_child(document, raw.read_json(path), bindings, plan_sha)
    if document['request']['policy'] in mlx_speed.BUILDS:
        mlx_speed.verify_build(document['request']['policy'], execution['build_preparation'])
    files = g.proof_files(out)
    if set(files) != g.BASE_OUTPUTS or sum((out/name).stat().st_size for name in files) > REPORT_BYTES:
        raise ValueError('kernel probe has foreign or oversized output')
    write(out/'diagnostic.json', dict(schema=SCHEMA, accepted=False, run_id=run, run_attempt=attempt, source=document['source'],
          request=document['request'], proof=document['proof'], model=document['model'], draft=document['draft'], policy=document['policy'],
          plan_sha256=plan_sha, bindings=bindings, files=files, result=result, **execution))
    print(json.dumps(dict(diagnostic=SCHEMA, run_id=run, source=document['source']['revision'], **result)))
