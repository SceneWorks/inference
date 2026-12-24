"""Nonqualifying probe of one-row and block Glimmer kernels on CUDA (SW-7682, SW-7689).

It reports how many output values change with the row count, the row position
and the neighbouring rows, and where the time of a verified block goes. It has
no limits, always records accepted=false, and cannot be read as a proof.

The step probe times one-token steps on several routes in one process, and refuses
an attention tile whose bits differ.
"""
import json
import math
import statistics

from scripts.ci import glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-kernel-probe-diagnostic-v6'
FIELD = 'kernel_probe'
SAMPLES = 41
INPUTS = 16
BLOCK = 4
CASES = [dict(case='short', max_new_tokens=48), dict(case='long', max_new_tokens=32)]
DRAFT_ROWS = 16
# Row counts of the kernels that BF16 and W8A16 decode with, and the rank of the generated adapter.
SHARED_ROWS = [1, 2, 3, 4, 5, 8]
ADAPTER_RANK = 16
NEIGHBOURS = ('zeros', 'other', 'large')
# Generated attention caches, with their positions before the step.
CACHES = dict(global_short=600, local_wrapped=2295, global_long=17161)
HEADS, HEAD_DIM, LAYERS = 32, 128, 52
LAYER = 'model.language_model.layers.0.'
MLP, ATTENTION = LAYER+'mlp.', LAYER+'self_attn.'
WIDTHS = {ATTENTION+'q_proj.weight': (4096, 6656), ATTENTION+'k_proj.weight': (256, 6656), ATTENTION+'o_proj.weight': (6656, 4096),
          MLP+'gate_proj.weight': (19968, 6656), MLP+'up_proj.weight': (19968, 6656),
          MLP+'down_proj.weight': (6656, 19968), 'lm_head.weight': (202048, 6656)}
DENSE = [ATTENTION+'q_proj.weight', ATTENTION+'k_proj.weight', ATTENTION+'o_proj.weight']
Q8 = (MLP+'gate_proj.weight', MLP+'up_proj.weight')
# Every base product of a decoder step, with its shape.
PRODUCTS = {'self_attn.q_proj': (4096, 6656), 'self_attn.gate_proj': (4096, 6656), 'self_attn.k_proj': (256, 6656),
            'self_attn.v_proj': (256, 6656), 'self_attn.o_proj': (6656, 4096), 'mlp.gate_proj': (19968, 6656),
            'mlp.up_proj': (19968, 6656), 'mlp.down_proj': (6656, 19968), 'lm_head': (202048, 6656)}
COVERAGE_NOTE = ('A tested layer 0 matrix stands for other products and layers only by shape and storage; their own weights were not '
                 'multiplied. W8A16 dense products are measured with its cuBLAS workspace, not taken from the BF16 run. Adapter '
                 'factors and attention operands are generated, and draft model products are not tested. NVFP4 packs every listed '
                 'product and verifies them in one batch, so its run tests none.')
FOUR_READS_NOTE = ('This kernel reads the whole matrix once per row, four times here. It does not measure a kernel that reads the '
                   'weights once per block.')
BOUNDS_NOTE = ('Derived, not measured: a fixed-order kernel reading the weights once per four-row block. Best is the measured one-row '
               'time and worst is the measured four-read time of the older kernel. shared_read holds the measured times.')
SHARED_NOTE = ('The kernel that decodes: it reads the weights once per launch. rows_differing adds every row count, position and set of '
               'neighbours against its own one-row result.')
ORDINARY_NOTE = ('The distance of the one-row result from the arithmetic that decoding used before. The two may round differently, so this is '
                 'not part of rows_differing.')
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
# The step probe. Routes: the arithmetic before SW-7689, that attention between the present
# products, and the present step with at most 8 (its own tile), 4, 2 or 1 heads per block.
STEP_POLICIES = {
    'glimmer-draft-native-step-probe-bf16-gpu1-v1': (1, 'bf16', 'native-bf16kv', 'bf16'),
    'glimmer-draft-native-step-probe-w8a16-gpu1-v1': (1, 'candle_q8', 'w8a16-bf16kv', 'bf16'),
    'glimmer-draft-native-optimised-step-probe-bf16-gpu1-v1': (1, 'bf16', 'native-bf16kv', 'bf16'),
}
# These policies build the workspace crates as a release does. Dependencies are optimised in every build.
OPTIMISED = {'glimmer-draft-native-optimised-step-probe-bf16-gpu1-v1'}
ROUTES = ['earlier', 'earlier_attention', 'tile_8', 'tile_4', 'tile_2', 'tile_1']
PRESENT = 'tile_8'
# Every round measures whole steps, then the device's own phase times, then phases with a wait at each change.
TIMINGS = ['whole', 'device', 'split']
TILES = [8, 4, 2, 1]
TILE_ROWS = [1, 4]
VISIT, ROUNDS = 3, 12
STEP_CASES = ['short', 'long']
# The guard stops the whole test process, model load included, after this time.
STEP_DEADLINE = 900
STEP_NOTES = ('Whole-step times come from the runs without a split, phases from the split ones. The first step of every visit is dropped.',
              'against_tile_8_ns compares the medians of a route and tile_8 within each round, so a slow period affects both.',
              'readback_wait_ns is how long the host waited for the queued work of an unsplit step. Near zero, the host was the slower side.',
              'device_phases_ns are read from events in the queue of the GPU, without a wait. A phase includes the time in which the GPU waited '
              'for its next launch.',
              'references_ns time the same matrix product and the same copy after every step. When they are slower after one route, the '
              'compute or memory clock is. When only remaining is, its own launches wait.',
              'same_tokens compares rounds that take the routes in the same order. Other rounds use the earlier arithmetic at other '
              'positions, so their tokens may differ.')
DEBUG_NOTE = 'The test build does not optimize the workspace crates that prepare the launches, so host time is larger than in a release.'
OPTIMISED_NOTE = 'The workspace crates are optimised, without debug assertions and overflow checks, as in a release.'
FIXED = ('fixed_order_1_row', 'fixed_order_1_row_4_calls', 'fixed_order_4_rows')
SHARED_COMPARISONS = {'shared_read_1_row_repeated'} | {f'shared_read_{rows}_rows' for rows in SHARED_ROWS[1:]} | {
    f'shared_read_{rows}_rows_{neighbours}_{position}' for rows in SHARED_ROWS[1:] for neighbours in NEIGHBOURS
    for position in range(rows)}
Q8_COMPARISONS = SHARED_COMPARISONS | {'fixed_order_1_row_repeated', 'fixed_order_4_rows', 'shared_read_1_row_against_fixed_order_1_row'}
DENSE_COMPARISONS = Q8_COMPARISONS | {'cublas_1_row_repeated', 'cublas_4_rows', 'batched_4_by_1_row',
                                      'fixed_order_1_row_against_cublas_1_row'} | {
    f'padded_{neighbours}_{position}_against_{base}' for neighbours in NEIGHBOURS
    for position in range(BLOCK) for base in ('1_row', 'padded_zeros_0')}
# How often each call reads the whole matrix.
Q8_READS = dict(zip(FIXED, (1, BLOCK, BLOCK), strict=True), **{f'shared_read_{rows}_rows': 1 for rows in SHARED_ROWS})
DENSE_READS = dict(Q8_READS, cublas_1_row=1, cublas_1_row_4_calls=BLOCK, cublas_4_rows=1, cublas_padded_to_4_rows=1,
                   batched_4_by_1_row=BLOCK)
PHASES = {'remaining', 'base_projections', 'attention', 'kv_tiles', 'lm_head', 'draft_forward', 'draft_context', 'readback'}
REPORT_BYTES = 16*1024**2
SOURCES = ('scripts/ci/glimmer_kernel_probe.py', 'scripts/ci/glimmer_nvfp4_draft_parity.py',
           'crates/llm/candle-llm/src/glimmer_phases.rs', 'crates/llm/candle-llm/src/provider/glimmer/tests/native.rs',
           'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe.rs',
           *(f'crates/kernels/candle-quant-kernels/src/{name}.{kind}' for name in ('moe_gemv', 'block_gemv', 'decode_attention')
             for kind in ('cu', 'rs')))


def placement(policy):
    """The card, build, mode and draft tier of a probe policy, or None."""
    return POLICIES[policy][:4] if policy in POLICIES else STEP_POLICIES.get(policy)


def guard(policy, limits):
    """The step probe gets a shorter deadline than the native proofs, unless it first rebuilds every crate."""
    return dict(limits, deadlineSeconds=STEP_DEADLINE) if policy in STEP_POLICIES and policy not in OPTIMISED else limits


def build_environment(policy):
    """The Cargo settings that an optimised probe adds to the test build. None changes a numeric flag."""
    if policy not in OPTIMISED:
        return {}
    return {f'CARGO_PROFILE_{profile}_{key}': value for profile in ('DEV', 'TEST')
            for key, value in (('OPT_LEVEL', '3'), ('DEBUG_ASSERTIONS', 'false'), ('OVERFLOW_CHECKS', 'false'))}


def route(kind, request):
    expected = placement(request['policy'])
    if expected is None:
        return None
    _, build, mode, tier = expected
    if (kind != 'draft' or request['backend'] != 'candle-cuda'
            or (request['build'], request['mode'], request['draft_tier']) != (build, mode, tier)
            or (request['layer_residency'], request['offload_policy']) != ('resident', 'resident')
            or any(request[k] is not None for k in ('adapter_origin', 'adapter_digest', 'adapter_reference', 'adapted_bf16_reference'))):
        raise ValueError('the Glimmer kernel probe requires its exact resident draft build without an adapter')
    if request['policy'] in STEP_POLICIES:
        return dict(routes=ROUTES, visit=VISIT, rounds=ROUNDS, cases=STEP_CASES, tiles=TILES, tile_rows=TILE_ROWS, attention=list(CACHES))
    return dict(matrices=POLICIES[request['policy']][4], cases=CASES, samples=SAMPLES, inputs=INPUTS, shared_rows=SHARED_ROWS, adapter_rank=ADAPTER_RANK,
                attention=caches(build))


def caches(build):
    """NVFP4 keeps its own attention, so its run measures none here."""
    return [] if build == 'nvfp4' else list(CACHES)


def active(document):
    return FIELD in document or placement(document.get('request', {}).get('policy')) is not None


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
    """The decoder products with the tested matrix's shape and storage. Each Q8 product is tested itself."""
    own = key.removeprefix(LAYER).removesuffix('.weight')
    return [own] if packed(key, build) else [name for name, shape in PRODUCTS.items() if shape == WIDTHS[key]]


def coverage(keys, build):
    tested = {name for key in keys for name in stands_for(key, build)}
    return dict(untested=[name for name in PRODUCTS if name not in tested], note=COVERAGE_NOTE)


def read_comparison(value, values):
    exact(value, ('values', 'differing', 'max_abs', 'max_ulps', 'expected_rms'), 'comparison')
    count(value['values'], values, values)
    different = count(value['differing'], 0, value['values']) > 0
    # -0 and +0 differ in bits only, so differing values may have no distance.
    if (count(value['max_ulps']) > 0) != (number(value['max_abs']) > 0) or value['max_ulps'] > 0 and not different:
        raise ValueError('kernel probe difference disagrees with its count')
    number(value['expected_rms'])
    return value['differing']


def read_timing(value, weight_bytes):
    exact(value, ('samples', 'median_ns', 'min_ns', 'max_ns', 'weight_bytes_read'), 'timing')
    count(value['samples'], SAMPLES, SAMPLES)
    median = count(value['median_ns'], count(value['min_ns'], 1), count(value['max_ns']))
    if value['weight_bytes_read'] != weight_bytes:
        raise ValueError('wrong kernel probe weight reads')
    return dict(median_ns=median, min_ns=value['min_ns'], max_ns=value['max_ns'])


def block_kernel(differing, medians):
    """How far rows depend on their block, and each block's time in one-row times."""
    return dict(rows_differing=sum(differing), median_ns=medians, in_one_row_times={rows: medians[rows]/medians[1] for rows in medians})


def whole_blocks(rows):
    """The input rows that fill blocks of `rows`."""
    return INPUTS//rows*rows


def ordinary(comparisons, values):
    """Take out and read the comparison with the earlier arithmetic."""
    value = comparisons['1_row_against_ordinary']
    read_comparison(value, values)
    return {name: other for name, other in comparisons.items() if other is not value}, dict(value, note=ORDINARY_NOTE)


def read_adapter(result, rows, columns):
    exact(result, ('comparisons', 'timings'), 'adapter')
    names = {f'{n}_rows': n for n in SHARED_ROWS}
    inputs = {name: whole_blocks(n) for name, n in names.items()} | {name+'_large_neighbours': INPUTS for name in names}
    exact(result['comparisons'], {*inputs, '1_row_against_ordinary'}, 'adapter comparisons')
    exact(result['timings'], names, 'adapter timings')
    comparisons, against_ordinary = ordinary(result['comparisons'], INPUTS*rows)
    return dict(block_kernel([read_comparison(value, inputs[name]*rows) for name, value in comparisons.items()],
                             {n: read_timing(result['timings'][name], 4*ADAPTER_RANK*(rows+columns))['median_ns'] for name, n in names.items()}),
                against_ordinary=against_ordinary)


def read_attention(result, name):
    exact(result, ('cache', 'held', 'comparisons', 'timings'), 'attention')
    if [result['cache'], result['held']] != [name, CACHES[name]]:
        raise ValueError('wrong kernel probe cache')
    names = {f'{n}_rows': n for n in SHARED_ROWS}
    compared = {f'{name}_{neighbours}': n for name, n in names.items() for neighbours in NEIGHBOURS[1:]}
    exact(result['comparisons'], {*compared, '1_row_against_ordinary'}, 'attention comparisons')
    exact(result['timings'], {*names, 'ordinary_1_row'}, 'attention timings')
    comparisons, against_ordinary = ordinary(result['comparisons'], max(SHARED_ROWS)*HEADS*HEAD_DIM)
    differing = [read_comparison(value, compared[key]*HEADS*HEAD_DIM) for key, value in comparisons.items()]
    medians = {key: read_timing(value, 0)['median_ns'] for key, value in result['timings'].items()}
    return dict(cache=name, held=result['held'], ordinary_1_row_ns=medians.pop('ordinary_1_row'), against_ordinary=against_ordinary,
                **block_kernel(differing, {n: medians[key] for key, n in names.items()}))


def read_matrix(result, key, build):
    exact(result, ('tensor', 'dtype', 'rows', 'columns', 'weight_bytes', 'comparisons', 'timings', 'adapter'), 'matrix')
    rows, columns = WIDTHS[key]
    dense = not packed(key, build)
    size = 2*rows*columns if dense else rows*columns//32*34
    if [result[k] for k in ('tensor', 'dtype', 'rows', 'columns', 'weight_bytes')] != [key, 'BF16' if dense else 'U8', rows, columns, size]:
        raise ValueError('wrong kernel probe matrix')
    reads = DENSE_READS if dense else Q8_READS
    exact(result['comparisons'], DENSE_COMPARISONS if dense else Q8_COMPARISONS, 'comparisons')
    exact(result['timings'], reads, 'timings')
    blocks = {f'shared_read_{n}_rows': whole_blocks(n) for n in SHARED_ROWS}
    differing = {name: read_comparison(value, blocks.get(name, INPUTS)*rows) for name, value in result['comparisons'].items()}
    timings = {}
    for name, value in result['timings'].items():
        timings[name] = read_timing(value, reads[name]*size)
        timings[name]['weight_gb_per_second'] = value['weight_bytes_read']/value['median_ns']
    timings['fixed_order_4_rows']['note'] = FOUR_READS_NOTE
    bounds = dict(derived=True, best_ns=timings['fixed_order_1_row']['median_ns'],
                  worst_ns=timings['fixed_order_4_rows']['median_ns'], note=BOUNDS_NOTE)
    shared = dict(block_kernel([differing[name] for name in SHARED_COMPARISONS],
                               {n: timings[f'shared_read_{n}_rows']['median_ns'] for n in SHARED_ROWS}), note=SHARED_NOTE)
    return dict(tensor=key, shape=[rows, columns], stands_for=stands_for(key, build), timings=timings, one_weight_read_per_block=bounds,
                shared_read=shared, adapter=read_adapter(result['adapter'], rows, columns), differing=differing)


def read_clock(value, split, extra=(), device=False):
    exact(value, {'total_ns', 'tiles', 'phases', 'device_phases', *extra}, 'clock')
    total = count(value['total_ns'], 1)
    count(value['tiles'])
    if device:
        exact(value['device_phases'], PHASES, 'device phases')
        for spent in value['device_phases'].values():
            count(spent)
    elif value['device_phases'] is not None:
        raise ValueError('only a device run has device phases')
    if not split:
        if value['phases'] is not None:
            raise ValueError('an unsplit kernel probe run has phases')
        return
    exact(value['phases'], PHASES, 'phases')
    if sum(count(spent) for spent in value['phases'].values()) > total:
        raise ValueError('kernel probe phases exceed their step')


def read_step(step, split, device=False):
    read_clock(step, split, ('rows', 'accepted', 'draft_rows', 'readback_wait_ns', 'tile_limits', 'references'), device)
    if device:
        exact(step['references'], ('compute_ns', 'copy_ns'), 'references')
        for spent in step['references'].values():
            count(spent, 1)
    elif step['references'] is not None:
        raise ValueError('only a device run has references')
    count(step['tile_limits'])
    count(step['readback_wait_ns'], 0, step['total_ns'])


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
        exact(clock, ('split', 'device', 'prefill', 'steps'), 'run clock')
        if run['draft'] is not draft or clock['split'] is not split or clock['device'] is not False or not isinstance(clock['steps'], list):
            raise ValueError('wrong kernel probe run order')
        count(run['prompt_tokens'], 1)
        count(run['generated_tokens'], 1, case['max_new_tokens'])
        count(run['accepted_tokens'], 0, count(run['proposed_tokens']))
        count(run['elapsed_ns'], 1)
        read_clock(clock['prefill'], split)
        for step in clock['steps']:
            read_step(step, split)
            count(step['accepted'], 0, count(step['rows'], 1, BLOCK if draft else 1)-1)
            count(step['draft_rows'], step['rows'] if step['rows'] > 1 else 0, DRAFT_ROWS if draft else 0)
        name = ('draft' if draft else 'plain')+('_split' if split else '')
        rows = BLOCK if draft else 1
        summary[name] = dict(prefill=clock['prefill'], step=median_steps([s for s in clock['steps'] if s['rows'] == rows]))
    block, token = summary['draft']['step'], summary['plain']['step']
    ratio = block['total_ns']/token['total_ns'] if block and token else None
    return dict(case=case['case'], same_tokens=result['same_tokens'], block_in_plain_tokens=ratio, **summary)


def spread(values):
    """The median, quartiles and extremes of at least two values."""
    low, middle, high = statistics.quantiles(values, n=4, method='inclusive')
    return dict(samples=len(values), median=middle, quartiles=[low, high], range=[min(values), max(values)])


def read_tiles(result, name):
    exact(result, ('cache', 'held', 'tiles'), 'tile cache')
    if [result['cache'], result['held']] != [name, CACHES[name]]:
        raise ValueError('wrong kernel probe cache')
    for (rows, tile), value in zip([(rows, tile) for rows in TILE_ROWS for tile in TILES], result['tiles'], strict=True):
        exact(value, ('rows', 'tile', 'comparison'), 'tile')
        if [value['rows'], value['tile']] != [rows, tile]:
            raise ValueError('wrong kernel probe tile')
        if read_comparison(value['comparison'], rows*HEADS*HEAD_DIM):
            raise ValueError('an attention tile changed the bits of the decode attention')
    return name


def read_steps(result, case):
    """The step times and phases of each route over all rounds of one request."""
    exact(result, ('case', 'prompt_tokens', 'same_tokens', 'runs'), 'step case')
    if result['case'] != case or type(result['same_tokens']) is not bool:
        raise ValueError('wrong kernel probe step case')
    count(result['prompt_tokens'], 1)
    measured = {name: [] for name in ROUTES}
    order = [(number, timing) for number in range(ROUNDS) for timing in TIMINGS]
    for (number, timing), run in zip(order, result['runs'], strict=True):
        exact(run, ('round', 'reused', 'clock'), 'step run')
        exact(run['clock'], ('split', 'device', 'prefill', 'steps'), 'run clock')
        split, device = timing == 'split', timing == 'device'
        # A stop token may end a request early.
        steps = run['clock']['steps']
        if run['round'] != number or run['clock']['split'] is not split or run['clock']['device'] is not device or len(steps) > len(ROUTES)*VISIT:
            raise ValueError('wrong kernel probe step run')
        count(run['reused'], 0, result['prompt_tokens']-1)
        read_clock(run['clock']['prefill'], split, device=device)
        for index, step in enumerate(steps):
            read_step(step, split, device)
            if [step['rows'], step['accepted'], step['draft_rows']] != [1, 0, 0]:
                raise ValueError('a timed step must decode one token')
            name = ROUTES[(number+index//VISIT) % len(ROUTES)]
            if step['tile_limits'] != (LAYERS if name.startswith('tile_') else 0):
                raise ValueError('a timed step did not run its route in every layer')
            if index % VISIT:
                measured[name].append((number, timing, step))
    def medians(name):
        by_round = {}
        for number, timing, step in measured[name]:
            if timing == 'whole':
                by_round.setdefault(number, []).append(step['total_ns'])
        return {number: statistics.median(times) for number, times in by_round.items()}
    present = medians(PRESENT)
    routes = {}
    for name, taken in measured.items():
        whole, inside, parts = ([step for _, timing, step in taken if timing == wanted] for wanted in TIMINGS)
        paired = [time-present[number] for number, time in medians(name).items() if number in present]
        routes[name] = dict(step_ns=spread([step['total_ns'] for step in whole]),
                            readback_wait_ns=spread([step['readback_wait_ns'] for step in whole]),
                            against_tile_8_ns=spread(paired), device_step_ns=spread([step['total_ns'] for step in inside]),
                            device_phases_ns={phase: spread([step['device_phases'][phase] for step in inside]) for phase in sorted(PHASES)},
                            references_ns={key: spread([step['references'][key+'_ns'] for step in inside]) for key in ('compute', 'copy')},
                            split_step_ns=spread([step['total_ns'] for step in parts]),
                            phases_ns={phase: spread([step['phases'][phase] for step in parts]) for phase in sorted(PHASES)})
    return dict(case=case, prompt_tokens=result['prompt_tokens'], same_tokens=result['same_tokens'],
                reused=[run['reused'] for run in result['runs']], routes=routes)


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    plan = route('draft', request)
    steps = request['policy'] in STEP_POLICIES
    exact(generation, ('accepted', 'one_matrix', 'requests'), 'generation')
    one = generation['one_matrix']
    exact(one, ('environment', 'attention') if steps else ('environment', 'matrices', 'attention'), 'one matrix')
    environment = one['environment']
    exact(environment, ('cublas_version', 'gpu', 'compute_capability'), 'environment')
    count(environment['cublas_version'], 1)
    if (generation['accepted'] is not False or not isinstance(environment['gpu'], str) or not environment['gpu']
            or not isinstance(environment['compute_capability'], list) or len(environment['compute_capability']) != 2):
        raise ValueError('wrong kernel probe result')
    for part in environment['compute_capability']:
        count(part)
    if steps:
        return dict(accepted=False, environment=environment,
                    same_bits=[read_tiles(result, name) for name, result in zip(CACHES, one['attention'], strict=True)],
                    requests=[read_steps(result, case) for case, result in zip(STEP_CASES, generation['requests'], strict=True)],
                    phase_notes=PHASE_NOTES,
                    notes=(*STEP_NOTES, OPTIMISED_NOTE if request['policy'] in OPTIMISED else DEBUG_NOTE))
    matrices = [read_matrix(result, key, request['build']) for key, result in zip(plan['matrices'], one['matrices'], strict=True)]
    attention = [read_attention(result, name) for name, result in zip(plan['attention'], one['attention'], strict=True)]
    cases = [read_case(result, case) for case, result in zip(CASES, generation['requests'], strict=True)]
    return dict(accepted=False, environment=environment, coverage=coverage(plan['matrices'], request['build']), matrices=matrices,
                attention=attention, requests=cases, phase_notes=PHASE_NOTES)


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
    parity.exact_keys(runtime, parity.RUNTIME_STRINGS | parity.RUNTIME_INTEGERS-{'parity_extra_bytes'} | parity.RUNTIME_NULLS, 'kernel probe runtime')
    g.quant_native.verify_identity(document, runtime)
    g.verify_pair(document, runtime)
    return summarize(request, child['generation'])


def seal(out, document, run, attempt, *, bindings, plan_sha, **execution):
    from scripts.ci import glimmer_native as g

    path = out/'rows/native.json'
    if (native.linked(path) or not path.is_file() or {entry.name for entry in path.parent.iterdir()} != {'native.json'}
            or digest(out/'plan.json') != plan_sha or (out/'receipt.json').exists()):
        raise ValueError('kernel probe may publish only its measurements')
    result = verify_child(document, raw.read_json(path), bindings, plan_sha)
    files = g.proof_files(out)
    if set(files) != g.BASE_OUTPUTS or sum((out/name).stat().st_size for name in files) > REPORT_BYTES:
        raise ValueError('kernel probe has foreign or oversized output')
    write(out/'diagnostic.json', dict(schema=SCHEMA, accepted=False, run_id=run, run_attempt=attempt, source=document['source'],
          request=document['request'], proof=document['proof'], model=document['model'], draft=document['draft'], policy=document['policy'],
          plan_sha256=plan_sha, bindings=bindings, files=files, result=result, **execution))
    print(json.dumps(dict(diagnostic=SCHEMA, run_id=run, source=document['source']['revision'], **result)))
