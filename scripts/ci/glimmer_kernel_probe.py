"""Nonqualifying probe of one-row and block Glimmer kernels on CUDA (SW-7682, SW-7689).

It reports how many output values change with the row count, the row position
and the neighbouring rows, and where the time of a verified block goes. It has
no limits, always records accepted=false, and cannot be read as a proof.
"""
import json
import math
import shutil
import statistics

from scripts.ci import glimmer_mlx_exact_probe as mlx_exact
from scripts.ci import glimmer_mlx_pieces_probe as mlx_pieces
from scripts.ci import glimmer_mlx_speed_probe as mlx_speed
from scripts.ci import glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-kernel-probe-diagnostic-v9'
FIELD = 'kernel_probe'
SAMPLES = 41
INPUTS = 16
BLOCK = 4
# How the memory pool of a cold request starts, and the ends of a request.
POOLS = ('kept', 'released', 'full')
EXITS = ('finished', 'cancelled', 'panicked', 'group')
CASES = [dict(case='short', max_new_tokens=48), dict(case='long', max_new_tokens=32)]
DRAFT_ROWS = 16
# Row counts of the kernels that BF16 and W8A16 decode with, and the rank of the generated adapter.
SHARED_ROWS = [1, 2, 3, 4, 5, 8]
ADAPTER_RANK = 16
NEIGHBOURS = ('zeros', 'other', 'large')
# Generated attention caches, with their positions before the step.
CACHES = dict(global_short=600, local_wrapped=2295, global_long=17161)
HEADS, HEAD_DIM = 32, 128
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
                 'product, so its run tests none here; the packed probe tests them.')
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
               'Prefill also includes tokenizing and request setup.',
               'A request keeps the memory that it frees until it ends. The released runs hand it back to the driver at every device wait, '
               'as before. The full runs start with as much idle memory in the pool as the request is priced at. The others start with an empty pool.',
               'request_bytes is the most that the pool held for the request, unused parts included, and live_bytes the most that was in use. '
               'price_covers_pool compares request_bytes with the price that admits the request and with the prefix cache.',
               'The state after a request is read before anything waits. released_by_wait_bytes is what a wait then still handed back.')
# The pool probe (SW-7688): the most tokens of each lane's answer. More than one lane makes a group.
POOL_CASES = [dict(case='long_answer', max_new_tokens=[2048]), dict(case='shrinking_group', max_new_tokens=[16, 128, 256]),
              dict(case='image', max_new_tokens=[64])]
READING = 16
# Policy: physical card, build, mode, draft tier and the matrices of the one-matrix test.
POLICIES = {
    'glimmer-draft-native-kernel-probe-bf16-gpu1-v1':
        (1, 'bf16', 'native-bf16kv', 'bf16', [*DENSE, MLP+'gate_proj.weight', MLP+'down_proj.weight', 'lm_head.weight']),
    'glimmer-draft-native-kernel-probe-w8a16-gpu1-v1':
        (1, 'candle_q8', 'w8a16-bf16kv', 'bf16', [*DENSE, *Q8, MLP+'down_proj.weight', 'lm_head.weight']),
    'glimmer-draft-native-kernel-probe-nvfp4kv-gpu1-v1': (1, 'nvfp4', 'mixed-nvfp4kv', 'nvfp4', []),
}
# The packed probe (SW-7688): the loaded model's own products and its packed global cache.
PACKED_POLICIES = {
    'glimmer-draft-native-packed-probe-w4a16-q4kv-gpu1-v1': (1, 'int4', 'w4a16-q4kv', 'int4'),
    'glimmer-draft-native-packed-probe-w4a8-q4kv-gpu1-v1': (1, 'int4', 'w4a8-q4kv', 'int4'),
    'glimmer-draft-native-packed-probe-nvfp4kv-gpu1-v1': (1, 'nvfp4', 'mixed-nvfp4kv', 'nvfp4'),
}
POOL_POLICIES = {
    'glimmer-draft-native-pool-probe-bf16-gpu1-v1': (1, 'bf16', 'native-bf16kv', 'bf16'),
    'glimmer-draft-native-pool-probe-w4a16-q4kv-gpu1-v1': (1, 'int4', 'w4a16-q4kv', 'int4'),
    'glimmer-draft-native-pool-probe-nvfp4kv-gpu1-v1': (1, 'nvfp4', 'mixed-nvfp4kv', 'nvfp4'),
}
# The before/after probe (SW-7689): one launch each for Q and K, and K and V read in place.
WORK_POLICIES = {
    'glimmer-draft-native-before-after-probe-bf16-gpu1-v1': (1, 'bf16', 'native-bf16kv', 'bf16'),
    'glimmer-draft-native-before-after-probe-w4a8-q4kv-gpu1-v1': (1, 'int4', 'w4a8-q4kv', 'int4'),
}
# The kinds of work, and whether a layer of each does Q and K separately and copies K and V.
WORK = dict(before=(True, True), one_launch=(False, True), in_place=(True, False), after=(False, False))
WORK_CASES = ('short', 'long')
STEPS, VISIT, ROUNDS, DRAFT_ROUNDS, LAYERS = 48, 6, 4, 2, 52
WORK_NOTES = ('before is the work of commit e25d851de, run by the present program. one_launch and in_place have one of the two changes, and after has both.',
              'A request does one kind of work, or, when mixed, visits all four for six steps each. first is a step after one of another kind, '
              'later a step after one of its own kind, and after_prefill the first of a request. The native result keeps every step.',
              'saved_ns is the median of the before steps less that of the kind, over later steps of the same requests, prompt and row count.',
              'differing counts the logits of all tokens that change against a plain request with the work before, prompt included.')
PACKED_PRODUCTS = {'q_proj': (4096, 6656), 'k_proj': (256, 6656), 'o_proj': (6656, 4096), 'mlp_gate': (19968, 6656),
                   'mlp_down': (6656, 19968), 'lm_head': (202048, 6656)}
# The W4A4 products, whose launches always have whole tiles of rows.
TILE_PRODUCTS = dict(int4=[], nvfp4=['mlp_gate', 'mlp_down'])
TILE = 16
# A whole piece of a long prompt, and the keys its attention decodes at once.
PIECE = 256
KEY_TILES = [256, 2048]
# Row counts of the repeated attention timing, in three orders, and the calls between two device waits of its bursts.
SWEEPS = [[5, 1, 8, 3, 6, 2, 7, 4], [2, 7, 4, 8, 1, 5, 3, 6], [8, 6, 3, 1, 7, 4, 2, 5]]
BURST = 8
PACKED_CACHES = dict(global_short=600, global_long=17161)
MASKS = {'global': 17161, 'local': 2303}
PACKED_NOTES = ('Products are those of the loaded model in layer 0, on the route of a decode step. rows_differing adds every row count, '
                'position and set of neighbours against its own one-row result.',
                'draft_tile holds the product of a drafter block of 16 rows, and prompt_piece that of 256 prompt rows. A prompt may round '
                'differently from a decode step. in_blocks_ns is the time of the same 256 rows on the route of a decode step.',
                'attention sweeps time each row count three times, in three orders. burst_ns is the time of one call when eight run between two device waits.',
                'Times named kept are taken while the pool keeps freed memory, as during a request. The others include mapping it again.',
                'errors is the distance of 16 rows from the FP64 sums of the same operands, on the route of a decode step and as a prompt '
                'piece. not_nearest counts values that are not the BF16 value nearest to that sum.',
                'masks compares the causal masks that the GPU builds with those of the host.',
                'tile_positions counts the values of a row that change with its place among 16 rows, for each place. All zero means '
                'that a W4A4 row does not depend on its place or its neighbours.',
                'packed_against_decoded compares the attention over the packed cache with the BF16 attention over its decoded rows.',
                'INT4 decode steps, drafter blocks and prompts read their weights through one function, so a wrong weight value would change '
                'all of them alike and not show here. The CUDA test kernels_repeat_the_reference_bits compares those values with the host.',
                'Not tested here: adapters, grouped requests and left-padded caches, warm prefix caches, the local attention of these '
                'modes, neighbours that are NaN or infinite, layers other than 0, and the v, attention gate and MLP up products.')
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
           'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe/before_after.rs',
           'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe/packed.rs',
           'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe/pool_price.rs',
           'crates/llm/candle-llm/src/modelopt/glimmer.rs', 'crates/layers/candle-layers/src/glimmer_int4.rs',
           'crates/layers/candle-layers/src/attention.rs',
           'crates/kernels/candle-quant-kernels/src/cuda_mempool.rs', 'crates/kernels/candle-quant-kernels/src/pool_retention.rs',
           'crates/llm/candle-llm/src/provider/glimmer.rs',
           'crates/llm/candle-llm/src/models/llama.rs', 'crates/llm/candle-llm/src/models/llama/glimmer_rms.rs',
           'crates/llm/candle-llm/src/primitives/kv_cache.rs', 'crates/llm/candle-llm/src/primitives/step_kv_cache.rs',
           'crates/kernels/candle-quant-kernels/src/nvfp4_gemv.cu', 'crates/kernels/candle-quant-kernels/src/nvfp4_weight.rs',
           *(f'crates/kernels/candle-quant-kernels/src/{name}.{kind}' for name in ('moe_gemv', 'block_gemv', 'decode_attention', 'glimmer_rms')
             for kind in ('cu', 'rs')))


def placement(policy):
    """The card, build, mode and draft tier of a probe policy, or None."""
    return POLICIES[policy][:4] if policy in POLICIES else (PACKED_POLICIES | POOL_POLICIES | WORK_POLICIES).get(policy)


# The probes of the MLX builds, and the registered guard of each.
MLX = {**{policy: mlx_speed for policy in mlx_speed.BUILDS}, mlx_exact.POLICY: mlx_exact, mlx_pieces.POLICY: mlx_pieces}
MLX_GUARDS = {**mlx_speed.GUARDS, mlx_exact.POLICY: mlx_exact.GUARD, mlx_pieces.POLICY: mlx_pieces.GUARD}


def route(kind, request):
    if request['policy'] in MLX:
        return MLX[request['policy']].route(kind, request)
    expected = placement(request['policy'])
    if expected is None:
        return None
    _, build, mode, tier = expected
    if (kind != 'draft' or request['backend'] != 'candle-cuda'
            or (request['build'], request['mode'], request['draft_tier']) != (build, mode, tier)
            or (request['layer_residency'], request['offload_policy']) != ('resident', 'resident')
            or any(request[k] is not None for k in ('adapter_origin', 'adapter_digest', 'adapter_reference', 'adapted_bf16_reference'))):
        raise ValueError('the Glimmer kernel probe requires its exact resident draft build without an adapter')
    if request['policy'] in POOL_POLICIES:
        return dict(pool_cases=POOL_CASES)
    if request['policy'] in WORK_POLICIES:
        return dict(work=list(WORK), cases=list(WORK_CASES), steps=STEPS, visit=VISIT, rounds=ROUNDS, draft_rounds=DRAFT_ROUNDS)
    if request['policy'] in PACKED_POLICIES:
        return dict(products=list(PACKED_PRODUCTS), tile_products=TILE_PRODUCTS[build], cases=CASES, samples=SAMPLES, inputs=INPUTS,
                    shared_rows=SHARED_ROWS, tile=TILE, piece=PIECE, key_tiles=KEY_TILES, sweeps=SWEEPS, burst=BURST,
                    attention=list(PACKED_CACHES), masks=list(MASKS))
    return dict(matrices=POLICIES[request['policy']][4], cases=CASES, samples=SAMPLES, inputs=INPUTS, shared_rows=SHARED_ROWS,
                adapter_rank=ADAPTER_RANK, attention=caches(build))


def caches(build):
    """NVFP4 keeps its own attention, so its run measures none here."""
    return [] if build == 'nvfp4' else list(CACHES)


def guard_policy(policy):
    return MLX_GUARDS[policy] if policy in MLX else f'glimmer-quant-native-gpu{placement(policy)[0]}-v1'


def build(proof, policy):
    """The proof as this probe builds it. Only a release timing is built as the app is, and not as the proofs are."""
    return dict(proof, **mlx_speed.APP_BUILD) if mlx_speed.release(policy) else proof


def extra_labels(policy):
    return MLX[policy].LABELS if policy in MLX else ()


def sources(policy):
    return MLX[policy].SOURCES if policy in MLX else SOURCES


def active(document):
    policy = document.get('request', {}).get('policy')
    return FIELD in document or policy in MLX or placement(policy) is not None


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


def read_pool(value, extra):
    """What a request added to the pool. A price that does not cover it is reported, not refused."""
    sizes = ('held_bytes', 'idle_bytes', 'peak_bytes', 'live_bytes', 'price_bytes', 'prefix_bytes', 'idle_after_bytes', 'released_by_wait_bytes')
    exact(value, (*sizes, 'kept_after', *extra), 'pool')
    for name in sizes:
        count(value[name])
    if value['idle_bytes'] > value['held_bytes'] or value['peak_bytes'] < value['held_bytes'] or type(value['kept_after']) is not bool:
        raise ValueError('wrong kernel probe pool')
    # Only the scope around a full run is still open after the request.
    if value['kept_after'] is not (value.get('start') == 'full'):
        raise ValueError('the pool keeps freed memory after a request, or stopped before the end of an outer scope')
    # Idle memory at the start serves the request before the pool grows.
    used = value['peak_bytes']-value['held_bytes']+value['idle_bytes']
    # A full pool holds the priced bytes from the start, whatever the request uses.
    covers = None if value.get('start') == 'full' else used <= value['price_bytes']+value['prefix_bytes']
    return dict(value, request_bytes=used, price_covers_pool=covers)


def read_ended(value, extra):
    """The pool of a request that nothing waited for after its end, so its own end handed the memory back."""
    summary = read_pool(value, extra)
    if value['released_by_wait_bytes'] != 0:
        raise ValueError('a request left idle memory in the pool')
    return summary


def read_exit(value, name):
    extra = ('exit', 'kept_during', 'lanes')
    summary = read_ended(value, extra)
    if value['exit'] != name or value['kept_during'] is not True:
        raise ValueError('wrong kernel probe exit, or a request that did not keep its memory')
    lanes = 2 if name == 'group' else 0
    count(value['lanes'], lanes, lanes)
    return summary


def read_exits(values):
    return [read_exit(value, name) for name, value in zip(EXITS, values, strict=True)]


def read_pool_cases(values):
    """The pool of each case against its price. An answer that ended before its limit is reported."""
    runs = [(case, draft) for case in POOL_CASES for draft in ((False,) if len(case['max_new_tokens']) > 1 else (False, True))]
    summary = []
    for (case, draft), value in zip(runs, values, strict=True):
        exact(value, ('case', 'draft', 'prompt_tokens', 'generated_tokens', 'held_over_tokens', 'pool'), 'pool case')
        limits, generated, held = case['max_new_tokens'], value['generated_tokens'], value['held_over_tokens']
        if value['case'] != case['case'] or value['draft'] is not draft:
            raise ValueError('wrong kernel probe pool case')
        count(value['prompt_tokens'], 1)
        # Every lane of a group must have decoded in it.
        for tokens, limit in zip(generated, limits, strict=True):
            count(tokens, 1, limit)
        if not held or [at for at, _ in held] != list(range(0, len(held)*READING, READING)):
            raise ValueError('wrong kernel probe pool readings')
        for _, held_bytes in held:
            count(held_bytes, 1, value['pool']['peak_bytes'])
        summary.append(dict(value, pool=read_ended(value['pool'], ()), whole_answers=generated == limits))
    return summary


def mixed_work(number):
    """The work of each step of a mixed request. Odd rounds visit the kinds backwards."""
    return [list(WORK)[(step//VISIT*(3 if number % 2 else 1)+number) % 4] for step in range(STEPS)]


def read_work_case(result, name):
    """The step times of each kind of work by request, row count and place, and the logits that it changes."""
    exact(result, ('case', 'runs', 'logits'), 'before/after case')
    if result['case'] != name:
        raise ValueError('wrong before/after case')
    ends, kinds = ('before', 'after'), ('before', 'one_launch', 'mixed', 'in_place', 'after')
    expected = [(ends[(at+number) % 2], number, True) for number in range(DRAFT_ROUNDS) for at in range(2)]
    expected += [(kinds[(at+number) % 5], number, False) for number in range(ROUNDS) for at in range(5)]
    groups, texts, reused = {}, [], []
    for (kind, number, draft), run in zip(expected, result['runs'], strict=True):
        exact(run, ('work', 'round', 'draft', 'prompt_tokens', 'prefix_hit_tokens', 'token_ids', 'clock'), 'before/after run')
        exact(run['clock'], ('split', 'prefill', 'steps'), 'run clock')
        steps = run['clock']['steps']
        if [run['work'], run['round'], run['draft'], run['clock']['split']] != [kind, number, draft, False] or not draft and len(steps) != STEPS:
            raise ValueError('wrong before/after run')
        reused.append(count(run['prefix_hit_tokens'], 0, count(run['prompt_tokens'], 1)))
        read_clock(run['clock']['prefill'], False)
        plan, previous = mixed_work(number) if kind == 'mixed' else [kind]*STEPS, None
        for work, step in zip(plan, steps):
            read_clock(step, False, ('rows', 'accepted', 'draft_rows', 'work', 'separate_qk', 'copied_kv'))
            rows = count(step['rows'], 1)
            # One forward of all layers, in blocks too.
            done = [count(step[part]) for part in ('separate_qk', 'copied_kv')]
            if step['work'] != work or done != [LAYERS*part for part in WORK[work]] or not draft and rows != 1:
                raise ValueError('a timed step did not do its own work')
            place = 'after_prefill' if previous is None else 'later' if previous == work else 'first'
            groups.setdefault((draft, kind == 'mixed', rows, place, work), []).append(step['total_ns'])
            previous = work
        texts.append(run['token_ids'])
    steps = []
    for (draft, mixed, rows, place, work), times in groups.items():
        base = groups.get((draft, mixed, rows, place, 'before'))
        saved = statistics.median(base)-statistics.median(times) if base and place == 'later' else None
        steps.append(dict(draft=draft, mixed=mixed, rows=rows, place=place, work=work, steps=len(times), median_ns=statistics.median(times),
                          min_ns=min(times), max_ns=max(times), saved_ns=saved))
    logits = [dict(work=work, draft=draft) for draft, works in ((False, WORK), (True, ends)) for work in works]
    for value, own in zip(result['logits'], logits, strict=True):
        exact(value, ('work', 'draft', 'values', 'differing'), 'logits')
        if dict(work=value['work'], draft=value['draft']) != own or count(value['values'], 1) % WIDTHS['lm_head.weight'][0]:
            raise ValueError('wrong before/after logits')
        count(value['differing'], 0, value['values'])
    return dict(case=name, prompt_tokens=result['runs'][0]['prompt_tokens'], prefix_hit_tokens=sorted(set(reused)),
                same_tokens=all(ids == texts[0] for ids in texts), logits=result['logits'], steps=steps)


def read_case(result, case):
    exact(result, ('case', 'same_tokens', 'runs'), 'case')
    if result['case'] != case['case'] or type(result['same_tokens']) is not bool or not isinstance(result['runs'], list):
        raise ValueError('wrong kernel probe case')
    arms = [(draft, *arm) for draft in (False, True) for arm in ((True, 'kept'), *((False, pool) for pool in POOLS))]
    summary = {}
    for (draft, split, pool), run in zip(arms, result['runs'], strict=True):
        exact(run, ('draft', 'pool', 'clock', 'prompt_tokens', 'generated_tokens', 'proposed_tokens', 'accepted_tokens',
                    'elapsed_ns'), 'run')
        clock = run['clock']
        exact(clock, ('split', 'prefill', 'steps'), 'run clock')
        if run['draft'] is not draft or run['pool'].get('start') != pool or clock['split'] is not split or not isinstance(clock['steps'], list):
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
        name = ('draft' if draft else 'plain')+('_split' if split else '' if pool == 'kept' else '_'+pool)
        rows = BLOCK if draft else 1
        summary[name] = dict(pool=read_pool(run['pool'], ('start',)), prefill=clock['prefill'],
                             step=median_steps([s for s in clock['steps'] if s['rows'] == rows]))
    ratios = {}
    for name, suffix in (('block_in_plain_tokens', ''), ('block_in_plain_tokens_released', '_released'), ('block_in_plain_tokens_full', '_full')):
        block, token = (summary[kind+suffix]['step'] for kind in ('draft', 'plain'))
        ratios[name] = block['total_ns']/token['total_ns'] if block and token else None
    return dict(case=case['case'], same_tokens=result['same_tokens'], **ratios, **summary)


def read_errors(value, values):
    """How far one route's BF16 results are from the FP64 sums."""
    exact(value, ('values', 'not_nearest', 'max_abs', 'rms'), 'errors')
    count(value['not_nearest'], 0, values)
    if value['values'] != values or any(type(value[k]) is not float or not math.isfinite(value[k]) for k in ('max_abs', 'rms')) or (
            not 0 <= value['rms'] <= value['max_abs']):
        raise ValueError('wrong kernel probe errors')
    return value


def read_product(result, name, build):
    """One product of the loaded model: decode launches, a drafter block, a prompt piece and the places in a W4A4 tile."""
    exact(result, ('product', 'rows', 'columns', 'weight_bytes', 'comparisons', 'timings', 'errors'), 'product')
    if (result['product'], result['rows'], result['columns']) != (name, *PACKED_PRODUCTS[name]):
        raise ValueError('wrong kernel probe product')
    errors = result['errors']
    if build == 'int4':
        exact(errors, ('blocks', 'piece'), 'product errors')
        errors = {route: read_errors(value, INPUTS*result['rows']) for route, value in errors.items()}
    elif errors is not None:
        raise ValueError('only INT4 products have an FP64 reference')
    size = count(result['weight_bytes'], 1)
    blocks = {f'{n}_rows': whole_blocks(n) for n in SHARED_ROWS}
    decode = blocks | {f'{n}_rows_{neighbours}_{position}': INPUTS
                       for n in SHARED_ROWS for neighbours in NEIGHBOURS for position in range(n)}
    places = range(TILE) if name in TILE_PRODUCTS[build] else ()
    tiles = {f'tile_{neighbours}_{position}' for neighbours in NEIGHBOURS for position in places}
    exact(result['comparisons'], {*decode, *tiles, 'draft_tile', 'prompt_piece'}, 'product comparisons')
    exact(result['timings'], {*blocks, 'draft_tile', 'prompt_piece', 'prompt_piece_in_blocks', 'prompt_piece_kept', 'prompt_piece_in_blocks_kept'},
          'product timings')
    differing = {key: read_comparison(value, decode.get(key, INPUTS)*result['rows']) for key, value in result['comparisons'].items()}
    medians = {key: read_timing(value, size)['median_ns'] for key, value in result['timings'].items()}
    return dict(product=name, shape=[result['rows'], result['columns']], weight_bytes=size, errors=errors,
                decode=block_kernel([differing[key] for key in decode], {n: medians[f'{n}_rows'] for n in SHARED_ROWS}),
                draft_tile=dict(result['comparisons']['draft_tile'], median_ns=medians['draft_tile']),
                prompt_piece=dict(result['comparisons']['prompt_piece'], median_ns=medians['prompt_piece'],
                                  in_blocks_ns=medians['prompt_piece_in_blocks'], kept_ns=medians['prompt_piece_kept'],
                                  in_blocks_kept_ns=medians['prompt_piece_in_blocks_kept']),
                tile_positions=[sum(differing[f'tile_{neighbours}_{position}'] for neighbours in NEIGHBOURS) for position in places])


def read_sweeps(result):
    """The time of one call of every row count, in the order of the measurements."""
    summary = []
    for order, sweep in zip(SWEEPS, result, strict=True):
        for rows, value in zip(order, sweep, strict=True):
            exact(value, ('rows', 'alone', 'burst'), 'sweep')
            if value['rows'] != rows:
                raise ValueError('wrong kernel probe sweep order')
        summary.append([dict(rows=value['rows'], alone_ns=read_timing(value['alone'], 0)['median_ns'],
                             burst_ns=read_timing(value['burst'], 0)['median_ns']/BURST) for value in sweep])
    return summary


def read_mask(result, name):
    exact(result, ('mask', 'keys', 'values', 'differing', 'timing', 'timing_kept'), 'mask')
    if [result['mask'], result['keys'], result['values']] != [name, MASKS[name], PIECE*MASKS[name]]:
        raise ValueError('wrong kernel probe mask')
    return dict(mask=name, differing=count(result['differing'], 0, result['values']),
                median_ns=read_timing(result['timing'], 0)['median_ns'], kept_ns=read_timing(result['timing_kept'], 0)['median_ns'])


def read_packed_attention(result, name):
    exact(result, ('cache', 'held', 'comparisons', 'timings', 'sweeps', 'sweeps_kept'), 'attention')
    if [result['cache'], result['held']] != [name, PACKED_CACHES[name]]:
        raise ValueError('wrong kernel probe cache')
    blocks = {f'{n}_rows_{neighbours}': n for n in SHARED_ROWS for neighbours in NEIGHBOURS[1:]}
    rows = blocks | dict.fromkeys(('1_row_against_decoded_rows', '1_row_against_ordinary'), max(SHARED_ROWS)) | {
        'prompt_piece_against_narrow_tiles': PIECE}
    exact(result['comparisons'], rows, 'attention comparisons')
    exact(result['timings'], {'ordinary_1_row', *(f'prompt_piece_{keys}_keys{pool}' for keys in KEY_TILES for pool in ('', '_kept')),
                               *(f'{kind}_{n}_rows' for kind in ('packed', 'decoded') for n in SHARED_ROWS)},
          'attention timings')
    differing = {key: read_comparison(value, rows[key]*HEADS*HEAD_DIM) for key, value in result['comparisons'].items()}
    medians = {key: read_timing(value, 0)['median_ns'] for key, value in result['timings'].items()}
    return dict(cache=name, held=result['held'], packed_against_decoded=differing['1_row_against_decoded_rows'],
                decoded_ns={n: medians[f'decoded_{n}_rows'] for n in SHARED_ROWS}, ordinary_1_row_ns=medians['ordinary_1_row'],
                against_ordinary=dict(result['comparisons']['1_row_against_ordinary'], note=ORDINARY_NOTE),
                prompt_piece=dict(result['comparisons']['prompt_piece_against_narrow_tiles'],
                                  median_ns={keys: medians[f'prompt_piece_{keys}_keys'] for keys in KEY_TILES},
                                  kept_ns={keys: medians[f'prompt_piece_{keys}_keys_kept'] for keys in KEY_TILES}),
                sweeps=read_sweeps(result['sweeps']), sweeps_kept=read_sweeps(result['sweeps_kept']),
                **block_kernel([differing[key] for key in blocks], {n: medians[f'packed_{n}_rows'] for n in SHARED_ROWS}))


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    if request['policy'] in MLX:
        return MLX[request['policy']].summarize(request, generation)
    plan = route('draft', request)
    packed_probe = request['policy'] in PACKED_POLICIES
    exact(generation, ('accepted', 'one_matrix', 'requests'), 'generation')
    one = generation['one_matrix']
    pool_probe = request['policy'] in POOL_POLICIES
    work_probe = request['policy'] in WORK_POLICIES
    exact(one, ('environment',) if packed_probe or pool_probe or work_probe else ('environment', 'matrices', 'attention'), 'one matrix')
    environment = one['environment']
    exact(environment, ('cublas_version', 'gpu', 'compute_capability'), 'environment')
    count(environment['cublas_version'], 1)
    if (generation['accepted'] is not False or not isinstance(environment['gpu'], str) or not environment['gpu']
            or not isinstance(environment['compute_capability'], list) or len(environment['compute_capability']) != 2):
        raise ValueError('wrong kernel probe result')
    for part in environment['compute_capability']:
        count(part)
    if work_probe:
        return dict(accepted=False, environment=environment, notes=WORK_NOTES,
                    cases=[read_work_case(result, name) for result, name in zip(generation['requests'], WORK_CASES, strict=True)])
    if pool_probe:
        exact(generation['requests'], ('pool_cases', 'exits'), 'pool probe')
        return dict(accepted=False, environment=environment, phase_notes=PHASE_NOTES,
                    pool_cases=read_pool_cases(generation['requests']['pool_cases']), exits=read_exits(generation['requests']['exits']))
    if packed_probe:
        loaded = generation['requests']
        exact(loaded, ('products', 'attention', 'masks', 'cases', 'exits'), 'packed probe')
        return dict(accepted=False, environment=environment, notes=PACKED_NOTES, phase_notes=PHASE_NOTES,
                    products=[read_product(result, name, request['build'])
                              for name, result in zip(PACKED_PRODUCTS, loaded['products'], strict=True)],
                    attention=[read_packed_attention(result, name) for name, result in zip(PACKED_CACHES, loaded['attention'], strict=True)],
                    masks=[read_mask(result, name) for name, result in zip(MASKS, loaded['masks'], strict=True)],
                    requests=[read_case(result, case) for case, result in zip(CASES, loaded['cases'], strict=True)],
                    exits=read_exits(loaded['exits']))
    matrices = [read_matrix(result, key, request['build']) for key, result in zip(plan['matrices'], one['matrices'], strict=True)]
    attention = [read_attention(result, name) for name, result in zip(plan['attention'], one['attention'], strict=True)]
    exact(generation['requests'], ('cases', 'exits'), 'requests')
    cases = [read_case(result, case) for case, result in zip(CASES, generation['requests']['cases'], strict=True)]
    return dict(accepted=False, environment=environment, coverage=coverage(plan['matrices'], request['build']), matrices=matrices,
                attention=attention, requests=cases, exits=read_exits(generation['requests']['exits']), phase_notes=PHASE_NOTES)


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
