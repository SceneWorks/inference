"""Routing, refusal and result reading of the nonqualifying Glimmer kernel probe. No model or GPU."""
import ast
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.ci import glimmer_kernel_probe as probe, glimmer_native as g
from scripts.media_campaign_supervisor import canonical
from scripts.tests import test_glimmer_nvfp4_draft_parity as fixtures

BF16, W8A16, NVFP4 = probe.POLICIES


def request(policy=BF16):
    _, build, mode, tier, _ = probe.POLICIES[policy]
    return dict(fixtures.request(), policy=policy, build=build, mode=mode, draft_tier=tier,
                base_reference=fixtures.p.BF16 if build == 'bf16' else dict(fixtures.p.BF16, artifact_id=2))


def compared(values):
    return dict(values=values, differing=3, max_abs=.5, max_ulps=2, expected_rms=1.)


def timed(median, read):
    return dict(samples=41, median_ns=median, min_ns=90, max_ns=900, weight_bytes_read=read)


# Row counts of a block, and how many of the 16 inputs fill whole blocks.
BLOCKS = {1: 16, 2: 16, 3: 15, 4: 16, 5: 15, 8: 16}


def adapter(rows, columns):
    return dict(comparisons={**{f'{n}_rows': compared(inputs*rows) for n, inputs in BLOCKS.items()},
                             **{f'{n}_rows_large_neighbours': compared(16*rows) for n in BLOCKS},
                             '1_row_against_ordinary': dict(compared(16*rows), differing=70)},
                timings={f'{n}_rows': timed(100+n, 64*(rows+columns)) for n in BLOCKS})


def attention(name, held):
    return dict(cache=name, held=held, comparisons={**{f'{n}_rows_{kind}': compared(n*4096) for n in BLOCKS for kind in ('other', 'large')},
                                                          '1_row_against_ordinary': dict(compared(8*4096), differing=90)},
                timings={**{f'{n}_rows': timed(100*n, 0) for n in BLOCKS}, 'ordinary_1_row': timed(700, 0)})


def matrix(key, build):
    rows, columns = probe.WIDTHS[key]
    dense = build == 'bf16' or 'mlp.gate' not in key and 'mlp.up' not in key
    size = rows*columns*2 if dense else rows*columns//32*34
    names, reads = (probe.DENSE_COMPARISONS, probe.DENSE_READS) if dense else (probe.Q8_COMPARISONS, probe.Q8_READS)
    return dict(tensor=key, dtype='BF16' if dense else 'U8', rows=rows, columns=columns, weight_bytes=size,
                comparisons={name: compared({'shared_read_3_rows': 15, 'shared_read_5_rows': 15}.get(name, 16)*rows) for name in names},
                timings={name: timed(100*n, n*size) for name, n in reads.items()}, adapter=adapter(rows, columns))


def clock(total, split, **extra):
    phases = {name: total//8 for name in probe.PHASES} if split else None
    return dict(total_ns=total, tiles=0, phases=phases, **extra)


def memory():
    """A pool with 10 idle bytes, which grows by 20 for a request that is priced at 25."""
    return dict(held_bytes=50, idle_bytes=10, peak_bytes=70, price_bytes=25, prefix_bytes=5, kept_after=False, live_bytes=18, idle_after_bytes=3,
                released_by_wait_bytes=0)


def generation(policy=BF16):
    _, build, *_, keys = probe.POLICIES[policy]
    requests = []
    for case in probe.CASES:
        runs = []
        for draft in (False, True):
            for split, pool in ((True, 'kept'), *((False, pool) for pool in probe.POOLS)):
                # The middle block has the median time. The short last block must not count.
                steps = ([clock(t, split, rows=4, accepted=3, draft_rows=16) for t in (900, 400, 300)]+[clock(8, split, rows=2, accepted=0, draft_rows=2)]
                         if draft else [clock(t, split, rows=1, accepted=0, draft_rows=0) for t in (100, 80, 160)])
                if pool == 'released':  # Twice the time of a block, and the same of a token.
                    steps = [dict(step, total_ns=step['total_ns']*(1+draft)) for step in steps]
                runs.append(dict(draft=draft, pool=dict(memory(), start=pool, kept_after=pool == 'full'), clock=dict(split=split, prefill=clock(800, split), steps=steps), prompt_tokens=9,
                                 generated_tokens=5, proposed_tokens=4, accepted_tokens=3, elapsed_ns=5000))
        requests.append(dict(case=case['case'], same_tokens=True, runs=runs))
    environment = dict(cublas_version=120900, gpu='test', compute_capability=[12, 0])
    caches = {} if policy == NVFP4 else dict(global_short=600, local_wrapped=2295, global_long=17161)
    exits = [dict(memory(), exit=name, kept_during=True, lanes=2*(name == 'group')) for name in probe.EXITS]
    return dict(accepted=False, requests=dict(cases=requests, exits=exits), one_matrix=dict(
        environment=environment, matrices=[matrix(key, build) for key in keys], attention=[attention(*cache) for cache in caches.items()]))


PACKED = list(probe.PACKED_POLICIES)


def packed_request(policy):
    _, build, mode, tier = probe.PACKED_POLICIES[policy]
    return dict(fixtures.request(), policy=policy, build=build, mode=mode, draft_tier=tier, base_reference=dict(fixtures.p.BF16, artifact_id=2))


def packed_generation(policy):
    """The packed probe's measurements, with every row equal but the numbered exceptions of a test."""
    def same(values): return dict(values=values, differing=0, max_abs=0., max_ulps=0, expected_rms=1.)
    products = []
    for name, (rows, columns) in probe.PACKED_PRODUCTS.items():
        tiled = policy == PACKED[2] and name.startswith('mlp_')
        comparisons = {**{f'{n}_rows': same(inputs*rows) for n, inputs in BLOCKS.items()},
                       **{f'{n}_rows_{kind}_{at}': same(16*rows) for n in BLOCKS for kind in probe.NEIGHBOURS for at in range(n)},
                       **{f'tile_{kind}_{at}': same(16*rows) for kind in probe.NEIGHBOURS for at in range(16) if tiled},
                       'draft_tile': same(16*rows), 'prompt_piece': compared(16*rows)}
        products.append(dict(product=name, rows=rows, columns=columns, weight_bytes=77, comparisons=comparisons,
                             errors=None if policy == PACKED[2] else {
                                 route: dict(values=16*rows, not_nearest=wrong, max_abs=.5, rms=.25) for route, wrong in (('blocks', 1), ('piece', 9))},
                             timings={**{f'{n}_rows': timed(100+n, 77) for n in BLOCKS}, 'draft_tile': timed(400, 77),
                                      'prompt_piece': timed(500, 77), 'prompt_piece_in_blocks': timed(600, 77),
                                      'prompt_piece_kept': timed(150, 77), 'prompt_piece_in_blocks_kept': timed(250, 77)}))
    caches = [dict(cache=name, held=held, comparisons={**{f'{n}_rows_{kind}': same(n*4096) for n in BLOCKS for kind in ('other', 'large')},
                                                       '1_row_against_decoded_rows': same(8*4096), '1_row_against_ordinary': compared(8*4096),
                                                       'prompt_piece_against_narrow_tiles': compared(256*4096)},
                   timings={**{f'{kind}_{n}_rows': timed(base*n, 0) for kind, base in (('packed', 100), ('decoded', 90)) for n in BLOCKS},
                            'ordinary_1_row': timed(700, 0), 'prompt_piece_256_keys': timed(800, 0), 'prompt_piece_2048_keys': timed(200, 0),
                            'prompt_piece_256_keys_kept': timed(750, 0), 'prompt_piece_2048_keys_kept': timed(180, 0)},
                   sweeps=[[dict(rows=n, alone=timed(90+n, 0), burst=timed(8*(100+n), 0)) for n in order] for order in probe.SWEEPS],
                   sweeps_kept=[[dict(rows=n, alone=timed(91+n, 0), burst=timed(8*(90+n), 0)) for n in order] for order in probe.SWEEPS])
              for name, held in (('global_short', 600), ('global_long', 17161))]
    masks = [dict(mask=name, keys=keys, values=256*keys, differing=0, timing=timed(100, 0), timing_kept=timed(95, 0)) for name, keys in (('global', 17161), ('local', 2303))]
    value = generation(NVFP4)
    return dict(value, one_matrix=dict(environment=value['one_matrix']['environment']),
                requests=dict(products=products, attention=caches, masks=masks, **value['requests']))


POOL = list(probe.POOL_POLICIES)


def pool_request(policy):
    _, build, mode, tier = probe.POOL_POLICIES[policy]
    return dict(fixtures.request(), policy=policy, build=build, mode=mode, draft_tier=tier,
                base_reference=fixtures.p.BF16 if build == 'bf16' else dict(fixtures.p.BF16, artifact_id=2))


def pool_generation():
    value = generation(NVFP4)
    cases = [dict(case=name, draft=draft, prompt_tokens=9, generated_tokens=tokens, held_over_tokens=[[0, 60], [16, 70]], pool=memory())
             for name, draft, tokens in (('long_answer', False, [2048]), ('long_answer', True, [2000]), ('shrinking_group', False, [16, 128, 256]),
                                         ('image', False, [64]), ('image', True, [64]))]
    return dict(value, one_matrix=dict(environment=value['one_matrix']['environment']),
                requests=dict(pool_cases=cases, exits=value['requests']['exits']))


ONE_ROW, = probe.ONE_ROW_POLICIES


def one_row_request():
    return dict(request(), policy=ONE_ROW)


def one_row_generation():
    """An earlier step takes 60 after another earlier step and 70 otherwise, a present step 69."""
    runs = []
    arms = [(order, pool, read) for order in probe.ORDERS for pool in probe.ONE_ROW_POOLS for read in (False, True)]
    for number in range(probe.ROUNDS):
        for at in range(len(arms)):
            order, pool, read = arms[(at+number*5) % len(arms)]
            steps, previous, energy = [], None, 100
            for earlier in probe.earlier_steps(order, number):
                total = 60 if earlier and previous else 70 if earlier else 69
                energy += total
                gpu = dict(compute_mhz=2000 if total == 60 else 1500, memory_mhz=1750, state=0, limits=4, energy_mj=energy) if read else None
                steps.append(clock(total, False, rows=1, accepted=0, draft_rows=0, earlier=earlier, gpu=gpu))
                previous = earlier
            runs.append(dict(round=number, order=order, pool=pool, read=read, token_ids=[1, 2],
                             clock=dict(split=False, prefill=clock(800, False), steps=steps)))
    value = generation()
    return dict(value, one_matrix=dict(environment=value['one_matrix']['environment']), requests=dict(prompt_tokens=9, runs=runs))


class KernelProbe(unittest.TestCase):
    def test_exact_routes_use_one_guarded_card_and_refuse_other_requests(self):
        for req in (*map(request, probe.POLICIES), *map(packed_request, PACKED), *map(pool_request, POOL), one_row_request()):
            policy = req['policy']
            _, guard, runner = g.exact_request('draft', req, fixtures.SOURCE)
            self.assertEqual(g.quant_native.REGISTERED_CUDA_CARDS[guard['cudaDeviceUuid']], 1)
            self.assertEqual(set(runner), {'self-hosted', 'windows', 'cuda', 'real-weights'})
            for change in (dict(mode='other'), dict(build='mlx_q8'), dict(draft_tier='other'), dict(backend='mlx'),
                           dict(layer_residency='sequential'), dict(offload_policy='sequential'), dict(adapter_origin='bf16'),
                           dict(adapter_digest='x'), dict(adapter_reference=fixtures.p.BF16),
                           dict(adapted_bf16_reference=fixtures.p.BF16)):
                with self.subTest(policy=policy, change=change), self.assertRaisesRegex(ValueError, 'kernel probe requires'):
                    probe.route('draft', dict(req, **change))
            with self.assertRaisesRegex(ValueError, 'kernel probe requires'):
                probe.route('adapter', req)
        self.assertIsNone(probe.route('draft', dict(request(), policy='glimmer-draft-native-gpu1-v1')))

    def test_every_qualification_reader_refuses_the_probe(self):
        req = request()
        for document in ({probe.FIELD: probe.route('draft', req), 'request': dict(req, policy='other')}, dict(request=req)):
            with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
                g.verify_child('draft', document, None, None, None, None, None)
            with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
                g.verify_directory('draft', None, document, None, 1, 1)

    def test_a_published_probe_cannot_be_fetched_as_a_receipt(self):
        import io
        import zipfile
        source = fixtures.SOURCE
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            archive.writestr('plan.json', json.dumps(dict(request=request())))
            for name in ('rows/native.json', 'receipt.json'):
                archive.writestr(name, '{}')
        data = stream.getvalue()
        coordinate = dict(source_sha=source, run_id=1, run_attempt=1, artifact_id=2, artifact_sha256=hashlib.sha256(data).hexdigest())
        run = dict(id=1, run_attempt=1, head_sha=source, event='workflow_dispatch', path=g.CALLER, status='completed',
                   conclusion='success', head_repository=dict(full_name='SceneWorks/inference'))
        meta = dict(id=2, expired=False, name=f'glimmer-draft-{source}-1-1', digest='sha256:'+coordinate['artifact_sha256'],
                    workflow_run=dict(id=1, head_sha=source))
        with (mock.patch.object(g, 'git', return_value=source), mock.patch.object(g.native, 'repository_identity'),
              mock.patch.object(g.adapter_ctrl, 'verify_ancestor'), mock.patch.object(g.bf16_art, 'api', side_effect=[run, meta]),
              mock.patch.object(g, 'archive_bytes', return_value=data),
              mock.patch.object(g, 'plan', return_value=dict(request=request()))):
            with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
                g.fetch_verified_receipt('draft', coordinate, Path('unused'))

    def test_summary_uses_medians_of_whole_blocks_and_nominal_weight_reads(self):
        for policy in probe.POLICIES:
            result = probe.summarize(request(policy), generation(policy))
            self.assertIs(result['accepted'], False)
            self.assertEqual([m['tensor'] for m in result['matrices']], probe.POLICIES[policy][4])
            for case in result['requests']:
                self.assertEqual((case['block_in_plain_tokens'], case['block_in_plain_tokens_released']), (4, 8))
                self.assertEqual(case['block_in_plain_tokens_full'], 4)
                self.assertEqual([case[name]['pool']['price_covers_pool'] for name in ('plain', 'draft_released', 'plain_full')], [True, True, None])
                self.assertEqual((case['draft']['step']['steps'], case['plain']['step']['steps']), (3, 3))
                self.assertEqual((case['draft']['step']['draft_rows'], case['plain']['step']['draft_rows']), ([16]*3, [0]*3))
                self.assertIsNone(case['draft']['step']['phases'])
                self.assertEqual(case['draft_split']['step']['phases']['lm_head'], 50)
        one = probe.summarize(request(), generation())['matrices'][3]['timings']
        size = 2*6656*19968
        self.assertEqual(one['cublas_4_rows']['weight_gb_per_second'], size/100)
        self.assertEqual(one['cublas_1_row_4_calls']['weight_gb_per_second'], 4*size/400)

    def test_the_decoding_kernels_report_block_times_and_every_changed_row(self):
        value = generation(W8A16)
        for key, result in zip(probe.POLICIES[W8A16][4], value['one_matrix']['matrices'], strict=True):
            for comparison in result['comparisons'].values():
                comparison.update(differing=0, max_abs=0., max_ulps=0)
            result['timings']['shared_read_4_rows'].update(median_ns=130)
            # Equality with the older kernel says nothing about the rows of a block.
            result['comparisons']['shared_read_1_row_against_fixed_order_1_row'].update(differing=5)
        value['one_matrix']['matrices'][1]['comparisons']['shared_read_8_rows_large_7'].update(differing=2)
        result = probe.summarize(request(W8A16), value)
        self.assertEqual([m['shared_read']['rows_differing'] for m in result['matrices']], [0, 2, 0, 0, 0, 0, 0])
        for m in result['matrices']:
            self.assertEqual(m['shared_read']['in_one_row_times'], {1: 1, 2: 1, 3: 1, 4: 1.3, 5: 1, 8: 1})
            self.assertEqual((m['adapter']['rows_differing'], m['adapter']['median_ns']), (36, {1: 101, 2: 102, 3: 103, 4: 104, 5: 105, 8: 108}))
            self.assertEqual(m['adapter']['against_ordinary'], dict(compared(16*m['shape'][0]), differing=70, note=probe.ORDINARY_NOTE))
        self.assertEqual([(a['cache'], a['rows_differing'], a['ordinary_1_row_ns'], a['in_one_row_times']) for a in result['attention']],
                         [(name, 36, 700, {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 8: 8}) for name in ('global_short', 'local_wrapped', 'global_long')])
        self.assertEqual([a['against_ordinary']['differing'] for a in result['attention']], [90]*3)
        self.assertEqual(probe.summarize(request(NVFP4), generation(NVFP4))['attention'], [])

    def test_the_packed_probe_reports_every_place_and_row_that_changes(self):
        for policy in PACKED:
            value = packed_generation(policy)
            products, caches = value['requests']['products'], value['requests']['attention']
            products[3]['comparisons']['8_rows_large_7'].update(differing=2)
            caches[1]['comparisons']['4_rows_other'].update(differing=3)
            caches[1]['comparisons']['1_row_against_decoded_rows'].update(differing=4)
            value['requests']['masks'][0].update(differing=7)
            if policy == PACKED[2]:
                for kind in probe.NEIGHBOURS:
                    products[4]['comparisons'][f'tile_{kind}_15'].update(differing=5)
            result = probe.summarize(packed_request(policy), value)
            self.assertIs(result['accepted'], False)
            self.assertEqual([p['decode']['rows_differing'] for p in result['products']], [0, 0, 0, 2, 0, 0])
            self.assertEqual([p['tile_positions'] for p in result['products']],
                             [[], [], [], [0]*16, [0]*15+[15], []] if policy == PACKED[2] else [[]]*6)
            self.assertEqual(result['products'][0]['decode']['median_ns'], {n: 100+n for n in BLOCKS})
            first = result['products'][0]
            self.assertEqual((first['draft_tile']['median_ns'], first['draft_tile']['differing']), (400, 0))
            self.assertEqual([first['prompt_piece'][key] for key in ('median_ns', 'in_blocks_ns', 'kept_ns', 'in_blocks_kept_ns', 'differing')], [500, 600, 150, 250, 3])
            self.assertEqual(first['errors'] and {route: e['not_nearest'] for route, e in first['errors'].items()},
                             None if policy == PACKED[2] else dict(blocks=1, piece=9))
            piece = result['attention'][1]['prompt_piece']
            self.assertEqual((piece['median_ns'], piece['kept_ns'], piece['differing']), ({256: 800, 2048: 200}, {256: 750, 2048: 180}, 3))
            # Every row count once in each order, and the time of one call of a burst.
            self.assertEqual([sorted(s['rows'] for s in sweep) for sweep in result['attention'][0]['sweeps']], [list(range(1, 9))]*3)
            self.assertEqual(result['attention'][0]['sweeps'][1][0], dict(rows=2, alone_ns=92, burst_ns=102))
            self.assertEqual(result['attention'][0]['sweeps_kept'][1][0], dict(rows=2, alone_ns=93, burst_ns=92))
            self.assertEqual(result['masks'], [dict(mask='global', differing=7, median_ns=100, kept_ns=95),
                                               dict(mask='local', differing=0, median_ns=100, kept_ns=95)])
            self.assertEqual([(a['cache'], a['rows_differing'], a['packed_against_decoded'], a['ordinary_1_row_ns']) for a in result['attention']],
                             [('global_short', 0, 0, 700), ('global_long', 3, 4, 700)])
            self.assertEqual((result['attention'][0]['median_ns'][4], result['attention'][0]['decoded_ns'][4]), (400, 360))
            self.assertEqual([case['block_in_plain_tokens'] for case in result['requests']], [4, 4])

    def test_wrong_packed_measurements_refuse(self):
        def product(v): return v['requests']['products'][3]
        def cache(v): return v['requests']['attention'][0]
        changes = dict(
            matrices=lambda v: v['one_matrix'].update(matrices=[]),
            extra=lambda v: v['requests'].update(text='private'),
            product_order=lambda v: v['requests']['products'].reverse(),
            product_absent=lambda v: v['requests']['products'].pop(),
            shape=lambda v: product(v).update(rows=6656),
            weight=lambda v: (product(v).update(weight_bytes=0), [t.update(weight_bytes_read=0) for t in product(v)['timings'].values()]),
            reads=lambda v: product(v)['timings']['4_rows'].update(weight_bytes_read=4*77),
            position=lambda v: product(v)['comparisons'].pop('8_rows_large_7'),
            place=lambda v: product(v)['comparisons'].pop('tile_zeros_15'),
            values=lambda v: product(v)['comparisons']['3_rows'].update(values=16*19968),
            prompt=lambda v: product(v)['comparisons'].pop('prompt_piece'),
            timing=lambda v: product(v)['timings'].pop('prompt_piece_in_blocks'),
            cache_order=lambda v: v['requests']['attention'].reverse(),
            cache_absent=lambda v: v['requests']['attention'].pop(),
            cache_values=lambda v: cache(v)['comparisons']['8_rows_large'].update(values=4096),
            cache_decoded=lambda v: cache(v)['comparisons'].pop('1_row_against_decoded_rows'),
            cache_timing=lambda v: cache(v)['timings'].pop('decoded_4_rows'),
            sweep_order=lambda v: cache(v)['sweeps'].reverse(),
            sweep_kept=lambda v: cache(v)['sweeps_kept'].reverse(),
            piece_kept=lambda v: product(v)['timings'].pop('prompt_piece_kept'),
            keys_kept=lambda v: cache(v)['timings'].pop('prompt_piece_256_keys_kept'),
            mask_kept=lambda v: v['requests']['masks'][0].pop('timing_kept'),
            sweep_absent=lambda v: cache(v)['sweeps'][2].pop(),
            mask_values=lambda v: v['requests']['masks'][1].update(values=17161),
            mask_absent=lambda v: v['requests']['masks'].pop(),
            case_absent=lambda v: v['requests']['cases'].pop(),
        )
        for name, change in changes.items():
            value = packed_generation(PACKED[2])
            change(value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                probe.summarize(packed_request(PACKED[2]), value)
        for change in (dict(values=7), dict(not_nearest=16*4096+1), dict(rms=.6), dict(max_abs=float('inf')), dict(rms=1)):
            value = packed_generation(PACKED[0])
            value['requests']['products'][0]['errors']['piece'].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.summarize(packed_request(PACKED[0]), value)
        for policy, errors in ((PACKED[0], None), (PACKED[2], {})):
            value = packed_generation(policy)
            value['requests']['products'][0]['errors'] = errors
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                probe.summarize(packed_request(policy), value)
        # Only the W4A4 products have places in a tile, and the policies do not share results.
        with self.assertRaises(ValueError):
            probe.summarize(packed_request(PACKED[0]), packed_generation(PACKED[2]))
        with self.assertRaises(ValueError):
            probe.summarize(packed_request(PACKED[0]), generation(NVFP4))

    def test_the_packed_native_body_uses_the_same_plan(self):
        text = (g.ROOT/'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe/packed.rs').read_text(encoding='utf-8')
        def listed(source): return [part.strip().strip('"') for part in source.replace('\n', ' ').split(',') if part.strip()]
        self.assertEqual(listed(text.split('const PRODUCTS: [&str; 6] = [', 1)[1].split(']', 1)[0]), list(probe.PACKED_PRODUCTS))
        for name in ('TILE', 'PIECE', 'BURST'):
            self.assertIn(f'const {name}: usize = {getattr(probe, name)};', text)
        for name in ('KEY_TILES', 'SWEEPS'):
            source = text.split(f'const {name}: ', 1)[1].split('= ', 1)[1].split(';', 1)[0]
            self.assertEqual(ast.literal_eval(source), getattr(probe, name))
        for name, keys in probe.MASKS.items():
            self.assertIn(f'("{name}", {keys},', text.replace('_', ''))
        for build, names in probe.TILE_PRODUCTS.items():
            self.assertEqual(listed(text.split(f'"{build}" => &[', 1)[1].split(']', 1)[0]), names)
        for name, held in probe.PACKED_CACHES.items():
            self.assertRegex(text.replace('_', ''), rf'\("{name}", {held}\)'.replace('_', ''))
        for name in ('{count}_rows_{neighbours}_{position}', 'tile_{neighbours}_{position}', 'packed_{count}_rows', 'decoded_{count}_rows', '{count}_rows_{neighbours}',
                     'prompt_piece_{width}_keys', 'prompt_piece_{width}_keys_kept'):
            self.assertIn(f'format!("{name}")', text)
        for name in ('draft_tile', 'prompt_piece', 'prompt_piece_in_blocks', 'prompt_piece_kept', 'prompt_piece_in_blocks_kept', 'prompt_piece_against_narrow_tiles', '1_row_against_decoded_rows', '1_row_against_ordinary', 'ordinary_1_row'):
            self.assertIn(f'"{name}"', text)

    def test_every_decoder_product_has_a_tested_shape_and_gaps_are_named(self):
        # The products of a decoder step in models/llama.rs, written out independently.
        expected = {
            'self_attn.q_proj': {'self_attn.q_proj', 'self_attn.gate_proj'}, 'self_attn.k_proj': {'self_attn.k_proj', 'self_attn.v_proj'},
            'self_attn.o_proj': {'self_attn.o_proj'}, 'mlp.gate_proj': {'mlp.gate_proj', 'mlp.up_proj'},
            'mlp.down_proj': {'mlp.down_proj'}, 'lm_head': {'lm_head'}}
        packed = dict(expected, **{'mlp.gate_proj': {'mlp.gate_proj'}, 'mlp.up_proj': {'mlp.up_proj'}})
        for policy, products in ((BF16, expected), (W8A16, packed), (NVFP4, {})):
            result = probe.summarize(request(policy), generation(policy))
            self.assertEqual({m['tensor'].removeprefix('model.language_model.layers.0.').removesuffix('.weight'): set(m['stands_for'])
                              for m in result['matrices']}, products)
            self.assertEqual(result['coverage']['untested'], [] if products else list(probe.PRODUCTS))
        self.assertEqual(set().union(*expected.values()), set(probe.PRODUCTS))
        self.assertEqual(probe.coverage([probe.MLP+'gate_proj.weight'], 'candle_q8')['untested'],
                         [name for name in probe.PRODUCTS if name != 'mlp.gate_proj'])

    def test_a_single_read_kernel_has_only_derived_bounds(self):
        for matrix_result in probe.summarize(request(W8A16), generation(W8A16))['matrices']:
            bounds = matrix_result['one_weight_read_per_block']
            self.assertEqual((bounds['derived'], bounds['best_ns'], bounds['worst_ns']), (True, 100, 400))
            self.assertIn('four times', matrix_result['timings']['fixed_order_4_rows']['note'])

    def test_requests_are_long_enough_for_full_draft_blocks(self):
        self.assertEqual({case['case']: case['max_new_tokens'] for case in probe.CASES}, dict(short=48, long=32))

    def test_the_workflow_never_publishes_a_probe_under_the_proof_name(self):
        text = (g.ROOT/'.github/workflows/glimmer-draft-native.yml').read_text(encoding='utf-8')
        self.assertIn('      kernel_probe: ${{ steps.plan.outputs.kernel_probe }}\n', text)
        self.assertIn("\n              print('kernel_probe=' + json.dumps('kernel_probe' in plan), file=output)\n", text)
        uploads = [step for step in text.split('      - name: ') if 'actions/upload-artifact@' in step and 'if: failure()' not in step]
        published = [step for step in uploads if "needs.plan.outputs.kernel_probe == 'false'" not in step]
        self.assertEqual(len(published), 1)
        self.assertIn("if: needs.plan.outputs.kernel_probe == 'true' && ", published[0])
        self.assertIn('name: glimmer-kernel-probe-${{ github.sha }}-', published[0])

    def test_a_run_without_a_whole_block_has_no_ratio(self):
        value = generation()
        for run in value['requests']['cases'][1]['runs'][4:]:
            run['clock']['steps'] = run['clock']['steps'][3:]
        case = probe.summarize(request(), value)['requests'][1]
        self.assertIsNone(case['draft']['step'])
        self.assertIsNone(case['block_in_plain_tokens'])

    def test_exits_and_a_price_that_is_too_low_are_reported(self):
        result = probe.summarize(request(), generation())
        self.assertEqual([(e['exit'], e['request_bytes'], e['price_covers_pool']) for e in result['exits']],
                         [(name, 30, True) for name in probe.EXITS])
        value = generation()
        value['requests']['exits'][3].update(prefix_bytes=4)
        self.assertIs(probe.summarize(request(), value)['exits'][3]['price_covers_pool'], False)

    def test_the_pool_probe_reports_each_case_against_its_price(self):
        self.assertEqual([probe.POOL_POLICIES[policy][1:3] for policy in POOL],
                         [('bf16', 'native-bf16kv'), ('int4', 'w4a16-q4kv'), ('nvfp4', 'mixed-nvfp4kv')])
        for policy in POOL:
            value = pool_generation()
            value['requests']['pool_cases'][2]['pool'].update(price_bytes=24)
            result = probe.summarize(pool_request(policy), value)
            self.assertIs(result['accepted'], False)
            self.assertEqual([(c['case'], c['draft'], c['whole_answers'], c['pool']['request_bytes'], c['pool']['price_covers_pool']) for c in result['pool_cases']],
                             [('long_answer', False, True, 30, True), ('long_answer', True, False, 30, True), ('shrinking_group', False, True, 30, False),
                              ('image', False, True, 30, True), ('image', True, True, 30, True)])
            self.assertEqual([e['exit'] for e in result['exits']], list(probe.EXITS))
        def cases(v): return v['requests']['pool_cases']
        changes = dict(
            extra=lambda v: cases(v)[0].update(text='private'),
            order=lambda v: cases(v).reverse(),
            absent=lambda v: cases(v).pop(),
            draft=lambda v: cases(v)[1].update(draft=False),
            not_a_group=lambda v: cases(v)[2].update(generated_tokens=[]),
            prompt=lambda v: cases(v)[0].update(prompt_tokens=0),
            too_many=lambda v: cases(v)[2].update(generated_tokens=[17, 128, 256]),
            readings=lambda v: cases(v)[0].update(held_over_tokens=[]),
            reading_step=lambda v: cases(v)[0].update(held_over_tokens=[[0, 60], [17, 70]]),
            above_the_peak=lambda v: cases(v)[0].update(held_over_tokens=[[0, 71]]),
            kept_after=lambda v: cases(v)[0]['pool'].update(kept_after=True),
            left_idle=lambda v: cases(v)[0]['pool'].update(released_by_wait_bytes=1),
            exits=lambda v: v['requests'].pop('exits'),
        )
        for name, change in changes.items():
            value = pool_generation()
            change(value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                probe.summarize(pool_request(POOL[0]), value)
        with self.assertRaises(ValueError):
            probe.summarize(pool_request(POOL[0]), generation())

    def test_the_pool_native_body_uses_the_same_cases(self):
        text = (g.ROOT/'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe/pool_price.rs').read_text(encoding='utf-8')
        source = text.split('const POOL_CASES: ', 1)[1].split('= ', 1)[1].split(';', 1)[0].replace('&', '')
        self.assertEqual([dict(case=name, max_new_tokens=tokens) for name, tokens in ast.literal_eval(source)], probe.POOL_CASES)
        self.assertIn(f'const READING: usize = {probe.READING};', text)

    def test_the_one_row_probe_reports_each_kind_of_step_by_its_place(self):
        value = one_row_generation()
        read = [r['clock']['steps'][0] for r in value['requests']['runs'] if (r['order'], r['pool'], r['read']) == ('present', 'kept', True)]
        for step, clock_rate in zip(read, (1000, 1400, 1600, 2400), strict=True):
            step['gpu'].update(compute_mhz=clock_rate)
        result = probe.summarize(one_row_request(), value)
        self.assertIs(result['accepted'], False)
        self.assertIs(result['same_tokens'], True)
        rows = {(r['order'], r['kind'], r['place']): r for r in result['steps'] if r['pool'] == 'kept' and r['read']}
        self.assertEqual({key: (r['steps'], r['median_ns']) for key, r in rows.items()}, {
            ('alternate', 'earlier', 'after_prefill'): (2, 70), ('alternate', 'present', 'after_prefill'): (2, 69),
            ('alternate', 'earlier', 'first'): (94, 70), ('alternate', 'present', 'first'): (94, 69),
            ('visits', 'earlier', 'after_prefill'): (2, 70), ('visits', 'present', 'after_prefill'): (2, 69),
            ('visits', 'earlier', 'first'): (14, 70), ('visits', 'present', 'first'): (14, 69),
            ('visits', 'earlier', 'later'): (80, 60), ('visits', 'present', 'later'): (80, 69),
            ('earlier', 'earlier', 'after_prefill'): (4, 70), ('earlier', 'earlier', 'later'): (188, 60),
            ('present', 'present', 'after_prefill'): (4, 69), ('present', 'present', 'later'): (188, 69)})
        self.assertEqual(rows['earlier', 'earlier', 'later']['compute_mhz'], [2000, 2000, 2000])
        self.assertEqual(rows['present', 'present', 'after_prefill']['compute_mhz'], [1000, 1500, 2400])
        self.assertEqual((rows['present', 'present', 'later']['compute_mhz'], rows['present', 'present', 'later']['limits']), ([1500]*3, [4]))
        # One millijoule a nanosecond in this test.
        self.assertEqual([(w['order'], w['pool'], w['median']) for w in result['watts'] if w['order'] == 'visits'],
                         [('visits', 'kept', 1e6), ('visits', 'released', 1e6)])
        self.assertNotIn('compute_mhz', next(r for r in result['steps'] if not r['read']))
        value['requests']['runs'][-1]['token_ids'] = [3]
        self.assertIs(probe.summarize(one_row_request(), value)['same_tokens'], False)

    def test_a_card_without_an_energy_counter_reports_no_power(self):
        value = one_row_generation()
        for run in value['requests']['runs']:
            for step in run['clock']['steps']:
                if run['read']:
                    step['gpu'].update(energy_mj=None, limits=None)
        result = probe.summarize(one_row_request(), value)
        self.assertEqual(result['watts'], [])
        self.assertEqual({tuple(r['limits']) for r in result['steps'] if r['read']}, {()})

    def test_wrong_one_row_measurements_refuse(self):
        def run(v, read): return next(r for r in v['requests']['runs'] if r['read'] is read)
        def step(v, read=True): return run(v, read)['clock']['steps'][3]
        changes = (lambda v: v['requests']['runs'].pop(), lambda v: v['requests']['runs'][0].update(order='visits'),
                   lambda v: v['requests']['runs'][0].update(pool='released'), lambda v: v['requests']['runs'][0].update(round=1),
                   lambda v: v['requests']['runs'][0].update(read=True), lambda v: run(v, True)['clock']['steps'].pop(),
                   lambda v: run(v, True)['clock'].update(split=True), lambda v: v['requests'].update(prompt_tokens=0),
                   lambda v: step(v).update(earlier=not step(v)['earlier']), lambda v: step(v).update(rows=2),
                   lambda v: step(v).update(gpu=None), lambda v: step(v, False).update(gpu=dict(step(v)['gpu'])),
                   lambda v: step(v)['gpu'].update(compute_mhz=None), lambda v: step(v)['gpu'].update(energy_mj=1.5),
                   lambda v: step(v).update(total_ns=0), lambda v: v['one_matrix'].update(matrices=[]))
        for index, change in enumerate(changes):
            value = one_row_generation()
            change(value)
            with self.subTest(index=index), self.assertRaises(ValueError):
                probe.summarize(one_row_request(), value)

    def test_the_one_row_native_body_uses_the_same_plan(self):
        text = (g.ROOT/'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe/one_row.rs').read_text(encoding='utf-8')
        def constant(name): return ast.literal_eval(text.split(f'const {name}: ', 1)[1].split('= ', 1)[1].split(';', 1)[0])
        self.assertEqual(probe.route('draft', one_row_request()), dict(steps=constant('STEPS'), visit=constant('VISIT'), orders=constant('ORDERS'),
                                                                     pools=constant('POOLS'), rounds=constant('ROUNDS')))
        fields = text.split('json!({"compute_mhz"', 1)[1]
        for name in probe.READINGS[1:]:
            self.assertIn(f'"{name}":', fields)

    def test_wrong_measurements_refuse(self):
        def matrices(v): return v['one_matrix']['matrices']
        def first(v): return matrices(v)[0]
        def runs(v): return v['requests']['cases'][0]['runs']
        changes = dict(
            accepted=lambda v: v.update(accepted=True),
            extra=lambda v: v.update(text='private'),
            version=lambda v: v['one_matrix']['environment'].update(cublas_version=0),
            capability=lambda v: v['one_matrix']['environment'].update(compute_capability=[12]),
            order=lambda v: matrices(v).reverse(),
            absent=lambda v: matrices(v).pop(),
            weight=lambda v: first(v).update(weight_bytes=1),
            comparison=lambda v: first(v)['comparisons'].pop('padded_large_3_against_1_row'),
            values=lambda v: first(v)['comparisons']['cublas_4_rows'].update(values=17*4096),
            differing=lambda v: first(v)['comparisons']['cublas_4_rows'].update(differing=16*4096+1),
            equal=lambda v: first(v)['comparisons']['cublas_4_rows'].update(differing=0),
            distance=lambda v: first(v)['comparisons']['cublas_4_rows'].update(max_abs=0.),
            nonfinite=lambda v: first(v)['comparisons']['cublas_4_rows'].update(max_abs=float('inf')),
            timing=lambda v: first(v)['timings'].pop('batched_4_by_1_row'),
            samples=lambda v: first(v)['timings']['cublas_1_row'].update(samples=1),
            median=lambda v: first(v)['timings']['cublas_1_row'].update(median_ns=901),
            reads=lambda v: first(v)['timings']['cublas_1_row'].update(weight_bytes_read=1),
            shared_position=lambda v: first(v)['comparisons'].pop('shared_read_8_rows_zeros_7'),
            shared_timing=lambda v: first(v)['timings'].pop('shared_read_2_rows'),
            shared_reads=lambda v: first(v)['timings']['shared_read_8_rows'].update(weight_bytes_read=8*first(v)['weight_bytes']),
            adapter=lambda v: first(v).pop('adapter'),
            adapter_rows=lambda v: first(v)['adapter']['comparisons'].pop('4_rows_large_neighbours'),
            adapter_values=lambda v: first(v)['adapter']['comparisons']['8_rows'].update(values=8*4096),
            block_values=lambda v: first(v)['comparisons']['shared_read_5_rows'].update(values=16*4096),
            adapter_blocks=lambda v: first(v)['adapter']['comparisons']['3_rows'].update(values=16*4096),
            adapter_ordinary=lambda v: first(v)['adapter']['comparisons'].pop('1_row_against_ordinary'),
            adapter_reads=lambda v: first(v)['adapter']['timings']['1_rows'].update(weight_bytes_read=0),
            cache_absent=lambda v: v['one_matrix']['attention'].pop(),
            cache_order=lambda v: v['one_matrix']['attention'].reverse(),
            cache_held=lambda v: v['one_matrix']['attention'][1].update(held=2048),
            cache_values=lambda v: v['one_matrix']['attention'][0]['comparisons']['2_rows_other'].update(values=4096),
            cache_ordinary=lambda v: v['one_matrix']['attention'][0]['comparisons'].pop('1_row_against_ordinary'),
            cache_ordinary_values=lambda v: v['one_matrix']['attention'][0]['comparisons']['1_row_against_ordinary'].update(values=4096),
            cache_timing=lambda v: v['one_matrix']['attention'][0]['timings'].pop('ordinary_1_row'),
            case=lambda v: v['requests']['cases'].reverse(),
            run_order=lambda v: runs(v).reverse(),
            run_draft=lambda v: runs(v)[0].update(draft=True),
            pool_start=lambda v: runs(v)[2]['pool'].update(start='kept'),
            pool_peak=lambda v: runs(v)[0]['pool'].update(peak_bytes=49),
            pool_idle=lambda v: runs(v)[0]['pool'].update(idle_bytes=51),
            pool_price=lambda v: runs(v)[0]['pool'].update(price_bytes=-1),
            pool_kept_after=lambda v: runs(v)[0]['pool'].update(kept_after=0),
            exit_order=lambda v: v['requests']['exits'].reverse(),
            exit_absent=lambda v: v['requests']['exits'].pop(),
            pool_still_kept=lambda v: runs(v)[1]['pool'].update(kept_after=True),
            pool_outer_ended=lambda v: runs(v)[3]['pool'].update(kept_after=False),
            pool_live=lambda v: runs(v)[0]['pool'].pop('live_bytes'),
            exit_kept=lambda v: v['requests']['exits'][0].update(kept_during=1),
            exit_not_kept=lambda v: v['requests']['exits'][0].update(kept_during=False),
            exit_still_kept=lambda v: v['requests']['exits'][1].update(kept_after=True),
            exit_left_idle=lambda v: v['requests']['exits'][2].update(released_by_wait_bytes=1),
            exit_not_a_group=lambda v: v['requests']['exits'][3].update(lanes=0),
            exit_single=lambda v: v['requests']['exits'][0].update(lanes=2),
            exit_idle=lambda v: v['requests']['exits'][0].update(idle_after_bytes=-1),
            run_absent=lambda v: runs(v).pop(),
            tokens=lambda v: runs(v)[0].update(generated_tokens=49),
            accepted_tokens=lambda v: runs(v)[4].update(accepted_tokens=5),
            plain_block=lambda v: runs(v)[0]['clock']['steps'][0].update(rows=2),
            draft_rows=lambda v: runs(v)[4]['clock']['steps'][0].update(draft_rows=3),
            draft_rows_high=lambda v: runs(v)[4]['clock']['steps'][0].update(draft_rows=17),
            plain_draft_rows=lambda v: runs(v)[0]['clock']['steps'][0].update(draft_rows=1),
            step_accepted=lambda v: runs(v)[4]['clock']['steps'][0].update(accepted=4),
            phases_absent=lambda v: runs(v)[0]['clock']['steps'][0].update(phases=None),
            phases_foreign=lambda v: runs(v)[1]['clock']['steps'][0].update(phases={}),
            phase_sum=lambda v: runs(v)[0]['clock']['prefill']['phases'].update(attention=801),
        )
        for name, change in changes.items():
            value = generation()
            change(value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                probe.summarize(request(), value)
        # Gate and up have equal shapes, so only the name tells them apart.
        value = generation(W8A16)
        matrices(value)[3:5] = reversed(matrices(value)[3:5])
        with self.assertRaisesRegex(ValueError, 'wrong kernel probe matrix'):
            probe.summarize(request(W8A16), value)

    def sealed(self, folder, **changed):
        document, bindings, child = fixtures.child_fixture(folder, fixtures.FIRST)
        for path in folder.iterdir():
            path.unlink()
        req = request(NVFP4)
        document.pop(fixtures.p.FIELD)
        document.update({probe.FIELD: probe.route('draft', req), 'request': req})
        child['runtime'].pop('parity_extra_bytes')
        child['runtime'].update(global_kv='nvfp4', mode=req['mode'])
        (folder/'plan.json').write_bytes(canonical(document))
        sha = fixtures.digest(folder/'plan.json')
        child.update(request=req, rows={}, generation=generation(NVFP4), plan_sha256=sha)
        child.update(copy.deepcopy(changed))
        (folder/'rows').mkdir()
        (folder/'rows/native.json').write_text(json.dumps(child))
        for name in g.BASE_OUTPUTS-{'plan.json', 'rows/native.json'}:
            (folder/name).write_text('')
        with mock.patch('builtins.print'):
            probe.seal(folder, document, 7, 1, bindings=bindings, plan_sha=sha)

    def test_seal_writes_only_an_unaccepted_diagnostic(self):
        with tempfile.TemporaryDirectory() as d:
            self.sealed(Path(d))
            report = json.loads((Path(d)/'diagnostic.json').read_text())
            self.assertEqual((report['schema'], report['accepted'], report['result']['accepted']), (probe.SCHEMA, False, False))
            self.assertFalse((Path(d)/'receipt.json').exists())
        for change in (dict(rows={'x.f32le': {}}), dict(source={}), dict(inputs={'short': {}}), dict(extra=1), dict(plan_sha256='0'*64)):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as d:
                with self.assertRaises(ValueError):
                    self.sealed(Path(d), **change)
                self.assertFalse((Path(d)/'diagnostic.json').exists())

    def test_the_native_body_uses_the_same_plan_and_measurement_names(self):
        text = (g.ROOT/'crates/llm/candle-llm/src/provider/glimmer/tests/native/kernel_probe.rs').read_text(encoding='utf-8')
        for name in ('POOLS', 'EXITS'):
            source = text.split(f'const {name}: ', 1)[1].split('= ', 1)[1].split(';', 1)[0]
            self.assertEqual(tuple(ast.literal_eval(source)), getattr(probe, name))
        self.assertIn(f'const SAMPLES: usize = {probe.SAMPLES};', text)
        self.assertIn(f'const BLOCK: usize = {probe.BLOCK};', text)
        for case in probe.CASES:
            self.assertIn(f'("{case["case"]}", {case["max_new_tokens"]})', text)
        for _, build, *_, keys in probe.POLICIES.values():
            arm = text.split(f'"{build}" => &[', 1)[1].split(']', 1)[0]
            self.assertEqual([part.strip().strip('"') for part in arm.split(',') if part.strip()], keys)
        self.assertIn(f'const SHARED_ROWS: [usize; 6] = {probe.SHARED_ROWS};', text)
        self.assertIn(f'const RANK: usize = {probe.ADAPTER_RANK};', text)
        self.assertIn('const NEIGHBOURS: [&str; 3] = ["zeros", "other", "large"];', text)
        self.assertEqual(probe.NEIGHBOURS, ('zeros', 'other', 'large'))
        declared = text.split('const CACHES', 1)[1].split('];', 1)[0]
        rows = [line.strip(' (),').split(', ') for line in declared.splitlines() if line.startswith('    (')]
        self.assertEqual({name.strip('"'): int(base.replace('_', ''))-int(first.replace('_', '')) for name, base, first, *_ in rows},
                         probe.CACHES)
        for name in {*probe.DENSE_READS, *probe.DENSE_COMPARISONS}:
            if not name.startswith('padded_') and (not name.startswith('shared_') or '_1_row_' in name):
                self.assertIn(f'"{name}"', text)
        for name in ('shared_read_{count}_rows', 'shared_read_{count}_rows_{neighbours}_{position}', '{count}_rows_{neighbours}'):
            self.assertIn(f'format!("{name}")', text)
        self.assertEqual(text.count('"1_row_against_ordinary".into()'), 2)
        clock_text = (g.ROOT/'crates/llm/candle-llm/src/glimmer_phases.rs').read_text(encoding='utf-8')
        for name in probe.PHASES:
            self.assertIn(f'    "{name}",\n', clock_text)


if __name__ == '__main__':
    unittest.main()
