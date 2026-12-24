"""Routing, refusal and result reading of the nonqualifying Glimmer kernel probe. No model or GPU."""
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
STEPS = 'glimmer-draft-native-step-probe-bf16-gpu1-v1'


def request(policy=BF16):
    _, build, mode, tier = probe.placement(policy)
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


def step(total, split, rows, accepted, draft_rows, tile_limits=0, device=False):
    references = dict(compute_ns=total//10, copy_ns=total//20) if device else None
    return clock(total, split, device, rows=rows, accepted=accepted, draft_rows=draft_rows, readback_wait_ns=total//4, tile_limits=tile_limits,
                 references=references)


def clock(total, split, device=False, **extra):
    phases = {name: total//8 for name in probe.PHASES} if split else None
    device_phases = {name: total//9 for name in probe.PHASES} if device else None
    return dict(total_ns=total, tiles=0, phases=phases, device_phases=device_phases, **extra)


def generation(policy=BF16):
    _, build, *_, keys = probe.POLICIES[policy]
    requests = []
    for case in probe.CASES:
        runs = []
        for draft in (False, True):
            for split in (False, True):
                # The middle block has the median time. The short last block must not count.
                steps = ([step(t, split, 4, 3, 16) for t in (900, 400, 300)]+[step(8, split, 2, 0, 2)]
                         if draft else [step(t, split, 1, 0, 0) for t in (100, 80, 160)])
                runs.append(dict(draft=draft, clock=dict(split=split, device=False, prefill=clock(800, split), steps=steps), prompt_tokens=9,
                                 generated_tokens=5, proposed_tokens=4, accepted_tokens=3, elapsed_ns=5000))
        requests.append(dict(case=case['case'], same_tokens=True, runs=runs))
    environment = dict(cublas_version=120900, gpu='test', compute_capability=[12, 0])
    caches = {} if policy == NVFP4 else dict(global_short=600, local_wrapped=2295, global_long=17161)
    return dict(accepted=False, requests=requests, one_matrix=dict(
        environment=environment, matrices=[matrix(key, build) for key in keys], attention=[attention(*cache) for cache in caches.items()]))


# The nanoseconds each route takes in step_generation, beyond a drift of 1000 per round. A split
# doubles both, and a device run triples them.
COSTS = dict(earlier=7000, earlier_attention=6400, tile_8=8000, tile_4=7600, tile_2=7200, tile_1=7300)


def step_generation():
    routes = list(COSTS)
    same = dict(values=4096, differing=0, max_abs=0., max_ulps=0, expected_rms=1.)
    caches = [dict(cache=name, held=held, tiles=[dict(rows=rows, tile=tile, comparison=dict(same, values=rows*4096))
                                                 for rows in (1, 4) for tile in (8, 4, 2, 1)])
              for name, held in dict(global_short=600, local_wrapped=2295, global_long=17161).items()]
    requests = []
    for case, prompt, reused in (('short', 156, 0), ('long', 17161, 16896)):
        runs = []
        for number in range(12):
            for factor in (1, 3, 2):
                split, device = factor == 2, factor == 3
                # The first of three steps on a route is slow, and must not count.
                steps = [step((1000*number+COSTS[name]+(90000 if first else 0))*factor, split, 1, 0, 0, 52 if 'tile' in name else 0, device)
                         for visit in range(6) for name in [routes[(number+visit) % 6]] for first in (True, False, False)]
                runs.append(dict(round=number, reused=reused, clock=dict(split=split, device=device, prefill=clock(800, split, device), steps=steps)))
        requests.append(dict(case=case, prompt_tokens=prompt, same_tokens=True, runs=runs))
    environment = dict(cublas_version=120900, gpu='test', compute_capability=[12, 0])
    return dict(accepted=False, requests=requests, one_matrix=dict(environment=environment, attention=caches))


class KernelProbe(unittest.TestCase):
    def test_exact_routes_use_one_guarded_card_and_refuse_other_requests(self):
        for policy in (*probe.POLICIES, *probe.STEP_POLICIES):
            req = request(policy)
            _, guard, runner = g.exact_request('draft', req, fixtures.SOURCE)
            # Fifteen minutes for the step probe, which must not hold the card for long. The optimised one first rebuilds every crate.
            self.assertEqual(guard['deadlineSeconds'], 900 if 'native-step-probe' in policy else 7200)
            self.assertEqual(g.quant_native.REGISTERED_CUDA_CARDS[guard['cudaDeviceUuid']], 1)
            self.assertEqual(set(runner), {'self-hosted', 'windows', 'cuda', 'real-weights'})
            for change in (dict(mode='other'), dict(build='int4'), dict(draft_tier='int4'), dict(backend='mlx'),
                           dict(layer_residency='sequential'), dict(offload_policy='sequential'), dict(adapter_origin='bf16'),
                           dict(adapter_digest='x'), dict(adapter_reference=fixtures.p.BF16),
                           dict(adapted_bf16_reference=fixtures.p.BF16)):
                with self.subTest(policy=policy, change=change), self.assertRaisesRegex(ValueError, 'kernel probe requires'):
                    probe.route('draft', dict(req, **change))
            with self.assertRaisesRegex(ValueError, 'kernel probe requires'):
                probe.route('adapter', req)
        self.assertIsNone(probe.route('draft', dict(request(), policy='glimmer-draft-native-gpu1-v1')))

    def test_every_qualification_reader_refuses_the_probe(self):
        self.assertTrue(probe.active(dict(request=request(STEPS))))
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
                self.assertEqual(case['block_in_plain_tokens'], 4)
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

    def test_step_routes_are_compared_within_their_round(self):
        result = probe.summarize(request(STEPS), step_generation())
        self.assertIs(result['accepted'], False)
        self.assertEqual(result['same_bits'], ['global_short', 'local_wrapped', 'global_long'])
        for case, prompt, reused in zip(result['requests'], (156, 17161), (0, 16896), strict=True):
            self.assertEqual((case['prompt_tokens'], case['reused'], case['same_tokens']), (prompt, [reused]*36, True))
            self.assertEqual(list(case['routes']), list(COSTS))
            for name, cost in COSTS.items():
                route = case['routes'][name]
                # Two steps in each of twelve rounds, whose drift averages 5500.
                self.assertEqual(route['step_ns'], dict(samples=24, median=cost+5500, quartiles=[cost+2750, cost+8250], range=[cost, cost+11000]))
                self.assertEqual(route['against_tile_8_ns'], dict(samples=12, median=cost-8000, quartiles=[cost-8000]*2, range=[cost-8000]*2))
                self.assertEqual(route['split_step_ns'], dict(samples=24, median=2*cost+11000, quartiles=[2*cost+5500, 2*cost+16500], range=[2*cost, 2*cost+22000]))
                self.assertEqual(route['readback_wait_ns']['range'], [cost//4, (cost+11000)//4])
                self.assertEqual(route['phases_ns']['attention']['range'], [cost//4, (cost+11000)//4])
                self.assertEqual(route['device_step_ns']['range'], [3*cost, 3*cost+33000])
                self.assertEqual(route['device_phases_ns']['remaining']['range'], [cost//3, (cost+11000)//3])
                self.assertEqual(route['references_ns']['compute']['range'], [3*cost//10, (3*cost+33000)//10])
                self.assertEqual(route['references_ns']['copy']['range'], [3*cost//20, (3*cost+33000)//20])

    def test_a_step_request_that_stops_early_keeps_its_finished_steps(self):
        value = step_generation()
        for run in value['requests'][0]['runs']:
            run['clock']['steps'] = run['clock']['steps'][:17]
        routes = probe.summarize(request(STEPS), value)['requests'][0]['routes']
        # Every route is last in two rounds, and loses one step there.
        self.assertEqual({route['step_ns']['samples'] for route in routes.values()}, {22})

    def test_wrong_step_measurements_refuse(self):
        def tiles(v): return v['one_matrix']['attention'][1]['tiles']
        def run(v): return v['requests'][1]['runs'][5]
        def inside(v): return v['requests'][1]['runs'][4]['clock']
        def first(v): return run(v)['clock']['steps'][0]
        changes = dict(
            accepted=lambda v: v.update(accepted=True),
            matrices=lambda v: v['one_matrix'].update(matrices=[]),
            bits=lambda v: tiles(v)[6]['comparison'].update(differing=1),
            tile=lambda v: tiles(v)[1].update(tile=8),
            tile_rows=lambda v: tiles(v)[4].update(rows=1),
            tile_values=lambda v: tiles(v)[4]['comparison'].update(values=4096),
            tile_absent=lambda v: tiles(v).pop(),
            cache=lambda v: v['one_matrix']['attention'].reverse(),
            case=lambda v: v['requests'].reverse(),
            round=lambda v: run(v).update(round=2),
            split=lambda v: v['requests'][1]['runs'].insert(4, v['requests'][1]['runs'].pop(5)),
            split_flag=lambda v: run(v)['clock'].update(split=False),
            absent=lambda v: v['requests'][1]['runs'].pop(),
            reused=lambda v: run(v).update(reused=17161),
            extra_step=lambda v: run(v)['clock']['steps'].append(first(v)),
            block=lambda v: first(v).update(rows=2),
            drafted=lambda v: first(v).update(draft_rows=1),
            wait=lambda v: first(v).update(readback_wait_ns=first(v)['total_ns']+1),
            phases=lambda v: first(v).update(phases=None),
            route=lambda v: run(v)['clock']['steps'].insert(0, run(v)['clock']['steps'].pop()),
            device_flag=lambda v: inside(v).update(device=False),
            device_phase=lambda v: inside(v)['steps'][1]['device_phases'].pop('remaining'),
            device_phases=lambda v: first(v).update(device_phases={}),
            device_prefill=lambda v: inside(v)['prefill'].update(device_phases=None),
            reference=lambda v: inside(v)['steps'][1]['references'].update(copy_ns=0),
            foreign_reference=lambda v: first(v).update(references={}),
            limits=lambda v: run(v)['clock']['steps'][5].update(tile_limits=51),
        )
        for name, change in changes.items():
            value = step_generation()
            change(value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                probe.summarize(request(STEPS), value)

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

    def test_only_the_optimised_probe_changes_the_build(self):
        optimised = 'glimmer-draft-native-optimised-step-probe-bf16-gpu1-v1'
        self.assertEqual(probe.build_environment(optimised), {
            'CARGO_PROFILE_DEV_OPT_LEVEL': '3', 'CARGO_PROFILE_TEST_OPT_LEVEL': '3', 'CARGO_PROFILE_DEV_DEBUG_ASSERTIONS': 'false',
            'CARGO_PROFILE_TEST_DEBUG_ASSERTIONS': 'false', 'CARGO_PROFILE_DEV_OVERFLOW_CHECKS': 'false',
            'CARGO_PROFILE_TEST_OVERFLOW_CHECKS': 'false'})
        self.assertEqual(probe.route('draft', request(optimised)), probe.route('draft', request(STEPS)))
        for policy in (*probe.POLICIES, *probe.STEP_POLICIES, 'glimmer-draft-native-gpu1-v1'):
            if policy != optimised:
                self.assertEqual(probe.build_environment(policy), {})
        for policy, note in ((STEPS, probe.DEBUG_NOTE), (optimised, probe.OPTIMISED_NOTE)):
            self.assertEqual(probe.summarize(request(policy), step_generation())['notes'], (*probe.STEP_NOTES, note))
        text = (g.ROOT/'scripts/ci/glimmer_native.py').read_text(encoding='utf-8')
        build = text.index("env.update(kernel_probe.build_environment(request['policy']))")
        self.assertLess(build, text.index('discovery_argv=native.command(proof,True)'))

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
        for run in value['requests'][1]['runs'][2:]:
            run['clock']['steps'] = run['clock']['steps'][3:]
        case = probe.summarize(request(), value)['requests'][1]
        self.assertIsNone(case['draft']['step'])
        self.assertIsNone(case['block_in_plain_tokens'])

    def test_wrong_measurements_refuse(self):
        def matrices(v): return v['one_matrix']['matrices']
        def first(v): return matrices(v)[0]
        def runs(v): return v['requests'][0]['runs']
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
            case=lambda v: v['requests'].reverse(),
            run_order=lambda v: runs(v).reverse(),
            run_draft=lambda v: runs(v)[0].update(draft=True),
            run_absent=lambda v: runs(v).pop(),
            tokens=lambda v: runs(v)[0].update(generated_tokens=49),
            accepted_tokens=lambda v: runs(v)[2].update(accepted_tokens=5),
            plain_block=lambda v: runs(v)[0]['clock']['steps'][0].update(rows=2),
            wait=lambda v: runs(v)[0]['clock']['steps'][0].update(readback_wait_ns=101),
            draft_rows=lambda v: runs(v)[2]['clock']['steps'][0].update(draft_rows=3),
            draft_rows_high=lambda v: runs(v)[2]['clock']['steps'][0].update(draft_rows=17),
            plain_draft_rows=lambda v: runs(v)[0]['clock']['steps'][0].update(draft_rows=1),
            step_accepted=lambda v: runs(v)[2]['clock']['steps'][0].update(accepted=4),
            phases_absent=lambda v: runs(v)[1]['clock']['steps'][0].update(phases=None),
            phases_foreign=lambda v: runs(v)[0]['clock']['steps'][0].update(phases={}),
            phase_sum=lambda v: runs(v)[1]['clock']['prefill']['phases'].update(attention=801),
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
        routes = text.split('const ROUTES', 1)[1].split('];\n', 1)[0]
        self.assertEqual([line.split('"')[1] for line in routes.splitlines() if line.startswith('    (')], probe.ROUTES)
        for tile in probe.TILES:
            self.assertIn(f'("tile_{tile}", Route::Tile({tile}))', routes)
        for line in (f'const TILES: [usize; 4] = {probe.TILES};', f'const VISIT: usize = {probe.VISIT};',
                     f'const ROUNDS: usize = {probe.ROUNDS};', 'const STEP_CASES: [&str; 2] = ["short", "long"];',
                     'const TILE_ROWS: [usize; 2] = [1, BLOCK];'):
            self.assertIn(line, text)
        self.assertEqual((probe.STEP_CASES, probe.TILE_ROWS), (['short', 'long'], [1, probe.BLOCK]))
        clock_text = (g.ROOT/'crates/llm/candle-llm/src/glimmer_phases.rs').read_text(encoding='utf-8')
        for name in probe.PHASES:
            self.assertIn(f'    "{name}",\n', clock_text)


if __name__ == '__main__':
    unittest.main()
