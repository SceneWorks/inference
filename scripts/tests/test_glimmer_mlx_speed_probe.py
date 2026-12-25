"""Routing, refusal and result reading of the nonqualifying MLX Q8 speed probe. No model or GPU."""
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts.ci import glimmer_kernel_probe as probe, glimmer_mlx_speed_probe as speed, glimmer_native as g
from scripts.media_campaign_supervisor import canonical
from scripts.tests import test_glimmer_nvfp4_draft_parity as fixtures


def request():
    return dict(selection='glimmer-draft-native', source_sha=fixtures.SOURCE, backend='mlx', policy=speed.POLICY, build='mlx_q8',
                mode='native-bf16kv', download_missing=True, layer_residency='resident', offload_policy='resident',
                bf16_reference=fixtures.p.BF16, base_reference=fixtures.p.BF16, draft_tier='bf16', draft_reference=fixtures.p.BF16,
                adapter_origin=None, adapter_digest=None, adapter_reference=None, adapted_bf16_reference=None)


def bf16_request():
    return dict(request(), policy=speed.BF16_POLICY, build='bf16', offload_policy='sequential')


def int4_request(mode='w4a8-q4kv'):
    return dict(request(), policy=speed.INT4_POLICY, build='int4', mode=mode, draft_tier='int4')


RECORD = g.ROOT/'crates/llm/testdata/glimmer/speed_probe_record.json'
BINDINGS = dict(base_receipt_sha256='a'*64, draft_reference_receipt_sha256='b'*64)


def record():
    """The child record as the Rust producer writes it, with invented times. Its Rust test keeps the file current."""
    return json.loads(RECORD.read_text(encoding='utf-8'))


def generation():
    return record()['generation']


def int4_generation():
    """An INT4 record has each way of submitting a step and no step check."""
    value = dict(generation(), held=[])
    value['parts'] = [dict(part, arm=arm) for part in value['parts'] for arm in speed.ARMS]
    return value


def document():
    """The plan's own proof, guard, target and draft for this request."""
    proof, policy, _ = g.exact_request('draft', request(), fixtures.SOURCE)
    _, model, draft, _ = g.draft_ctrl.closure('mlx_q8', 'bf16')
    return dict(schema='glimmer-draft-native-plan-v1', source=dict(revision=fixtures.SOURCE), request=request(), proof=proof, policy=policy,
                model=model, staged_model=model, draft=draft, adapter=None, **{probe.FIELD: probe.route('draft', request())})


def native_record(doc, plan_sha, change=lambda child: None):
    """What a run of `doc` leaves in rows/native.json: the producer's record with the plan's own values."""
    child = record()
    bound = dict(request=doc['request'], source=doc['source'], proof=doc['proof'], model=doc['model'], plan_sha256=plan_sha, bindings=BINDINGS)
    if any(child[key] is not None for key in bound):
        raise AssertionError('the fixture holds plan values')
    child.update(bound)
    change(child)
    return child


class SpeedProbe(unittest.TestCase):
    def test_exact_route_uses_the_guarded_q8_mac_policy(self):
        _, guard, runner = g.exact_request('draft', request(), fixtures.SOURCE)
        self.assertEqual(guard, g.quant_native.MLX_Q8_POLICY)
        self.assertEqual(runner, [*g.quant_native.runner_for(dict(request(), policy=speed.GUARD)), 'nax'])
        for change in (dict(mode='other'), dict(build='int4'), dict(draft_tier='int4'), dict(backend='candle-cuda'),
                       dict(layer_residency='sequential'), dict(offload_policy='sequential'), dict(adapter_digest='x')):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'kernel probe requires'):
                probe.route('draft', dict(request(), **change))
        with self.assertRaisesRegex(ValueError, 'kernel probe requires'):
            probe.route('adapter', request())

    def test_bf16_route_uses_the_limit_and_mac_of_its_draft_proof(self):
        proof = dict(bf16_request(), policy='glimmer-draft-native-mlx-nax-cv-validation-bf16-draft-v1')
        _, limit, labels = g.exact_request('draft', proof, fixtures.SOURCE)
        _, guard, runner = g.exact_request('draft', bf16_request(), fixtures.SOURCE)
        self.assertEqual((guard, runner), (limit, [*labels, 'nax']))
        self.assertEqual(guard['childFootprintCapBytes'], 75 << 30)
        for change in (dict(build='mlx_q8'), dict(offload_policy='resident'), dict(layer_residency='sequential')):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'kernel probe requires'):
                probe.route('draft', dict(bf16_request(), **change))

    def test_bf16_result_has_a_settled_footprint_and_no_step_check(self):
        value = dict(generation(), held=[])
        result = probe.summarize(bf16_request(), value)
        self.assertEqual((result['accepted'], result['held'], result['notes'][-1]), (False, [], speed.UNCHECKED_NOTE))
        self.assertEqual(result['served'], probe.summarize(request(), generation())['served'])
        with self.assertRaises(ValueError):
            probe.summarize(bf16_request(), generation())
        with self.assertRaises(ValueError):
            probe.summarize(request(), value)
        runtime = dict(record()['runtime'], build='bf16', settled_load_footprint_bytes=g.BF16_DRAFT_SETTLED_MAX)
        speed.verify_runtime(runtime)
        for change in (None, 0, g.BF16_DRAFT_SETTLED_MAX+1):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'settled'):
                speed.verify_runtime(dict(runtime, settled_load_footprint_bytes=change))

    def test_int4_route_uses_the_limit_of_its_draft_proof_in_every_mode(self):
        for mode in ('w4a8-q4kv', 'w4a8-bf16kv', 'w4a16-q4kv', 'w4a16-bf16kv'):
            with self.subTest(mode=mode):
                proof = dict(int4_request(mode), policy='glimmer-draft-native-mlx-nax-cv-validation-packed-resident-v1')
                _, limit, labels = g.exact_request('draft', proof, fixtures.SOURCE)
                _, guard, runner = g.exact_request('draft', int4_request(mode), fixtures.SOURCE)
                self.assertEqual((guard, runner), (limit, [*labels, 'nax']))
        self.assertEqual(guard['childFootprintCapBytes'], 56 << 30)
        for change in (dict(build='mlx_q8'), dict(mode='native-bf16kv'), dict(draft_tier='bf16'), dict(offload_policy='sequential')):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'kernel probe requires'):
                probe.route('draft', dict(int4_request(), **change))

    def test_int4_result_has_no_step_check_and_no_settled_footprint(self):
        result = probe.summarize(int4_request(), int4_generation())
        self.assertEqual((result['accepted'], result['held'], result['notes'][-1]), (False, [], speed.UNCHECKED_NOTE))
        with self.assertRaises(ValueError):
            probe.summarize(int4_request(), generation())
        with self.assertRaisesRegex(ValueError, 'parts'):
            probe.summarize(int4_request(), dict(generation(), held=[]))
        parts = result['parts']
        self.assertEqual([(p['case'], p['rows'], p['arm']) for p in parts][:4], [('short', 1, 'present'), ('short', 1, 'unlimited'), ('short', 1, 'whole'), ('short', 4, 'present')])
        for part in parts:
            self.assertAlmostEqual(part['idle_ms'], part['step_ms']-part['gpu_ms'], delta=0.002)
        speed.verify_runtime(dict(record()['runtime'], build='int4'))
        with self.assertRaisesRegex(ValueError, 'settled'):
            speed.verify_runtime(dict(record()['runtime'], build='int4', settled_load_footprint_bytes=1))

    def test_a_release_timing_is_built_as_the_app_and_differs_in_nothing_else(self):
        for make in (request, bf16_request, int4_request):
            usual = make()
            shipped = dict(usual, policy=usual['policy'].replace('-speed-', '-release-speed-'))
            with self.subTest(policy=shipped['policy']):
                proof, *rest = g.exact_request('draft', usual, fixtures.SOURCE)
                other, *same = g.exact_request('draft', shipped, fixtures.SOURCE)
                self.assertEqual((other, same), (dict(proof, cargo_profile='release', deployment_target='26.2'), rest))
                self.assertIn('--release', g.native.command(other, True))
                self.assertNotIn('--release', g.native.command(proof, True))
                app, tests = dict(build_type='Release', deployment_target='26.2'), dict(build_type='Debug', deployment_target='15.0')
                speed.verify_build(shipped['policy'], app)
                speed.verify_build(usual['policy'], tests)
                for policy, wrong in ((shipped, tests), (usual, app), (shipped, dict(app, deployment_target='15.0')), (usual, {})):
                    with self.assertRaisesRegex(ValueError, 'another MLX build'):
                        speed.verify_build(policy['policy'], wrong)

    def test_every_qualification_reader_refuses_the_probe(self):
        for document in ({probe.FIELD: probe.route('draft', request()), 'request': dict(request(), policy='other')}, dict(request=request())):
            with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
                g.verify_child('draft', document, None, None, None, None, None)
            with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
                g.verify_directory('draft', None, document, None, 1, 1)

    def test_summary_reduces_measured_times(self):
        result = probe.summarize(request(), generation())
        self.assertIs(result['accepted'], False)
        self.assertEqual([(s['run'], s['rows']) for s in result['steps']][:9], [*((0, n) for n in (1, 2, 3, 4, 5, 7, 9, 13)), (1, 13)])
        self.assertEqual((result['steps'][0]['ms'], result['steps'][0]['rows_equal']), (1, '12/13'))
        self.assertEqual([(s['case'], s['depth']) for s in result['served']], [(c, d) for c in ('image', 'long') for d in (0, 1, 2, 3, 4, 6, 8, 12)])
        self.assertEqual([(h['name'], h['grown_mb'], h['limit_mb'], h['releases']) for h in result['held']],
                         [('plain', 1074, 2147, 3), ('changing', 1074, 2147, 3), ('changing_unchecked', 1074, 0, 0)])
        self.assertEqual((result['footprint']['price_mb'], len(result['footprint']['grown'])), (3221, 9))
        self.assertEqual(result['footprint']['grown'][-1], dict(tokens=2048, mlx_mb=1082, process_mb=1074))
        for row in result['served']:
            # The record makes 20 later tokens take 200 ms.
            self.assertEqual((row['decode_ms_per_token'], row['speed_against_plain'], row['same_tokens']), (10, 1, True))

    def test_a_prefix_reused_by_one_request_gives_no_decoding_time(self):
        value = generation()
        value['served'][1]['prefix_hit_tokens'] = 100
        row = probe.summarize(request(), value)['served'][0]
        self.assertEqual((row['depth'], row['decode_ms_per_token'], row['speed_against_plain']), (0, None, None))

    def test_wrong_measurements_refuse(self):
        def change(path, value):
            result = copy.deepcopy(generation())
            target = result
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return result
        for path, value in ((('accepted',), True), (('steps', 0, 'ns'), [1]), (('steps', 0, 'rows'), 2),
                            (('steps', 0, 'compared'), 1), (('steps', 0, 'equal'), 99), (('parts', 0, 'arm'), 'whole'), (('parts', 0, 'samples', 0, 0), 1 << 50), (('parts', 0, 'samples', 0, 2), 0), (('draft', 1, 'rows'), 9),
                            (('served', 0, 'kind'), 'whole'), (('footprint', 'depth'), 3),
                            (('footprint', 'samples', 8, 0), 2062), (('footprint', 'samples', 0, 1), 0), (('footprint', 'price_bytes'), 0), (('served', 0, 'generated_tokens'), 2), (('served', 2, 'requested_depth'), 5),
                            (('served', 1, 'same_tokens'), 1), (('served', 1, 'releases'), -1), (('held', 0, 'name'), 'changing'),
                            (('held', 0, 'most_bytes'), 1), (('held', 0, 'limit_bytes'), 0), (('held', 2, 'limit_bytes'), 5), (('served', 1, 'elapsed_ns'), 1.5)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.summarize(request(), change(path, value))

    def test_every_producer_field_is_required_and_no_other_is_allowed(self):
        doc = document()
        runtime = record()['runtime']
        speed.verify_runtime(runtime)
        for key in runtime:
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, 'MLX runtime'):
                speed.verify_runtime({k: v for k, v in runtime.items() if k != key})
            with self.subTest(wrong=key), self.assertRaises(ValueError):
                speed.verify_runtime(dict(runtime, **{key: 1.5}))
        with self.assertRaisesRegex(ValueError, 'MLX runtime'):
            speed.verify_runtime(dict(runtime, cuda_ordinal=0))
        # The real target and draft of the plan, not values copied from the record.
        g.quant_native.verify_identity(doc, runtime)
        g.verify_pair(doc, runtime)
        for key, value in (('peak_allocated_bytes', doc['policy']['childFootprintCapBytes']+1), ('revision', '0'*40), ('build', 'int4')):
            with self.subTest(key=key), self.assertRaises(ValueError):
                g.quant_native.verify_identity(doc, dict(runtime, **{key: value}))
        with self.assertRaises(ValueError):
            g.verify_pair(doc, dict(runtime, draft_sha256='0'*64))

    def execute(self, root, change=lambda child: None):
        """The controller's own execution with the model body replaced by its record and logs."""
        doc = document()
        slot = root/'slot'
        slot.mkdir()
        test_binary = slot/'test'
        test_binary.write_text('binary', encoding='utf-8')
        reference = root/'reference'
        reference.mkdir()

        def discovery(argv, *, stdout_path, stderr_path, **_):
            stdout_path.write_text('discovered\n', encoding='utf-8')
            stderr_path.write_text('', encoding='utf-8')
            return SimpleNamespace()

        def body(argv, backend, policy, work, env, label):
            (work/'body.stdout.log').write_text('GLIMMER_SPEED_PROBE steps '+json.dumps(record()['generation']['steps'])+'\n', encoding='utf-8')
            (work/'body.stderr.log').write_text('', encoding='utf-8')
            child = native_record(doc, env['GLIMMER_NATIVE_PLAN_SHA256'], change)
            (Path(env['GLIMMER_NATIVE_OUTPUT'])/'native.json').write_text(json.dumps(child, indent=2), encoding='utf-8')
            return {}

        env = dict(RUNNER_TEMP=str(root), CARGO_TARGET_DIR=str(slot),
                   GLIMMER_NATIVE_PLAN_SHA256=hashlib.sha256(canonical(doc)).hexdigest())
        compiled = dict(executable=str(test_binary), features=doc['proof']['cargo_features'])
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, env))
            stack.enter_context(mock.patch('builtins.print'))
            for name, value in dict(require_caller=None, require_checkout=(7, 1), plan=doc, fetch_limits=None, verify_source_bytes=None,
                                    get_references=(dict(draft_reference=reference), BINDINGS), reference_binding=BINDINGS,
                                    offline_environment=dict(env), load_policy=None, asdict={}, assess_inputs={}, verify_loaded=None).items():
                stack.enter_context(mock.patch.object(g, name, return_value=value))
            for name, value in dict(verified_toolchain={}, prepare_build=dict(build_type='Debug', deployment_target='15.0'), command=[], verify_discovery=compiled, verify_execution={}).items():
                stack.enter_context(mock.patch.object(g.native, name, return_value=value))
            for name in ('verify_process', 'verify_supervision'):
                stack.enter_context(mock.patch.object(g.quant_native, name))
            stack.enter_context(mock.patch.object(g.snapshots, 'stage', return_value=root))
            stack.enter_context(mock.patch.object(g.quant_ctrl, 'stage', return_value=root))
            stack.enter_context(mock.patch.object(g, 'run_guarded', side_effect=discovery))
            stack.enter_context(mock.patch.object(g, 'guarded', side_effect=body))
            g.execute('draft', doc)
        return doc

    def test_a_run_is_sealed_from_its_record_to_the_diagnostic(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            doc = self.execute(root)
            out = root/'glimmer-draft-native-7-1'
            report = json.loads((out/'diagnostic.json').read_text(encoding='utf-8'))
            self.assertEqual((report['schema'], report['accepted'], report['run_id'], report['request']), (probe.SCHEMA, False, 7, doc['request']))
            self.assertEqual(set(report['files']), g.BASE_OUTPUTS)
            self.assertEqual(report['result'], json.loads(json.dumps(probe.summarize(request(), generation()))))
            self.assertFalse((out/'receipt.json').exists())
            self.assertFalse((root/'glimmer-draft-native-diagnostic-7-1').exists())
            with self.assertRaises(ValueError):
                g.verify_directory('draft', out, report, None, 7, 1)

    def test_a_refused_report_still_keeps_the_measurements_twice(self):
        def field(child):
            child['runtime']['cuda_ordinal'] = 0

        def measured(child):
            child['generation']['served'].pop()
        for change in (field, measured):
            with self.subTest(change=change.__name__), tempfile.TemporaryDirectory() as folder:
                root = Path(folder).resolve()
                with self.assertRaises(ValueError):
                    self.execute(root, change)
                kept = root/'glimmer-draft-native-diagnostic-7-1'
                self.assertIs(json.loads((kept/'unaccepted.json').read_text(encoding='utf-8'))['accepted'], False)
                self.assertEqual(json.loads((kept/'native.json').read_text(encoding='utf-8'))['generation']['steps'], generation()['steps'])
                line, = (kept/'body.stdout.log').read_text(encoding='utf-8').splitlines()
                self.assertEqual(json.loads(line.removeprefix('GLIMMER_SPEED_PROBE steps ')), generation()['steps'])
                self.assertFalse((root/'glimmer-draft-native-7-1/diagnostic.json').exists())
        body = (g.ROOT/speed.SOURCES[-1]).read_text(encoding='utf-8')
        for part in ('publish("steps"', 'publish("part"', 'publish("draft"', 'publish("held"', 'publish("footprint"', 'publish("request"'):
            self.assertIn(part, body)
        upload = (g.ROOT/g.workflow('draft')).read_text(encoding='utf-8').split('Retain separate unaccepted native diagnostics', 1)[1]
        self.assertIn('glimmer-draft-native-diagnostic-${{ github.run_id }}-${{ github.run_attempt }}\n', upload)

    def test_unsafe_measurements_do_not_hide_the_refusal(self):
        with tempfile.TemporaryDirectory() as folder:
            out, kept = Path(folder)/'out', Path(folder)/'kept'
            (out/'rows').mkdir(parents=True)
            kept.mkdir()
            error = ValueError('refused')
            probe.retain(out, kept, error)
            self.assertFalse(hasattr(error, '__notes__'))
            (out/'rows/native.json').symlink_to(RECORD)
            probe.retain(out, kept, error)
            self.assertEqual(list(kept.iterdir()), [])
            self.assertIn('not retained', error.__notes__[0])


if __name__ == '__main__':
    unittest.main()
