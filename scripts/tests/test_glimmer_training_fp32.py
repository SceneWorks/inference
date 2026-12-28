"""Metadata, grading and failure paths only. No model import or child execution."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.tests.test_glimmer_app_build import PREPARED, lines
from scripts.ci import glimmer_native_training as ctrl

fp32 = ctrl.fp32
CV = 'mlx-nax-cv-validation-bf16-512-v1'


class TrainingFp32Tests(unittest.TestCase):
    def setUp(self):
        self.source = ctrl.bridge.git(ctrl.ROOT, 'rev-parse', 'HEAD')

    def request(self, backend='candle-cuda', policy='gpu1'):
        return dict(selection=ctrl.NAME, source_sha=self.source, policy=policy, backend=backend, mode=fp32.MODE,
                    training_reference=ctrl.rms.REFERENCE, download_missing=True)

    def plan(self, request):
        reference = dict(ctrl.rms.REFERENCE, source_sha=self.source)
        with patch.object(ctrl.native, 'repository_identity', return_value=dict(revision=self.source)), \
                patch.object(ctrl.rms, 'REFERENCE', reference):
            return ctrl.plan(dict(request, training_reference=reference), self.source)

    def test_request_pins_the_oracle_and_registered_policies(self):
        for backend, policy in (('candle-cuda', 'gpu1'), ('mlx', CV), ('mlx', 'mlx-nax-bf16-512-v1')):
            self.assertEqual(ctrl.exact_request(self.request(backend, policy), self.source), ctrl.POLICIES[policy])
        coordinate = {k: v for k, v in ctrl.rms.REFERENCE.items() if k != 'gpu'}
        for request in (self.request(policy='gpu0'), self.request('mlx', 'mlx-nax'), self.request('mlx', 'gpu1'),
                        dict(self.request(), training_reference=dict(ctrl.rms.REFERENCE, artifact_id=1)),
                        dict(self.request(), devworks_sha=self.source),
                        dict(self.request(), **{ctrl.variants.FIELD: coordinate})):
            with self.subTest(request=request), self.assertRaises(ValueError):
                ctrl.exact_request(request, self.source)

    def test_plan_binds_sources_and_prices_fp32_under_the_existing_caps(self):
        for backend, policy, key in (('candle-cuda', 'gpu1', 'childGpuCapBytes'), ('mlx', CV, 'childFootprintCapBytes')):
            with self.subTest(backend=backend):
                request = self.request(backend, policy)
                doc, normal = self.plan(request), self.plan(dict(request, mode='numerical'))
                self.assertTrue(set(fp32.SOURCES[backend]) <= doc['native_files'].keys())
                self.assertNotIn(fp32.SOURCES[backend][0], normal['native_files'])
                self.assertNotIn('fp32_estimate', normal)
                for name in ('proof', 'runner', 'policy', 'reference_files', 'staged_model', 'draw'):
                    self.assertEqual(doc[name], normal[name])
                cost = doc['fp32_estimate']
                self.assertEqual(cost['head_weight_bytes'], 4*6656*202048)
                self.assertGreater(cost['fp32_extra_bytes'], cost['head_weight_bytes'] + cost['layer_weight_bytes'])
                self.assertLess(cost['estimated_peak_bytes'], cost['cap_bytes'])
                self.assertEqual(cost['cap_bytes'], ctrl.POLICIES[policy][key])
                args = backend, doc['staged_model']
                short = doc.get('mlx_512_estimate')
                peak = cost['estimated_peak_bytes']
                fp32.estimate(*args, dict(doc['policy'], **{key: peak}), short)
                with self.assertRaisesRegex(ValueError, 'existing training cap'):
                    fp32.estimate(*args, dict(doc['policy'], **{key: peak-1}), short)

    def test_criterion_is_derived_and_grades_every_metric(self):
        def verdict_of(*args):
            return fp32.grade(*args)['verdict']
        self.assertAlmostEqual(fp32.LIMIT, 2**-16 * math.sqrt(19968/2) * 10)
        self.assertAlmostEqual(fp32.DEFECT**2, fp32.LIMIT)
        shadow, scales = [1., -2.], [1., 1., 1.]
        self.assertEqual(verdict_of('sft.logits[0]', False, shadow, [fp32.LIMIT, fp32.LIMIT, fp32.LIMIT**2], scales),
                         'rounding')
        for index, power in enumerate((1, 1, 2)):
            for factor, verdict in ((1.01*fp32.LIMIT, 'unexplained'), (1.01*fp32.DEFECT, 'defect')):
                errors = [0., 0., 0.]
                errors[index] = factor**power
                self.assertEqual(verdict_of('sft.logits[0]', False, shadow, errors, scales), verdict)
        floor = 32*2**-23
        self.assertEqual(verdict_of('grpo.kl[2]', True, 2.5e-6, [floor], [0.]), 'rounding')
        self.assertEqual(verdict_of('grpo.kl[2]', True, 2.5e-6, [7.6e-5], [1e-4]), 'defect')
        # A clip scale far below one has no absolute allowance.
        self.assertEqual(verdict_of('sft.clip_scale', True, 1e-3, [floor], [0.]), 'defect')

    def fake(self, noise):
        rows = [(name, name.startswith('grpo.kl')) for name in (*fp32.NAMED, *(f'x[{i}]' for i in range(172)))]
        def units(sets):
            self.assertEqual(sets, ['bf16', 'fp32', 'native'])
            for name, scalar in rows:
                error = noise.get(name, 1e-7)
                row = [([v*1.1, w*1.1], [v, w], [v*(1 + error), w*(1 + error)]) for v, w in [(0.01, 0.02)]][0]
                yield name, scalar, tuple(v[0] for v in row) if scalar else row
        return units

    def test_result_never_qualifies_and_names_the_failed_units(self):
        a = ctrl.artifact
        reference = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (reference/'manifest.json').write_text(json.dumps(dict(contract=1, actions=[2])), encoding='utf-8')
        for role in ('bf16', 'fp32'):
            (reference/(role+'.f32le')).write_text(role, encoding='utf-8')
        for backend in fp32.POLICIES:
            out = reference/backend
            out.mkdir()
            context = dict(source=self.source, manifest=ctrl.digest(reference/'manifest.json'), fp32_diagnostic=True)
            packet = dict(schema='native-glimmer-training-v1', mode='numerical', source=self.source,
                          manifest=context['manifest'], details=dict(native=a.sha(b'native')))
            def reset():
                for path in out.iterdir():
                    path.unlink()
                (out/'native.f32le').write_bytes(b'native')
                (out/'receipt.json').write_text(json.dumps(packet), encoding='utf-8')
                (out/'fp32.json').write_text(json.dumps(fp32.WITNESS[backend]), encoding='utf-8')
            def run(expected=ctrl.rms.RECEIPT, **change):
                doc = dict(request=dict(mode=fp32.MODE, backend=backend))
                return ctrl.child_result(doc, out, context | change, reference, expected)
            bad = 'sft.v.' + fp32.FACTOR
            with patch.object(a, 'WIDTH', 6), patch.object(a, 'verify_directory', return_value=ctrl.rms.RECEIPT), \
                    patch.object(a, 'decode', side_effect=lambda data: data.decode()), \
                    patch.object(a, 'check_math') as math_check, \
                    patch.object(fp32.variants, 'units', self.fake({bad: 0.05})):
                reset()
                result = run()
                self.assertIs(result['accepted'], False)
                self.assertEqual(result['arithmetic'], 'consistent')
                math_check.assert_called_with('native', 1, [2])
                self.assertEqual(tuple(result['named']), fp32.NAMED)
                self.assertEqual(result['named'][bad]['verdict'], 'defect')
                self.assertAlmostEqual(result['named'][bad]['ratio'][0], 0.5, places=5)
                self.assertEqual(result['counts'], dict(rounding=174, unexplained=0, defect=1))
                math_check.side_effect = ValueError('native ratio mismatch')
                self.assertEqual(run()['arithmetic'], 'native ratio mismatch')
                for change, message in ((dict(expected='0'*64), 'oracle'), (dict(fp32_diagnostic=None), 'oracle'),
                                        (dict(manifest='0'*64), 'reference changed')):
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                        run(**change)
                for name, data in (('fp32.json', dict(fp32.WITNESS[backend], activations='BF16')),
                                   ('extra', {}), ('receipt.json', dict(packet, mode='grpo')),
                                   ('receipt.json', dict(packet, details=dict(native='0'*64)))):
                    reset()
                    (out/name).write_text(json.dumps(data), encoding='utf-8')
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        run()
                reset()
                (out/'fp32.json').unlink()
                with self.assertRaisesRegex(ValueError, 'inventory'):
                    run()

    def test_report_states_the_scale_and_floor_behind_each_ratio(self):
        # Four KL values whose own BF16 errors differ, and one matrix row.
        own = [1e-6, 7e-6, 3e-5, 7e-5]
        rows = [(f'grpo.kl[{i}]', True, (error, 0., 7.4e-5)) for i, error in enumerate(own)]
        rows.append(('sft.logits[0]', False, ([1.1, 2.], [1., 2.], [1.01, 2.])))
        with patch.object(fp32.variants, 'units', return_value=rows):
            report = fp32.compare(None, None, None)
        scale = math.sqrt(sum(v*v for v in own) / 4)
        for index, error in enumerate(own):
            row = report[f'grpo.kl[{index}]']
            self.assertEqual(row['bf16'], [error])
            self.assertAlmostEqual(row['scale'][0], scale)
            self.assertEqual(row['floor'], [32*2**-23])
        for row in report.values():
            self.assertEqual(len(row['floor']), len(row['native']))
            self.assertEqual(row['ratio'], [n/s for n, s in zip(row['native'], row['scale'], strict=True)])
        self.assertEqual(report['sft.logits[0]']['scale'], report['sft.logits[0]']['bf16'])

    def test_report_names_the_limit_that_decided(self):
        def decided(name, scalar, shadow, errors, scales):
            row = fp32.grade(name, scalar, shadow, errors, scales)
            return row['verdict'], row['decided_by']
        floor = 32*2**-23
        # The sealed field scale of grpo.kl. Its ratio limit, 5.9e-7, is below the floor.
        self.assertEqual(decided('grpo.kl[2]', True, 2.5e-6, [2e-6], [3.87e-5]), ('rounding', 'floor'))
        self.assertEqual(decided('grpo.kl[2]', True, 2.5e-6, [1.01*floor], [3.87e-5]), ('unexplained', 'floor'))
        self.assertEqual(decided('grpo.logprob[2]', True, -1., [1e-5], [7e-3]), ('rounding', 'ratio'))
        # The metric furthest over its limit decides a matrix row.
        self.assertEqual(decided('sft.v.x', False, [1.], [.5, 0., 0.], [1., 0., 1.]), ('defect', 'ratio'))
        self.assertEqual(decided('sft.v.x', False, [1.], [0., .5, 0.], [1., 0., 1.]), ('defect', 'floor'))
        self.assertEqual(decided('sft.v.x', False, [1.], [.5, .5, 0.], [1., 0., 1.]), ('defect', 'floor'))
        notes = ' '.join(fp32.NOTES)
        for text in ('ratio = native / scale', 'grpo.kl', '3.8e-6', '1%', 'cluster of "unexplained"'):
            self.assertIn(text, notes)

    def execute(self, backend, policy, mode):
        """Run the real receiver with a fake build and child. Return its receipt and the child's environment."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        slot = root/'slot'
        slot.mkdir()
        (slot/'proof').write_bytes(b'binary')
        doc = self.plan(dict(self.request(backend, policy), mode=mode))
        environment = {'GLIMMER_NATIVE_TRAINING_PLAN_SHA256': ctrl.bridge.sha(doc), 'DEV_HOST_ROOT': str(root),
                       'CARGO_TARGET_DIR': str(slot), 'RUNNER_TEMP': str(root)}
        seen = {}
        def owned(path, _):
            path.mkdir(parents=True)
            return path
        def fetch(_, reference, __):
            reference.mkdir()
            (reference/'manifest.json').write_text('{}', encoding='utf-8')
            return ctrl.rms.RECEIPT
        def child(argv, _backend, _policy, work, env, *, label):
            seen.update(env)
            for stream in ('stdout', 'stderr'):
                (work/f'{label}.{stream}.log').write_text(lines()[0] if stream == 'stdout' else '', encoding='utf-8')
            return dict(device_claim=dict.fromkeys(('post_execution_verified', 'protocol', 'borrowed', 'device_uuid',
                                                    'physical_index', 'lease_released')),
                        process=dict(admission=dict(policySha256='0'*64)))
        def graded(_doc, _out, context, *_):
            self.assertEqual(json.loads(seen['GLIMMER_TRAINING_CONTEXT']), context)
            return dict(accepted=mode != fp32.MODE)
        discovery = Path(root/'discovery')
        discovery.write_text('', encoding='utf-8')
        compiled = dict(executable=str(slot/'proof'), features=doc['proof']['cargo_features'])
        # Only the receiver sees the simulated host, because pathlib also reads os.name.
        host = SimpleNamespace(name='nt' if backend == 'candle-cuda' else 'posix', environ=environment)
        fakes = [patch.object(ctrl, 'os', host), patch.object(ctrl.oracle, 'checkout', return_value=(1, 1)),
                 patch.object(ctrl.native, 'require_host'), patch.object(ctrl.native, 'owned_output', owned),
                 patch.object(ctrl.native, 'verified_toolchain', return_value={}),
                 patch.object(ctrl.native, 'prepare_build', return_value=PREPARED),
                 patch.object(ctrl.native, 'verify_discovery', return_value=compiled),
                 patch.object(ctrl.native, 'verify_execution', return_value={}),
                 patch.object(ctrl.artifact, 'fetch', fetch), patch.object(ctrl.snapshots, 'stage_bf16', return_value=root),
                 patch.object(ctrl.snapshots, 'verify_bf16_bytes'), patch.object(ctrl.guard, 'verify_supervision'),
                 patch.object(ctrl, 'offline_environment', return_value={}), patch.object(ctrl, 'load_policy'),
                 patch.object(ctrl, 'metadata', return_value=discovery), patch.object(ctrl, 'assess_inputs', return_value={}),
                 patch.object(ctrl, 'plan', return_value=doc), patch.object(ctrl, 'verify_readers'),
                 patch.object(ctrl, 'guarded', child), patch.object(ctrl, 'child_result', graded)]
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            for fake in fakes:
                stack.enter_context(fake)
            ctrl.execute(doc)
        files = list((root/f'{ctrl.NAME}-1-1').iterdir())
        self.assertEqual(len(files), 1)
        return files[0].name, json.loads(files[0].read_text(encoding='utf-8')), seen

    def test_only_this_mode_reaches_fp32_activations(self):
        for backend, policy in (('candle-cuda', 'gpu1'), ('mlx', CV)):
            for mode in (fp32.MODE, 'numerical', ctrl.rms.MODE):
                with self.subTest(backend=backend, mode=mode):
                    name, receipt, env = self.execute(backend, policy, mode)
                    context = json.loads(env['GLIMMER_TRAINING_CONTEXT'])
                    selected = mode == fp32.MODE
                    self.assertEqual(context.get('fp32_diagnostic'), True if selected else None)
                    self.assertEqual(context.get('rms_diagnostic'), True if mode == ctrl.rms.MODE else None)
                    self.assertEqual(env.get('MLX_ENABLE_TF32'), '0' if selected and backend == 'mlx' else None)
                    self.assertEqual(env['GLIMMER_TRAINING_MODE'], 'numerical')
                    self.assertIs(receipt['accepted'], mode == 'numerical')
                    self.assertEqual(name, 'receipt.json' if mode == 'numerical' else 'diagnostic.json')
                    self.assertEqual(receipt['schema'], {fp32.MODE: fp32.SCHEMA, ctrl.rms.MODE: ctrl.rms.SCHEMA}.get(
                        mode, 'glimmer-native-training-receipt-v2'))


if __name__ == '__main__':
    unittest.main()
