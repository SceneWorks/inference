"""Metadata, grading and failure paths only. No model import or child execution."""
import inspect
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
        self.assertAlmostEqual(fp32.LIMIT, 2**-16 * math.sqrt(19968/2) * 10)
        self.assertAlmostEqual(fp32.DEFECT**2, fp32.LIMIT)
        shadow, scales = [1., -2.], [1., 1., 1.]
        self.assertEqual(fp32.grade('sft.logits[0]', False, shadow, [fp32.LIMIT, fp32.LIMIT, fp32.LIMIT**2], scales),
                         'rounding')
        for index, power in enumerate((1, 1, 2)):
            for factor, verdict in ((1.01*fp32.LIMIT, 'unexplained'), (1.01*fp32.DEFECT, 'defect')):
                errors = [0., 0., 0.]
                errors[index] = factor**power
                self.assertEqual(fp32.grade('sft.logits[0]', False, shadow, errors, scales), verdict)
        floor = 32*2**-23
        self.assertEqual(fp32.grade('grpo.kl[2]', True, 2.5e-6, [floor], [0.]), 'rounding')
        self.assertEqual(fp32.grade('grpo.kl[2]', True, 2.5e-6, [7.6e-5], [1e-4]), 'defect')
        # A clip scale far below one has no absolute allowance.
        self.assertEqual(fp32.grade('sft.clip_scale', True, 1e-3, [floor], [0.]), 'defect')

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
        (reference/'manifest.json').write_text(json.dumps(dict(contract=1, actions=[2])))
        for role in ('bf16', 'fp32'):
            (reference/(role+'.f32le')).write_text(role)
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
                (out/'receipt.json').write_text(json.dumps(packet))
                (out/'fp32.json').write_text(json.dumps(fp32.WITNESS[backend]))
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
                    (out/name).write_text(json.dumps(data))
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        run()
                reset()
                (out/'fp32.json').unlink()
                with self.assertRaisesRegex(ValueError, 'inventory'):
                    run()

    def test_only_this_mode_reaches_fp32_activations(self):
        body = inspect.getsource(ctrl.execute)
        self.assertIn("if request['mode'] == fp32.MODE:\n        env.update(fp32.ENVIRONMENT[backend])", body)
        self.assertEqual(body.count("context['fp32_diagnostic'] = True"), 1)
        self.assertIn("elif request['mode'] == fp32.MODE:\n        context['fp32_diagnostic'] = True", body)
        self.assertIn("for m in (rms, forward, fp32)}[request['mode']], accepted=False)", body)
        self.assertEqual(fp32.ENVIRONMENT, {'candle-cuda': {}, 'mlx': {'MLX_ENABLE_TF32': '0'}})


if __name__ == '__main__':
    unittest.main()
