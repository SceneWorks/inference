"""Metadata, synthetic scratch and refusal checks. No device or model execution."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.ci import glimmer_mlx_q8_components as q8, glimmer_quant_native as ctrl
from scripts.media_campaign_supervisor import canonical


class Q8Controls(unittest.TestCase):
    def setUp(self):
        self.request = dict(
            selection=ctrl.SELECTION, policy=q8.POLICY, source_sha='a'*40, backend='mlx', build='mlx_q8',
            mode='native-bf16kv', layer_residency='resident', offload_policy='resident', download_missing=True,
            bf16_reference=dict(source_sha='b8025f7f5ead38930859bd1f0ae575ce833af110', run_id=51218531251,
                                run_attempt=1, artifact_id=17614912489,
                                artifact_sha256='514acfe85f7710fb7de0cff2d810ecc099db6842194e04c2994722734c5ecfe5'),
            quant_reference=dict(source_sha='b44c730d7a52d4ab8de05535bfa2c7ad2fb15780', run_id=51328014545,
                                 run_attempt=1, artifact_id=17662297490,
                                 artifact_sha256='b5570148f12622b38a3d0bccbc7b766604e0a4507b870b1d561fb84cd18c5ae8'))
        self.plan = dict(request=self.request, q8_control=q8.CONTROL)

    def test_exact_manual_resident_cv_only(self):
        req = self.request
        row, policy = ctrl.exact_request(req, req['source_sha'])
        self.assertEqual(row['backend'], 'mlx')
        self.assertEqual(policy, ctrl.MLX_Q8_POLICY)
        self.assertEqual(ctrl.runner_for(req), ['self-hosted', 'macOS', 'ARM64', 'cv-validation', 'rw-llm', 'real-weights'])
        self.assertIs(ctrl.component_controller(req), q8)
        self.assertIn(ctrl.components.SCRIPT, q8.SOURCES)
        self.assertNotIn(ctrl.nvfp4_components.SCRIPT, q8.SOURCES)
        self.assertEqual(q8.CONTROL['environment'], {'MLX_ENABLE_TF32': '0'})
        for patch in (dict(build='int4', mode='w4a8-bf16kv'), dict(backend='candle-cuda'),
                      dict(layer_residency='sequential'), dict(offload_policy='sequential'),
                      dict(materialization='verified-local-int4-v1'), dict(quant_reference=req['bf16_reference']),
                      dict(bf16_reference=dict(req['bf16_reference'], run_attempt=2)), dict(q8_control={})):
            with self.assertRaises(ValueError):
                ctrl.exact_request(dict(req, **patch), req['source_sha'])
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_child(self.plan, None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_directory(None, self.plan, None, None, 1, 1)
        with self.assertRaisesRegex(ValueError, 'oracle closure'):
            q8.bind({}, {})

    def test_additional_temporary_memory_priced_only_in_the_diagnostic(self):
        base = dict(self.request, policy='glimmer-quant-native-mlx-nax-cv-validation-q8-resident-v3')
        model = dict(repo='test', revision='b'*40, sha256={'config.json':'d'*64})
        proof, policy = ctrl.exact_request(base, base['source_sha'])
        doc = dict(request=base, model=model, proof=proof, policy=policy)
        runtime = dict(build='mlx_q8', mode='native-bf16kv', repo='test', revision=model['revision'],
                       config_sha256='d'*64, device='mlx-metal', local_kv='bf16', global_kv='bf16',
                       activation='native', layer_residency='resident', offload_policy='resident',
                       load_required_bytes=65*1024**3, working_room_bytes=1, peak_allocated_bytes=1)
        ctrl.verify_identity(doc, runtime)
        doc.update(self.plan)
        with self.assertRaisesRegex(ValueError, 'host guard'):
            ctrl.verify_identity(doc, runtime)
        ctrl.verify_identity(doc, dict(runtime, working_room_bytes=0))

    def test_private_probe_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'short.projections'
            record = q8.PROBE.pack(b'x'*32, *([1.]*256))
            path.write_bytes(record * 72)
            self.assertEqual(len(q8.probes(path, 'short')['rows']), 72)
            for bad in (b'', b'y'+record[1:], q8.PROBE.pack(b'x'*32, *([1.]*255), 1.001),
                        q8.PROBE.pack(b'x'*32, *([1.]*255), float('nan'))):
                path.write_bytes(bad + record * 71)
                with self.assertRaises(ValueError):
                    q8.probes(path, 'short')

    def test_full_geometry_report_never_qualifies_or_emits_raw_values(self):
        size = q8.inventory()
        self.assertEqual((len(size), sum(size.values())), (26, 24664192))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, n in size.items():
                file = root / name
                file.parent.mkdir(exist_ok=True)
                if name.endswith('.projections'):
                    file.write_bytes(q8.PROBE.pack(b'x'*32, *([1.]*256)) * (n // q8.PROBE.size))
                else:
                    with file.open('wb') as stream:
                        stream.truncate(n)
            (root / 'runtime.json').write_bytes(canonical(dict.fromkeys((
                'build mode repo revision load_required_bytes working_room_bytes peak_allocated_bytes '
                'config_sha256 device local_kv global_kv activation layer_residency offload_policy').split())))
            def compare(_, geometry, key, shape, scratch, arms):
                fail = (geometry['name'], key) == ('window', 'logits')
                def row(a):
                    miss = a == 'stock' and (fail or (fail_short and geometry['name'] == 'short'))
                    return dict(errors=dict(max_abs=observed if miss else 0.),
                                within_frozen_limits=not miss, actual=1., expected=2.)
                return dict(arms={a: dict(rows=[row(a) for _ in range(shape[0])]) for a in arms},
                            limits=dict(max_abs=limit), delta=[row(None)])
            cross = dict(max_case_mean_nll_increase_nats=0.11)
            with (mock.patch.object(q8.paired, 'compare_matrix', compare),
                  mock.patch.object(q8.artifact, 'analyze_matrix', return_value=(None, None, None, cross)) as analyze):
                observed, limit, fail_short = q8.EARLIER['max_abs'], q8.EARLIER['limit'], False
                data = q8.comparison(self.plan, 'a'*64, root/'quant-reference', root)
                self.assertIs(data['original_failure_reproduced'], True)
                self.assertIs(data['accepted'], False)
                self.assertEqual(len(data['matrices']), 12)
                self.assertEqual(data['bf16_fidelity_limits']['max_case_mean_nll_increase_nats'], 0.10)
                for name, case in q8.cases().items():
                    for arm in q8.ARMS:
                        self.assertEqual(data['matrices'][f'{name}.logits']['arms'][arm]['bf16_fidelity'], cross)
                        analyze.assert_any_call(root / arm / f'{name}.logits.native.f32le',
                                                root / 'quant-reference' / f'{name}.logits.shadow.f32le',
                                                [len(case['forced_ids'])+1, 202048],
                                                root / 'bf16-reference' / f'{name}.logits.bf16.f32le', case['forced_ids'])
                self.assertEqual(len(data['controls']['window']['rows']), 108)
                for key in (b'"expected":', b'"actual":'):
                    self.assertNotIn(key, canonical(data))
                data['accepted'] = True
                with self.assertRaisesRegex(ValueError, 'differs'):
                    q8.verify_report(self.plan, data, 'a'*64, root/'quant-reference', root)
                for observed, limit, fail_short in ((0., limit, False), (observed, 0., False), (observed, limit, True)):
                    with self.assertRaisesRegex(ValueError, 'stock did not reproduce'):
                        q8.comparison(self.plan, 'a'*64, root/'quant-reference', root)
            (root / 'short.projections').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'size'):
                q8.verify_scratch(root)
            (root / 'wide' / 'unexpected').touch()
            with self.assertRaisesRegex(ValueError, 'inventory'):
                q8.verify_scratch(root)
