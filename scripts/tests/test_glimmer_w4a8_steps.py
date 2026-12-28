"""Own-input W4A8 step check: request, capture, report and offline synthetic separation."""
import base64
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts.ci import glimmer_quant_native as ctrl, glimmer_quant_reference as oracle
from scripts.ci import glimmer_quant_reference_formats as formats
from scripts.ci import glimmer_w4a8_steps as steps

SOURCE = 'a' * 40
SYNTHETIC = 'GLIMMER_W4A8_STEPS_SYNTHETIC'  # Set only in the child process that may import PyTorch.
CAPTURE = 'crates/llm/candle-llm/src/models/llama/glimmer_components/steps.rs'


def request(mode='w4a8-q4kv', gpu=0):
    ref = dict(source_sha='b'*40, run_id=7, run_attempt=1, artifact_id=8, artifact_sha256='c'*64)
    return dict(selection=ctrl.SELECTION, source_sha=SOURCE, backend='candle-cuda', build='int4', mode=mode,
                policy=f'glimmer-w4a8-steps-gpu{gpu}-v1', download_missing=True, layer_residency='resident',
                offload_policy='resident', quant_reference=dict(ref, run_id=9), bf16_reference=ref)


def passing(q4):
    """A report in which nothing failed and every control was refused once."""
    report = steps.expected_counts(q4)
    for layers in report.values():
        for layer in layers.values():
            for groups in layer['spans'].values():
                for group, rows in groups.items():
                    if group == 'rounding':
                        groups[group] = {step: dict(values=count, permitted=count//50, expected=count/250, native=9, reference=8,
                                                    controls=dict.fromkeys(steps.ROUNDING_CONTROLS, count//9)) for step, count in rows.items()}
                        continue
                    groups[group] = {step: [int(group == 'controls'), count] for step, count in rows.items()}
            if 'pack' in layer:
                layer['pack'] = {step: [0, count] for step, count in layer['pack'].items()}
    return report


class Protocol(unittest.TestCase):
    def test_the_rule_is_the_locked_version(self):
        # Every function and constant of the rule, and the equations it replays. A new version needs the owner's
        # approval. List it under "Versions of the rule" in quant_native.md before you change a digest here.
        for name, digest in (('glimmer_w4a8_steps.py', '7468fc37d9a5055cf10f0768ba585825b6d6b0bf2f08af1d8416eb689b02f90a'),
                             ('glimmer_w4a8_components.py', 'fadf9fb207fe3127d4fbe5a55458421ad4e6b753ba1b5b5e995148c4615ffde9')):
            text = (ctrl.ROOT / 'scripts/ci' / name).read_text(encoding='utf-8')
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), digest, name)

    def test_exact_request_selects_the_step_check_and_not_the_whole_model_proof(self):
        for mode in ('w4a8-bf16kv', 'w4a8-q4kv'):
            for gpu in (0, 1):
                value = request(mode, gpu)
                _, policy = ctrl.exact_request(value, SOURCE)
                self.assertEqual(policy, ctrl.POLICIES[f'glimmer-quant-native-gpu{gpu}-v1'])
                self.assertIs(ctrl.component_controller(value), ctrl.components)
                with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                    ctrl.verify_child(dict(request=value), None, None, None, None, None)
        for change in (dict(mode='w4a16-q4kv'), dict(mode='w4a16-bf16kv'), dict(build='nvfp4', mode='mixed-bf16kv'),
                       dict(backend='mlx'), dict(layer_residency='sequential'), dict(offload_policy='sequential')):
            with self.subTest(change), self.assertRaises(ValueError):
                ctrl.exact_request(request() | change, SOURCE)

    def test_plan_binds_the_method_and_no_sealed_reference_file_changes(self):
        for path in (steps.__file__, ctrl.ROOT / CAPTURE, ctrl.ROOT / 'crates/llm/testdata/glimmer/quant_native.md'):
            name = Path(path).relative_to(ctrl.ROOT).as_posix()
            self.assertIn(name, ctrl.components.SOURCES)
            self.assertNotIn(name, (*oracle.CLOSURE, *ctrl.variants.CLOSURE))

    def test_native_capture_uses_the_same_cases_spans_and_layers(self):
        text = (ctrl.ROOT / CAPTURE).read_text(encoding='utf-8')
        rust = {name: (int(total), int(predictors), tuple((int(a), int(b)) for a, b in re.findall(r'\((\d+), (\d+)\)', spans)))
                for name, total, predictors, spans in re.findall(r'\(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*&\[(.*?)\],?\s*\)', text, re.S)}
        self.assertEqual(rust, {name: (spans[-1][1], steps.predictors(steps.frozen()[name]), spans) for name, spans in steps.SPANS.items()})
        self.assertEqual(list(rust), list(steps.frozen()))
        self.assertIn(f'const LAYERS: [usize; 5] = {list(steps.LAYERS)};', text)
        self.assertIn(f"const EVERY_LAYER: &[(usize, usize)] = &{list(steps.EVERY_LAYER['short'])};", text)
        self.assertEqual((list(steps.EVERY_LAYER), list(steps.frozen())[0]), (['short'], 'short'))
        text_config = json.loads((formats.DATA / 'geometry.json').read_bytes())['publisher']['int4']['config']['text_config']
        self.assertEqual([kind == 'full_attention' for kind in text_config['layer_types']],
                         [steps.layer_global(i) for i in range(steps.DECODER_LAYERS)])
        # Every whole-model tap is captured, and the short predictor rows are captured in every layer.
        self.assertLessEqual(set(steps.TAPS), set(steps.layers('short')))
        short, (start, stop) = steps.frozen()['short'], steps.EVERY_LAYER['short'][0]
        self.assertEqual((stop, start <= stop - steps.predictors(short)), (len(short['position_ids']), True))
        self.assertLess(sum(steps.sizes(True).values()), 1 << 30)

    def test_capture_inventory_and_whole_model_binding_are_exact(self):
        cases = [dict(name='short', input_ids=[5], forced_ids=[6], position_ids=[0, 1], media=[]),
                 dict(name='image', input_ids=[5], forced_ids=[6], position_ids=[0, 1], media=[dict(token_ranges=[[0, 1]])])]
        inputs = {case['name']: {key: case[key] for key in ('input_ids', 'position_ids')} for case in cases}
        with (tempfile.TemporaryDirectory() as tmp, mock.patch.object(steps, 'SPANS', dict.fromkeys(inputs, ((0, 2),))),
              mock.patch.object(steps, 'EVERY_LAYER', {'short': ((0, 2),)}),
              mock.patch.object(steps.artifact, 'cases', return_value=cases)):
            root = Path(tmp)
            (root / 'steps').mkdir()
            for name, size in steps.sizes(True).items():
                fill = struct.pack('<H', 0x3f80) if name.endswith(('.tap', '.input')) else bytes(2)
                (root / 'steps' / name).write_bytes(fill * (size // 2))
            shapes = {f'{case["name"]}.{key}.native.f32le': math.prod(shape)
                      for case in cases for key, shape in steps.artifact.matrix_shapes(case).items()}
            self.assertEqual(steps.row_names(), list(shapes))
            for name, count in shapes.items():
                (root / name).write_bytes(struct.pack('<f', 1.) * count)

            def record():
                rows = {name: dict(sha256=steps.artifact.file_digest(root / name)) for name in shapes}
                (root / 'native.json').write_text(json.dumps(dict(
                    request=dict(mode='w4a8-q4kv'), runtime=dict(global_kv='q4'), plan_sha256='d'*64, inputs=inputs, rows=rows)),
                    encoding='utf-8')
                return {name: row['sha256'] for name, row in rows.items()}

            digests = record()
            ctrl.components.verify_scratch(root)
            ctrl.components.verify_scratch(root)
            self.assertEqual(json.loads((root / 'runtime.json').read_bytes()), dict(global_kv='q4'))
            plan = dict(request=dict(mode='w4a8-q4kv'))
            self.assertEqual(steps.verify_binding(plan, 'd'*64, root), digests)
            with self.assertRaisesRegex(ValueError, 'another plan'):
                steps.verify_binding(plan, 'e'*64, root)

            def refuse(path, data, message, record_rows=True):
                original = path.read_bytes()
                path.write_bytes(data)
                if record_rows:
                    record()
                with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, message):
                    steps.verify_binding(plan, 'd'*64, root)
                path.write_bytes(original)
                record()

            # One value: another low BF16 byte, another high byte, or bits below BF16.
            one = struct.pack('<f', 1.)
            for name in ('short.tap1', 'short.tap37', 'short.tap49', 'image.tap37', 'image.tap49'):
                path = root / f'{name}.native.f32le'
                for bits in (0x3f810000, 0x40800000, 0x3f800001, 0x3f800100):
                    refuse(path, path.read_bytes()[:-4] + struct.pack('<I', bits), f'whole-model output: {name.replace(".tap", " layer ")}')
            path = root / 'image.projection.native.f32le'
            refuse(path, path.read_bytes()[:-4] + struct.pack('<I', 0x3f810000), 'image row 0 is not the vision tower output')
            for name in ('short.tap13', 'image.logits'):
                path = root / f'{name}.native.f32le'
                refuse(path, one * (path.stat().st_size // 4 - 1) + struct.pack('<f', 2.), 'other whole-model rows', record_rows=False)
            # A layer that no whole-model row covers must still start from the output of the one before.
            path = root / 'steps/short.20.input'
            refuse(path, path.read_bytes()[:-2] + bytes(2), 'input of short layer 20 is not the output of layer 19')
            tap = root / 'steps/short.49.tap'
            tap.write_bytes(bytes(3))
            with self.assertRaisesRegex(ValueError, 'wrong-sized'):
                steps.verify_scratch(root)
            tap.unlink()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                steps.verify_scratch(root)

    def test_report_refuses_a_failed_step_an_accepted_control_and_missing_coverage(self):
        for mode in ('w4a8-bf16kv', 'w4a8-q4kv'):
            q4 = mode.endswith('-q4kv')
            _, policy = ctrl.exact_request(request(mode), SOURCE)
            plan = dict(request=request(mode), policy=policy)
            report = dict(schema=steps.SCHEMA, accepted=True, plan_sha256='d'*64, torch='2.11.0+cu130', mode=mode,
                          device_uuid=policy['cudaDeviceUuid'], peak_allocated_bytes=1, peak_reserved_bytes=2, cases=passing(q4),
                          failures=dict(count=0, first=[]), files=dict.fromkeys(steps.sizes(q4), 'e'*64),
                          rows=dict.fromkeys(steps.row_names(), 'f'*64),
                          samples={f'long.{layer}.{key}': base64.b64encode(bytes(size)).decode()
                                   for layer in steps.LAYERS for key, size in steps.sample_sizes().items()})
            ctrl.components.verify_report(plan, report, 'd'*64, None)
            span = report['cases']['long']['0']['spans']['17135-17167']
            self.assertEqual({key.split('.')[0] for key in span['controls']}, {'rope-bf16', 'codes-truncated', 'scale-128'})
            self.assertEqual('kv-unquantized.attention' in report['cases']['long']['51']['spans']['17135-17167']['controls'], q4)

            def ends(bad, block, span='predictors'):
                return bad['cases']['window'][block]['spans'][span]

            def edit(change):
                bad = deepcopy(report)
                change(bad, bad['cases']['long']['0']['spans']['17135-17167'])
                return bad

            for message, change in (
                    ('native long layer 0 .* q_rope', lambda r, s: s['native']['q_rope'].__setitem__(0, 1)),
                    ('native .* o.codes', lambda r, s: s['native']['o.codes'].__setitem__(0, 1)),
                    ('reference .* attention', lambda r, s: s['reference']['attention'].__setitem__(0, 1)),
                    ('controls .* rope-bf16.k_rope', lambda r, s: s['controls']['rope-bf16.k_rope'].__setitem__(0, 0)),
                    ('controls .* scale-128.down', lambda r, s: s['controls']['scale-128.down'].__setitem__(0, 0)),
                    ('rounding .* native down', lambda r, s: s['rounding']['down'].update(native=s['rounding']['down']['permitted']+1)),
                    ('rounding .* reference o:', lambda r, s: s['rounding']['o'].update(reference=s['rounding']['o']['permitted']+1)),
                    ('rounding .* weight-fp32 down', lambda r, s: s['rounding']['down']['controls'].update(
                        {'weight-fp32': s['rounding']['down']['permitted']})),
                    ('wrong count: rounding', lambda r, s: s['rounding']['k'].update(expected=s['rounding']['k']['permitted']*.99)),
                    ('native window layer embedding .* input', lambda r, s: ends(r, 'embedding', '2032-2064')['native']['input'].__setitem__(0, 1)),
                    ('controls .* next-token.input', lambda r, s: ends(r, 'embedding', '2032-2064')['controls']['next-token.input'].__setitem__(0, 0)),
                    ('native window layer head .* logits', lambda r, s: ends(r, 'head')['native']['logits'].__setitem__(0, 1)),
                    ('controls .* multiplier-bf16.logits', lambda r, s: ends(r, 'head')['controls']['multiplier-bf16.logits'].__setitem__(0, 0)),
                    ('controls .* norm-scaled.norm', lambda r, s: ends(r, 'head')['controls']['norm-scaled.norm'].__setitem__(0, 0)),
                    ('native short layer 20 .* down.scale', lambda r, s: r['cases']['short']['20']['spans']['153-161']['native']['down.scale'].__setitem__(0, 1)),
                    ('lacks a layer', lambda r, s: r['cases']['window'].pop('head')),
                    ('lacks a layer', lambda r, s: r['cases']['short'].pop('20')),
                    ('evidence', lambda r, s: r['rows'].popitem()),
                    ('evidence', lambda r, s: r['rows'].update({'window.tap37.native.f32le': 'x'})),
                    ('evidence', lambda r, s: r['files'].popitem()),
                    ('evidence', lambda r, s: r['samples'].update({'long.0.k_rope': ''})),
                    ('evidence', lambda r, s: r['failures'].update(count=1)),
                    ('incomplete', lambda r, s: s['native'].pop('tap')),
                    ('wrong count', lambda r, s: s['native']['tap'].__setitem__(1, 7)),
                    ('lacks a span', lambda r, s: r['cases']['long']['0']['spans'].pop('8192-8224')),
                    ('lacks a layer', lambda r, s: r['cases']['long'].pop('51')),
                    ('lacks a case', lambda r, s: r['cases'].pop('window')),
                    ('identity', lambda r, s: r.update(accepted=False)),
                    # A receipt from before every layer and the head were checked.
                    ('identity', lambda r, s: r.update(schema='glimmer-w4a8-steps-v1')),
                    ('identity', lambda r, s: r.update(mode='w4a8-bf16kv' if q4 else 'w4a8-q4kv'))):
                with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                    ctrl.components.verify_report(plan, edit(change), 'd'*64, None)
            # A failed run prints this report to a log with a fixed cap.
            self.assertLess(len(ctrl.canonical(report)) + (1 << 16), policy['stdoutCapBytes'])
            if q4:
                bad = edit(lambda r, s: r['cases']['long']['3']['pack']['kv_offset'].__setitem__(0, 1))
                with self.assertRaisesRegex(ValueError, 'pack kv_offset'):
                    ctrl.components.verify_report(plan, bad, 'd'*64, None)


    def test_published_receipt_binds_source_mode_run_references_and_verdict(self):
        value = request()
        proof, policy = ctrl.exact_request(value, SOURCE)
        model = formats.pinned_model('int4', json.loads((ctrl.ROOT / oracle.MODEL_FILES).read_bytes()))
        plan = dict(request=value, proof=proof, policy=policy, source=dict(revision=SOURCE, tree='d'*40), model=model,
                    staged_model=ctrl.snapshots.staged_model('int4'))
        sha = hashlib.sha256(ctrl.canonical(plan)).hexdigest()
        bindings = dict(quant_reference_receipt_sha256='1'*64, bf16_reference_receipt_sha256='2'*64)
        root = 'C:\\models\\int4'

        def item(name):
            path = f'{root}\\{name}'
            return dict(absolute_lexical_path=dict(display=path, os_encoded_hex=path.encode().hex()))

        inputs = [dict(role='model-weights', items=[item(name) for name in plan['staged_model']['sha256'] if name.endswith('.safetensors')]),
                  dict(role='tokenizer', items=[item('tokenizer.json')]), dict(role='artifact-input', items=[item('config.json')])]
        receipt = dict(
            schema=ctrl.components.SCHEMA, accepted=False, source=plan['source'], request=value, run_id=7, run_attempt=1, plan_sha256=sha,
            **bindings, compiled=dict(executable='t.exe', features=proof['cargo_features']), executable_sha256='3'*64, discovery={},
            body_argv=['t.exe', proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1'], supervision={},
            execution=dict(actual_devices=['candle-cuda'], body_completed=1, parent_completed=None, successful_libtest_summaries=1),
            input_assessment=dict(actual_inputs=inputs), independent_supervision={},
            independent_argv=['python', '-I', 'D:\\src\\' + ctrl.components.SCRIPT.replace('/', '\\'), 'plan', root, 'quant', 'rows', 'out'],
            runtime=dict(build='int4', mode=value['mode'], repo=model['repo'], revision=model['revision'], config_sha256=model['sha256']['config.json'],
                         device='candle-cuda', local_kv='bf16', global_kv='q4', activation='w4a8', layer_residency='resident',
                         offload_policy='resident', host_required_bytes=1, device_required_bytes=1, cuda_ordinal=0,
                         cuda_visibility=policy['cudaDeviceUuid']),
            comparison=dict(schema=steps.SCHEMA, accepted=True, plan_sha256=sha, torch='2.11.0+cu130', mode=value['mode'],
                            device_uuid=policy['cudaDeviceUuid'], peak_allocated_bytes=1, peak_reserved_bytes=2, cases=passing(True),
                            failures=dict(count=0, first=[]), files=dict.fromkeys(steps.sizes(True), 'e'*64),
                            rows=dict.fromkeys(steps.row_names(), 'f'*64),
                            samples={f'long.{layer}.{key}': base64.b64encode(bytes(size)).decode()
                                     for layer in steps.LAYERS for key, size in steps.sample_sizes().items()}))
        with mock.patch.object(ctrl, 'verify_process') as process, mock.patch.object(ctrl, 'verify_supervision') as supervision:
            def verify(value=receipt, document=plan, run=7):
                ctrl.verify_step_receipt(document, value, run, 1, bindings)
            verify()
            process.assert_called_once()
            self.assertEqual([call.args[2] for call in supervision.call_args_list], [receipt['body_argv'], receipt['independent_argv']])
            identity, body = 'another source, mode, package or run', 'registered native body'
            tampered = deepcopy(receipt['comparison'])
            tampered['cases']['long']['0']['spans']['17135-17167']['native']['q_rope'][0] = 1
            for message, change in (
                    (identity, dict(source=dict(revision='f'*40, tree='d'*40))), (identity, dict(request=request('w4a8-bf16kv'))),
                    (identity, dict(run_id=8)), (identity, dict(plan_sha256='0'*64)), (identity, dict(quant_reference_receipt_sha256='0'*64)),
                    (identity, dict(accepted=True)), (identity, dict(accepted=0)), (identity, dict(extra=1)),
                    ('refused this source', dict(comparison=dict(receipt['comparison'], accepted=False))),
                    ('step check failed', dict(comparison=tampered)),
                    (body, dict(body_argv=['t.exe'])), (body, dict(execution=dict(receipt['execution'], body_completed=0))),
                    (body, dict(executable_sha256='x')), (body, dict(compiled=dict(executable='t.exe', features=[]))),
                    (body, dict(independent_argv=['python', '-I', 'other.py', *receipt['independent_argv'][3:]])),
                    ('packed runtime', dict(runtime=dict(receipt['runtime'], global_kv='bf16'))),
                    ('sealed source shards', dict(input_assessment=dict(actual_inputs=[dict(inputs[0], items=inputs[0]['items'][1:]), *inputs[1:]])))):
                with self.subTest(message, change=sorted(change)), self.assertRaisesRegex(ValueError, message):
                    verify(receipt | change)
            with self.assertRaisesRegex(ValueError, identity):
                verify(run=8)
            with self.assertRaisesRegex(ValueError, 'does not select'):
                verify(document=dict(plan, request=dict(value, policy='glimmer-quant-native-gpu0-v1')))
            for name in ('verify_process', 'verify_supervision'):
                with mock.patch.object(ctrl, name, side_effect=ValueError('guard')), self.assertRaisesRegex(ValueError, 'guard'):
                    verify()

    def test_failed_check_prints_its_whole_report_and_stays_red(self):
        fake = SimpleNamespace(torch=SimpleNamespace(
            bfloat16=None, __version__='2.11.0+cu130', inference_mode=lambda: redirect_stdout(sys.stdout),
            cuda=SimpleNamespace(max_memory_allocated=lambda: 1, max_memory_reserved=lambda: 2)), QuantReference=lambda *a: None)
        text = json.loads((formats.DATA / 'geometry.json').read_bytes())['publisher']['int4']['config']
        for bad in (False, True):
            cases = passing(True)
            if bad:
                for layers in cases.values():
                    for groups in layers['0']['spans'].values():
                        for row in groups['native'].values():
                            row[0] = 1
            log = io.StringIO()
            with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(log), mock.patch.object(steps, 'verify_binding', return_value={}),
                  mock.patch.object(steps, 'load'), mock.patch.object(steps, 'evidence', return_value=dict(files={}, samples={})),
                  mock.patch.object(steps, 'check_ends', side_effect=[
                      {key: case[key] for key in ('embedding', 'head')} for case in cases.values()]),
                  mock.patch.object(steps, 'check_layer', side_effect=[
                      layer for case in cases.values() for key, layer in case.items() if key.isdigit()])):
                path = Path(tmp) / 'comparison.json'
                args = (dict(request=request()), 'd'*64, fake, 'GPU', (text, {}, {}, None, None), Path(tmp), path)
                if bad:
                    with self.assertRaisesRegex(ValueError, 'failed 407 times'):
                        steps.main(*args)
                    self.assertFalse(path.exists())
                    report = json.loads(log.getvalue())
                    self.assertEqual((report['accepted'], report['failures']['count'], len(report['failures']['first'])), (False, 407, 100))
                    self.assertEqual(report['cases'], json.loads(json.dumps(cases)))
                else:
                    steps.main(*args)
                    self.assertTrue(json.loads(path.read_bytes())['accepted'])
                    # Layer 20 is captured for the short case only, but its attention kind counts too.
                    other = deepcopy(text)
                    other['text_config']['layer_types'][20] = 'full_attention'
                    with self.assertRaisesRegex(ValueError, 'another attention kind'):
                        steps.main(*args[:4], (other, {}, {}, None, None), *args[5:])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "numpy", "safetensors")), "needs PyTorch")
    def test_synthetic_arithmetic_in_its_own_process(self):
        # Other modules check that their imports do not load PyTorch into this process.
        result = subprocess.run([sys.executable, '-m', 'unittest', 'scripts.tests.test_glimmer_w4a8_steps.Synthetic'], cwd=ctrl.ROOT,
                                env=os.environ | {SYNTHETIC: '1'}, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('skipped', result.stderr)


@unittest.skipUnless(SYNTHETIC in os.environ, 'runs in the child process of Protocol')
class Synthetic(unittest.TestCase):
    """Random operands at the covered positions. Heads and keys have the real size, hidden rows are 512 wide."""

    HIDDEN, MLP = 512, 1024

    @classmethod
    def setUpClass(cls):
        import torch
        from scripts.ci import glimmer_quant_reference_model as q, glimmer_reference_model as bf16
        cls.torch, cls.q = torch, q
        for module in (q, bf16):
            patch = mock.patch.object(module, 'DEVICE', torch.device('cpu'))
            patch.start()
            cls.addClassCleanup(patch.stop)

    def setUp(self):
        self.random = self.torch.Generator().manual_seed(7)

    def normal(self, *shape):
        return self.torch.randn(shape, generator=self.random).bfloat16()

    def reference(self, layer):
        torch, prefix = self.torch, f'model.language_model.layers.{layer}.'
        text = dict(rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87, head_dim=128, sliding_window=2048,
                    layer_rope_theta=[0 if steps.layer_global(i) else 500000. for i in range(52)],
                    layer_types=['full_attention' if steps.layer_global(i) else 'sliding_attention' for i in range(52)])
        out = dict(q=4096, k=256, v=256, gate=4096, o=self.HIDDEN, mlp_gate=self.MLP, up=self.MLP, down=self.HIDDEN)
        wide = dict(norm=self.HIDDEN, o_in=4096, pre_ff=self.HIDDEN, down_in=self.MLP)
        weights, dense = {}, {}
        for key, (module, before) in steps.components.PROJECTIONS.items():
            n, k, name = out[key], wide[before], prefix + module
            dense[name + '.weight'] = 'BF16', (n, k)
            weights[name + '.weight_packed'] = torch.randint(0, 256, (n, k//2), generator=self.random).byte()
            weights[name + '.weight_scale'] = (torch.rand(n, k//256, generator=self.random)*.004 + .001).half()
            weights[name + '.weight_offset'] = (torch.rand(n, k//256, generator=self.random) - 8).half()
        for _, _, name in steps.components.RMS:
            if name:
                weights[prefix + name + '.weight'] = self.normal(self.HIDDEN) * .1
        ref = self.q.QuantReference(dict(text_config=text, vision_config={}), weights, torch.bfloat16, 'int4', 'w4a8-q4kv', {})
        ref.dense = dense
        return ref

    def capture(self, ref, layer, start, rows=32, q4=False):
        """Run the sealed equations once and save what the native decoder would save."""
        torch, q, F = self.torch, self.q, self.torch.nn.functional
        prefix, cfg, stop = f'model.language_model.layers.{layer}.', ref.text, start+rows
        theta, positions = cfg['layer_rope_theta'][layer], torch.arange(start, stop)
        x = dict(input=self.normal(rows, self.HIDDEN) * 3)

        def rms(before, after, name):
            x[after] = q.rms(x[before], cfg['post_norm_eps' if after.startswith('post_') else 'rms_norm_eps'],
                             ref.weight(prefix + name + '.weight'), 1)

        def linear(key):
            module, before = steps.components.PROJECTIONS[key]
            codes, scale = q.per_token_int8(x[before])
            x.update({key: ref.linear(x[before], prefix + module), key + '.codes': codes.bfloat16(), key + '.scale': scale})

        rms('input', 'norm', 'input_layernorm')
        for key in ('q', 'k', 'v', 'gate'):
            linear(key)
        for key in 'qk':
            x[key + '_norm'] = q.rms(x[key].reshape(rows, -1, 128), 1e-5).flatten(1)
        query, key = x['q_norm'].reshape(rows, -1, 128) * 3.87, x['k_norm'].reshape(rows, -1, 128)
        if theta:
            angles = q.frequencies(positions, 128, theta)
            query, key = q.neox(query, angles), q.neox(key, angles)
        # The earlier rows of the case are random keys and values of the same size.
        keys, values = q.rms(self.normal(stop, 2, 128), 1e-5), self.normal(stop, 2, 128) * x['v'].float().std().item()
        keys[start:], values[start:] = key, x['v'].reshape(rows, 2, 128)
        x.update(q_rope=query.flatten(1), k_rope=keys.flatten(1), v=values.flatten(1))
        if q4:
            codes, scale, offset = q.fractional_quant(torch.cat((keys, values), -1), 32)
            x['kv_codes'] = (codes[:, ::2] | codes[:, 1::2] << 4).reshape(stop, 256)
            x['kv_meta'] = torch.cat((scale, offset), 1).reshape(stop, 32)
            keys, values = q.fractional_cache(keys), q.fractional_cache(values)
        x['attention'] = steps.sealed_attention(q, ref, x, layer, start, keys, values)
        x['o_in'] = x['attention'] * x['gate'].sigmoid()
        linear('o')
        rms('o', 'post_attn', 'post_attention_layernorm')
        x['residual'] = x['input'] + x['post_attn']
        rms('residual', 'pre_ff', 'pre_feedforward_layernorm')
        linear('mlp_gate')
        linear('up')
        x['down_in'] = F.silu(x['mlp_gate']) * x['up']
        linear('down')
        rms('down', 'post_ff', 'post_feedforward_layernorm')
        x['tap'] = x['residual'] + x['post_ff']
        return x

    def check(self, ref, x, layer, start, rows=32):
        with self.torch.inference_mode():
            result = steps.check_layer(self.q, ref, x, layer, ((start, start+rows),))
        return result['spans'][f'{start}-{start+rows}'], result.get('pack', {})

    def ends(self, vocabulary=2048):
        """A small embedding, final norm and output head, and what a native decoder would save for them."""
        torch, q, k = self.torch, self.q, self.HIDDEN
        text = dict(rms_norm_eps=1e-5, output_multiplier=0.19611613513818404, final_logit_softcapping=20.)
        weights, dense = {}, {}
        for name in ('lm_head', 'model.language_model.embed_tokens'):
            dense[name + '.weight'] = 'BF16', (vocabulary, k)
            weights[name + '.weight_packed'] = torch.randint(0, 256, (vocabulary, k//2), generator=self.random).byte()
            weights[name + '.weight_scale'] = (torch.rand(vocabulary, k//256, generator=self.random)*.02 + .005).half()
            weights[name + '.weight_offset'] = (torch.rand(vocabulary, k//256, generator=self.random) - 8).half()
        weights['model.language_model.norm.weight'] = 1 + self.normal(k) * .1
        ref = q.QuantReference(dict(text_config=text, vision_config={}), weights, torch.bfloat16, 'int4', 'w4a8-bf16kv', {})
        ref.dense = dense
        x = dict(tap=self.normal(6, k) * 40)
        x['norm'] = q.rms(x['tap'], 1e-5, weights['model.language_model.norm.weight'])
        codes, scale = q.per_token_int8(x['norm'])
        x.update(codes=codes.bfloat16(), scale=scale)
        x['logits'] = 20. * (ref.linear(x['norm'], 'lm_head').float() * text['output_multiplier'] / 20.).tanh()
        return ref, x

    def test_embedding_norm_and_head_pass_and_each_defect_fails(self):
        torch, q = self.torch, self.q
        ref, x = self.ends()
        with torch.inference_mode(), mock.patch.object(steps, 'VOCABULARY', 2048):
            tokens = torch.arange(100, 132)
            first = q.rms(ref.embedding(tokens), 1e-5)
            result = steps.check_embedding(q, ref, first, tokens)
            self.assertEqual((result['native']['input'][0], result['reference']['input'][0]), (0, 0))
            self.assertGreater(result['controls']['next-token.input'][0], .9 * first.numel())
            # One row of another token, and one value that is one BF16 step off.
            bad, off = first.clone(), first.clone()
            bad[7] = first[8]
            off[3, 5] = off[3, 5].float() * (1 + 2**-6)
            for value in (bad, off):
                self.assertGreater(steps.check_embedding(q, ref, value, tokens)['native']['input'][0], 0)

            def head(**change):
                return steps.check_head(q, ref, {**x, **change})
            result = head()
            self.assertEqual(self.wrong(result['native'] | result['reference']), set())
            self.assertEqual(self.wrong(result['controls']), set(result['controls']))
            row = result['rounding']['head']
            self.assertLessEqual(max(row['native'], row['reference']), row['permitted'])
            self.assertGreater(min(row['controls'].values()), row['permitted'])

            def logits(value, multiplier=0.19611613513818404, cap=20.):
                return cap * (value.float() * multiplier / cap).tanh()
            sealed = ref.linear(x['norm'], 'lm_head')
            scaled = (x['norm'].float() * (1 + 2**-7)).bfloat16()
            codes, scale = q.per_token_int8(scaled)
            other = sealed.clone()
            other[:, 1:] = sealed[:, :-1]
            single = sealed.clone()
            column = single[2].abs().argmax()
            single[2, column] = single[2, column].float() * 1.25
            for step, change in (
                    ('logits', dict(logits=logits(sealed, .1962890625))), ('logits', dict(logits=logits(sealed, cap=20.5))),
                    ('logits', dict(logits=sealed.float() * .19611613513818404)),
                    ('head', dict(logits=logits(other))), ('head', dict(logits=logits(single))),
                    # A consistent run from a scaled norm still differs from the last layer's output.
                    ('norm', dict(norm=scaled, codes=codes.bfloat16(), scale=scale, logits=logits(ref.linear(scaled, 'lm_head')))),
                    ('norm', dict(norm=x['tap'])), ('head.codes', dict(codes=x['codes'].flip(-1))), ('head.scale', dict(scale=x['scale']*2))):
                with self.subTest(step=step, change=sorted(change)):
                    self.assertIn(step, self.wrong(head(**change)['native']))

    def test_logits_near_the_cap_and_at_zero_stay_inside_the_bound(self):
        torch = self.torch
        head = torch.cat((torch.linspace(-400, 400, 4001), torch.tensor([0., 2.**-130]))).bfloat16()[None]
        multiplier = 0.19611613513818404
        actual = 20. * (head.float() * multiplier / 20.).tanh()
        limit = steps.logit_limit(torch, head, multiplier, 20.)
        self.assertFalse(steps.outside(actual, limit).any())
        worse = actual.double() * (1 + 2.**-20)
        self.assertTrue(steps.outside(worse, limit)[head != 0].double().mean() > .99)

    def test_eight_rows_of_every_layer_still_separate_each_control(self):
        for layer, q4 in ((20, False), (23, True), (23, False)):
            with self.subTest(layer=layer, q4=q4):
                ref = self.reference(layer)
                x = self.capture(ref, layer, 153, rows=8, q4=q4)
                span, pack = self.check(ref, x, layer, 153, rows=8)
                self.assertEqual(self.wrong(span['native'] | span['reference'] | pack), set())
                self.assertEqual(self.wrong(span['controls']), set(span['controls']))
                for name, row in span['rounding'].items():
                    self.assertGreater(min(row['controls'].values()), row['permitted'], name)
                    self.assertLessEqual(max(row['native'], row['reference']), row['permitted'], name)
                # The weights of another layer fail at every projection.
                other = self.reference(layer)
                bad = self.check(other, x, layer, 153, rows=8)[0]
                self.assertLessEqual(set(steps.INPUT), self.wrong(bad['native']))

    def wrong(self, rows):
        return {step for step, (bad, _) in rows.items() if bad}

    def test_correct_arithmetic_passes_and_every_control_is_refused_at_covered_positions(self):
        for layer, start, q4 in ((0, 0, False), (0, 129, True), (0, 2032, False), (49, 17135, True),
                                 (3, 0, True), (3, 2335, False),
                                 (49, 8192, False), (51, 16368, True), (51, 17135, True)):
            with self.subTest(layer=layer, start=start, q4=q4):
                ref = self.reference(layer)
                x = self.capture(ref, layer, start, q4=q4 and steps.layer_global(layer))
                span, pack = self.check(ref, x, layer, start)
                self.assertEqual(self.wrong(span['native'] | span['reference'] | pack), set())
                self.assertEqual(self.wrong(span['controls']), set(span['controls']))
                for name, row in span['rounding'].items():
                    self.assertLessEqual(max(row['native'], row['reference']), row['permitted'], name)
                    self.assertGreater(min(row['controls'].values()), row['permitted'], name)
                self.assertEqual({name.split('.')[0] for name in span['controls']}, {
                    'codes-truncated', 'scale-128', *(['rope-bf16'] if layer in (0, 49) else []),
                    *(['kv-unquantized'] if q4 and layer in (3, 51) else [])})

    def test_rope_control_is_refused_in_every_covered_span(self):
        torch, q = self.torch, self.q
        ref = self.reference(0)
        for start, stop in sorted({span for spans in (*steps.SPANS.values(), *steps.EVERY_LAYER.values()) for span in spans}):
            rows = torch.arange(start, stop)
            x = {f'{key}_norm': q.rms(self.normal(stop-start, heads, 128), 1e-5).flatten(1) for key, heads in (('q', 32), ('k', 2))}
            angles, wrong = q.frequencies(rows, 128, 500000.), steps.rounded_rope(q, ref, x, 0, start)
            for key, scale in (('q', 3.87), ('k', 1)):
                value = x[f'{key}_norm'].reshape(stop-start, -1, 128) * scale
                limit = steps.rope_limit(torch, value, rows, 500000.)
                with self.subTest(start=start, key=key):
                    self.assertFalse(steps.refused(torch, q.neox(value, angles), limit).any())
                    self.assertTrue(steps.refused(torch, wrong[f'{key}_rope'], limit).any())

    def test_a_defect_in_the_captured_native_step_fails_that_step(self):
        torch, q = self.torch, self.q
        ref, start = self.reference(49), 17135
        x = self.capture(ref, 49, start)
        cut = {**x, 'v': x['v'][start:], 'k_rope': x['k_rope'][start:]}
        wrong = steps.rounded_rope(q, ref, cut, 49, start)
        bad = dict(x, q_rope=wrong['q_rope'].flatten(1))
        self.assertIn('q_rope', self.wrong(self.check(ref, bad, 49, start)[0]['native']))
        for before, key in (('norm', 'gate'), ('down_in', 'down')):
            for name, (codes, scale) in steps.wrong_activations(torch, x[before]).items():
                bad = {**x, key + '.codes': codes.bfloat16(), key + '.scale': scale}
                self.assertIn(key + ('.codes' if name == 'codes-truncated' else '.scale'),
                              self.wrong(self.check(ref, bad, 49, start)[0]['native']))
        # The largest value of one row of each floating-point output, 25 percent too large.
        for step in set(steps.WIDTHS) - {'input'}:
            value = x[step].clone()
            row = start if step in steps.HISTORY else 0
            column = value[row].abs().argmax()
            value[row, column] *= 1.25
            self.assertIn(step, self.wrong(self.check(ref, {**x, step: value}, 49, start)[0]['native']), step)

    def test_packed_kv_defects_fail_and_bytes_drive_attention(self):
        ref = self.reference(3)
        x = self.capture(ref, 3, 129, q4=True)
        raw = steps.sealed_attention(self.q, ref, x, 3, 129, x['k_rope'].reshape(-1, 2, 128), x['v'].reshape(-1, 2, 128))
        self.assertIn('attention', self.wrong(self.check(ref, dict(x, attention=raw), 3, 129)[0]['native']))
        for key, step in (('kv_codes', 'kv_codes'), ('kv_meta', 'kv_scale')):
            value = x[key].clone()
            value[5, 0] += 1
            self.assertEqual(self.wrong(self.check(ref, {**x, key: value}, 3, 129)[1]), {step})

    def test_bf16_rounding_and_other_accumulation_orders(self):
        torch = self.torch
        value = torch.randn(100000, generator=self.random) * torch.logspace(-36, 30, 100000)
        # FP32 inputs make PyTorch's single conversion an independent check.
        self.assertTrue(torch.equal(steps.bf16(torch, value.double()), value.bfloat16().double()))
        ties = torch.tensor([1 + 2**-8, 1 + 3*2**-8, 1 + 2**-8 + 2**-50], dtype=torch.float64)
        self.assertEqual(steps.bf16(torch, ties).tolist(), [1, 1 + 2**-6, 1 + 2**-7])
        for value in (math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, 'not finite'):
                steps.finite(torch.tensor([value]))
        with mock.patch.object(steps, 'bf16', lambda torch, value: value*(1+2**-52)), self.assertRaisesRegex(ValueError, 'not exact on this device'):
            ref = self.reference(3)
            self.check(ref, self.capture(ref, 3, 0), 3, 0)

    def test_projection_rounding_separates_defects_at_every_width(self):
        import numpy as np
        torch, q = self.torch, self.q
        for k, cancel in ((4096, False), (6656, False), (19968, False), (19968, True)):
            n, name = 256, 'p'
            packed = torch.randint(0, 256, (n, k//2), generator=self.random).byte()
            scale = (torch.rand(n, k//256, generator=self.random)*.004 + .001).half()
            offset = (torch.rand(n, k//256, generator=self.random) - 8).half()
            ref = self.q.QuantReference(dict(text_config={}, vision_config={}), {
                'p.weight_packed': packed, 'p.weight_scale': scale, 'p.weight_offset': offset}, torch.bfloat16, 'int4', 'w4a8-bf16kv', {})
            ref.dense = {'p.weight': ('BF16', (n, k))}
            x = self.normal(32, k)
            weight = ref.matrix(name, slice(0, n))
            if cancel:
                # Remove most of each row's result, so that it is far smaller than its products.
                basis = torch.linalg.qr(weight.double().T).Q
                x = (x.double() - .97*(x.double() @ basis) @ basis.T).bfloat16()
            codes, factor = q.per_token_int8(x)
            (exact, bound), norm, wrong = steps.projection(torch, q, ref, name, codes, factor)
            permitted, expected = steps.rounding_limit(torch, exact, norm, k)
            rounded = steps.bf16(torch, exact)
            products = (codes.float()[:, None] * weight).numpy()
            self.assertTrue((products == codes.double()[:, None].numpy() * weight.double().numpy()).all())
            # FP32 running sums in column order, reversed, and in 64 lanes that are then added.
            total = np.add.accumulate
            lanes = total(products.reshape(32, n, -1, 64), 2)[:, :, -1]
            correct = {'gemm': codes.float() @ weight.T} | {order: torch.from_numpy(value[..., -1].copy()) for order, value in dict(
                forward=total(products, -1), backward=total(products[..., ::-1], -1), lanes=total(lanes, -1)).items()}
            share = {}
            for order, total in correct.items():
                value = (total*factor.float()).bfloat16()
                share[order] = int(steps.differs(torch, value, rounded).sum())
                with self.subTest(k=k, cancel=cancel, order=order):
                    self.assertLessEqual(share[order], permitted)
                    self.assertFalse(steps.refused(torch, value, (exact, bound)).any())
            for control, value in wrong.items():
                share[control] = int(steps.differs(torch, value, rounded).sum())
                with self.subTest(k=k, cancel=cancel, control=control):
                    # Known limit: this defect is not separated when nearly every result cancels.
                    if not cancel or control != 'accumulator-bf16':
                        self.assertGreater(share[control], permitted)


if __name__ == '__main__':
    unittest.main()
