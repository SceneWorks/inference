"""INT4 W4A16 step rule: its bound, its controls and the parts it takes from the locked W4A8 rule."""
import base64
import contextlib
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import scripts.ci
from scripts.ci import glimmer_adapter_reference_formats as adapters, glimmer_native, glimmer_older_mac_native as older
from scripts.ci import glimmer_mlx_w4a8_steps as mlx, glimmer_quant_native as ctrl, glimmer_quant_reference_formats as formats
from scripts.ci import glimmer_w4a16_steps as w4a16, glimmer_w4a8_steps as locked
from scripts.tests import test_glimmer_w4a8_steps as cuda

rule = w4a16.rule
GENERATION = [f'glimmer-quant-native-mlx-nax-{route}packed-resident-v1' for route in ('', 'cv-validation-', 'applegpu_g16s-')]


def request(mode='w4a16-bf16kv', policy=mlx.W4A16_POLICIES[0], **change):
    return dict(cuda.request(mode), backend='mlx', policy=policy) | change


def evidence(q4):
    return dict(files=dict.fromkeys(rule.sizes(q4), 'e'*64),
                samples={f'long.{layer}.{key}': base64.b64encode(bytes(size)).decode()
                         for layer in locked.LAYERS for key, size in rule.sample_sizes().items()})


def report(cases, q4):
    spans = [f'{name}.{layer}.{a}-{b}' for name in locked.frozen() for layer in locked.layers(name) for a, b in locked.spans_of(name, layer)]
    return dict(schema='glimmer-mlx-w4a16-steps-v1', accepted=True, rule='glimmer-w4a16-steps-v1', plan_sha256='d'*64,
                mode='w4a16-q4kv' if q4 else 'w4a16-bf16kv', torch=mlx.TORCH, device='cpu', refused=dict(count=0, first=[]),
                method_failures=[], worst={}, attention_forms=dict.fromkeys(spans, {}), cases=cases,
                rows=dict.fromkeys(locked.row_names(), 'c'*64), **evidence(q4))


def passing(q4):
    """A clean report: no refused value, and every control refused."""
    cases = w4a16.expected_counts(q4)
    for blocks in cases.values():
        for block in blocks.values():
            for groups in block['spans'].values():
                for group in ('native', 'reference', 'controls'):
                    groups[group] = {step: [int(group == 'controls'), n] for step, n in groups[group].items()}
                if 'rounding' in groups:
                    groups['rounding'] = {step: dict(values=n, permitted=100, expected=1., native=0, reference=0,
                                                     controls=dict.fromkeys(w4a16.ROUNDING_CONTROLS, 101))
                                          for step, n in groups['rounding'].items()}
            if 'pack' in block:
                block['pack'] = {step: [0, n] for step, n in block['pack'].items()}
    return cases


class Protocol(unittest.TestCase):
    def test_the_rule_is_the_documented_version(self):
        # A change after a run needs a recorded reason in quant_native.md and a new run.
        self.assertEqual(hashlib.sha256((ctrl.ROOT / w4a16.SCRIPT).read_bytes()).hexdigest(),
                         'a1d0570d75bc65a3115e3826edfcb240e4560acc3f2234a00c6ef03650d08a72')

    def test_only_the_named_parts_differ_from_the_locked_file(self):
        self.assertEqual(rule.__file__, locked.__file__)
        self.assertIsNot(rule, locked)
        for name, value in vars(locked).items():
            other = vars(rule)[name]
            if name in w4a16.REPLACED:
                self.assertIs(other, getattr(w4a16, name))
                self.assertIsNot(value, other)
            elif callable(value) and getattr(value, '__module__', None) == locked.__name__:
                self.assertEqual(value.__code__, other.__code__, name)
            elif not name.startswith('__') and not callable(value):
                self.assertEqual(value, other, name)

    def test_the_capture_has_no_activation_codes_or_scales(self):
        for q4 in (False, True):
            files, old = rule.sizes(q4), locked.sizes(q4)
            removed = set(old) - set(files)
            layers = sum(len(locked.layers(name)) for name in locked.SPANS)
            self.assertEqual(len(removed), 2*8*layers + 2*len(locked.SPANS))
            self.assertTrue(all(name.endswith(('.codes', '.scale')) for name in removed))
            self.assertEqual({name: old[name] for name in files}, files)
            self.assertEqual(sum(files.values()), 748_817_856 if q4 else 734_821_376)
        self.assertEqual(set(rule.sample_sizes()), set(locked.SAMPLES) - {'k.codes', 'k.scale'})

    def test_every_control_is_required_where_it_applies(self):
        for q4 in (False, True):
            clean = passing(q4)
            self.assertEqual(rule.failures(clean, q4), [])
            for name, blocks in clean.items():
                for layer, block in blocks.items():
                    for span, groups in block['spans'].items():
                        if not layer.isdigit():
                            continue
                        wanted = {'gate-silu.o_in'}
                        if locked.layer_global(int(layer)):
                            wanted.add('kv-unquantized.attention' if q4 else 'kv-quantized.attention')
                        else:
                            wanted |= {'rope-bf16.q_rope', 'rope-bf16.k_rope'}
                        self.assertEqual(set(groups['controls']), wanted, (name, layer, span))
            for control in ('gate-silu.o_in', 'kv-unquantized.attention' if q4 else 'kv-quantized.attention'):
                broken = deepcopy(clean)
                broken['long']['51']['spans']['17135-17167']['controls'][control][0] = 0
                self.assertEqual(len(rule.failures(broken, q4)), 1)
                del broken['long']['51']['spans']['17135-17167']['controls'][control]
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    rule.failures(broken, q4)
            # One refused value refuses the source, and so does an accepted rounding control.
            broken = deepcopy(clean)
            broken['tool']['37']['spans']['697-729']['native']['down'][0] = 1
            self.assertEqual(len(rule.failures(broken, q4)), 1)
            for control in w4a16.ROUNDING_CONTROLS:
                for place in (('short', '20', '153-161', 'down'), ('long', 'head', 'predictors', 'head')):
                    broken = deepcopy(clean)
                    broken[place[0]][place[1]]['spans'][place[2]]['rounding'][place[3]]['controls'][control] = 100
                    self.assertEqual(len(rule.failures(broken, q4)), 1)
            with self.assertRaises(ValueError):
                rule.failures(cuda.passing(q4), q4)

    def test_the_scratch_of_another_mode_or_with_codes_is_refused(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(w4a16, 'sizes', return_value={'short.0.q': 2}):
            root = Path(root)
            (root / 'steps').mkdir()
            (root / 'steps/short.0.q').write_bytes(b'xy')

            def native(mode):
                (root / 'native.json').write_text(json.dumps(dict(request=dict(mode=mode), runtime={})), encoding='utf-8')
            for mode in w4a16.MODES:
                native(mode)
                rule.verify_scratch(root)
            for mode in ('w4a8-bf16kv', 'w4a8-q4kv'):
                native(mode)
                with self.assertRaisesRegex(ValueError, 'wrong W4A16 step capture'):
                    rule.verify_scratch(root)
            native('w4a16-q4kv')
            (root / 'steps/short.0.q.codes').write_bytes(b'xy')
            with self.assertRaisesRegex(ValueError, 'incomplete or unexpected'):
                rule.verify_scratch(root)
            (root / 'steps/short.0.q.codes').unlink()
            (root / 'steps/short.0.q').write_bytes(b'xyz')
            with self.assertRaisesRegex(ValueError, 'wrong-sized'):
                rule.verify_scratch(root)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "numpy", "safetensors")), "needs PyTorch")
    def test_synthetic_arithmetic_in_its_own_process(self):
        result = subprocess.run([sys.executable, '-m', 'unittest', 'scripts.tests.test_glimmer_w4a16_steps.Synthetic'], cwd=ctrl.ROOT,
                                env=os.environ | {cuda.SYNTHETIC: '1'}, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        self.assertNotIn('skipped', result.stderr)


class Route(unittest.TestCase):
    def test_both_modes_take_the_step_policies_and_nothing_else_does(self):
        self.assertEqual(mlx.W4A16_POLICIES, ('glimmer-w4a16-steps-mlx-v1', 'glimmer-w4a16-steps-mlx-applegpu_g16s-v1'))
        for mode, policy in ((mode, policy) for mode in w4a16.MODES for policy in mlx.W4A16_POLICIES):
            value = request(mode, policy)
            proof, limits = ctrl.exact_request(value, cuda.SOURCE)
            twin = dict(value, mode=mode.replace('w4a16', 'w4a8'), policy=mlx.POLICIES[mlx.W4A16_POLICIES.index(policy)])
            # The same test, limits, deadline and runner as the W4A8 step runs.
            self.assertEqual((proof, limits), ctrl.exact_request(twin, cuda.SOURCE))
            self.assertEqual((limits['childFootprintCapBytes'], limits['hostFreeReserveBytes']), (56*1024**3, 8*1024**3))
            self.assertEqual(ctrl.runner_for(value), ctrl.runner_for(twin))
            self.assertLessEqual({'cv-validation', 'nax'}, set(ctrl.runner_for(value)))
            self.assertIs(ctrl.component_controller(value), mlx)
            self.assertEqual(ctrl.acceptance(value), dict(accepted=False, whole_model_limits=dict(
                limits='v1', verdict='replaced', requires='glimmer-w4a16-steps-v1')))
            for patch in (dict(mode='w4a8-bf16kv'), dict(mode='w4a8-q4kv'), dict(backend='candle-cuda'), dict(layer_residency='sequential'),
                          dict(offload_policy='sequential'), dict(build='nvfp4', mode='mixed-bf16kv')):
                with self.subTest(patch=patch), self.assertRaises(ValueError):
                    ctrl.exact_request(dict(value, **patch), cuda.SOURCE)
            with self.assertRaisesRegex(ValueError, 'take v2 limits'):
                ctrl.exact_request(dict(value, limits_reference=value['bf16_reference']), cuda.SOURCE)
            for check in (lambda: ctrl.verify_child(dict(request=value), None, None, None, None, None),
                          lambda: ctrl.verify_directory(None, dict(request=value), None, None, 1, 1)):
                with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                    check()
        self.assertEqual([mlx.app_build.requested(request(policy=policy)) for policy in mlx.W4A16_POLICIES], [None, 'applegpu_g16s'])
        # The workflow sends every policy with an architecture to the controller that sets that Mac's kernels.
        self.assertEqual(['-applegpu_' in policy for policy in mlx.W4A16_POLICIES], [False, True])
        # The native test saves the steps for exactly these policies.
        native = (ctrl.ROOT / 'crates/llm/mlx-llm/src/provider/glimmer_proof/packed.rs').read_text(encoding='utf-8')
        self.assertIn('["glimmer-w4a8-steps-mlx-", "glimmer-w4a16-steps-mlx-"]', native)

    def test_the_older_mac_controller_runs_the_older_policy_only(self):
        for policy in mlx.W4A16_POLICIES:
            argv = ['x', '--request-env', 'MODEL_PROOF_REQUEST', '--expected-sha', cuda.SOURCE, '--execute']
            with mock.patch.dict(os.environ, dict(MODEL_PROOF_REQUEST=json.dumps(request(policy=policy)))), mock.patch.object(sys, 'argv', argv), \
                    mock.patch.object(ctrl, 'require_caller'), mock.patch.object(ctrl, 'plan', return_value={}), \
                    mock.patch.object(ctrl, 'execute') as execute:
                if policy == mlx.W4A16_POLICIES[0]:
                    with self.assertRaisesRegex(ValueError, 'only the policies of an older Mac'):
                        older.main()
                    continue
                older.main()
                execute.assert_called_once_with({})
                self.assertEqual((os.environ['MLX_METAL_GPU_ARCH'], os.environ['GLIMMER_OLDER_MAC_MODEL']), ('applegpu_g16s',)*2)

    def test_only_mlx_without_an_adapter_leaves_its_v2_limits(self):
        for mode in w4a16.MODES:
            with older.registered():
                for policy in GENERATION:
                    value = request(mode, policy)
                    ctrl.exact_request(value, cuda.SOURCE)
                    self.assertTrue(ctrl.step_checked(value))
                    with self.assertRaisesRegex(ValueError, 'the W4A16 step check replaces .* takes no v2 limits'):
                        ctrl.exact_request(dict(value, limits_reference=value['bf16_reference']), cuda.SOURCE)
            limited = request(mode, 'glimmer-quant-native-gpu0-v1', backend='candle-cuda')
            limited['limits_reference'] = limited['bf16_reference']
            ctrl.exact_request(limited, cuda.SOURCE)
            self.assertFalse(ctrl.step_checked(limited))
            self.assertEqual(ctrl.acceptance(limited), dict(accepted=True))
            for origin, backend, expected in ((None, 'mlx', True), (None, 'candle-cuda', False), (adapters.ORIGINS['int4'], 'mlx', False),
                                              (adapters.ORIGINS['int4'], 'candle-cuda', False)):
                self.assertIs(glimmer_native.step_checked(dict(backend=backend, build='int4', mode=mode, adapter_origin=origin)), expected)

    def test_the_plan_binds_the_rule_only_for_w4a16(self):
        manifest = json.loads((ctrl.ROOT / ctrl.oracle.MODEL_FILES).read_bytes())
        with mock.patch.object(ctrl, 'verify_reference_ancestry', side_effect=lambda req, _: ({}, formats.pinned_model(req['build'], manifest))):
            files = [set(ctrl.plan_for_source(value, dict(revision=cuda.SOURCE, tree='d'*40))['native_files']) for value in (
                request(), dict(cuda.request('w4a8-bf16kv'), backend='mlx', policy=mlx.POLICIES[0]))]
        self.assertEqual(files[0] - files[1], {w4a16.SCRIPT})
        self.assertFalse(files[1] - files[0])
        self.assertLessEqual({locked.components.SCRIPT, 'scripts/ci/glimmer_w4a8_steps.py', mlx.SCRIPT}, files[0])


class Report(unittest.TestCase):
    def verify(self, document, q4, scratch=None):
        with mock.patch.object(rule, 'evidence', return_value=evidence(q4)), \
                mock.patch.object(locked, 'verify_binding', return_value=dict.fromkeys(locked.row_names(), 'c'*64)):
            mlx.verify_report(dict(request=request('w4a16-q4kv' if q4 else 'w4a16-bf16kv')), document, 'd'*64, None, scratch)

    def test_a_report_counts_only_if_its_own_rule_refused_nothing(self):
        for q4 in (False, True):
            clean = report(passing(q4), q4)
            self.verify(clean, q4)
            self.verify(clean, q4, Path('scratch'))
            for field, value in (('accepted', False), ('accepted', 1), ('schema', mlx.SCHEMA), ('rule', locked.SCHEMA), ('device', 'mps'),
                                 ('mode', 'w4a8-q4kv'), ('refused', dict(count=1, first=['x'])), ('method_failures', ['x']), ('rows', {}),
                                 ('files', dict.fromkeys(locked.sizes(q4), 'e'*64)), ('samples', {}), ('attention_forms', {})):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    self.verify(dict(clean, **{field: value}), q4)
            with self.assertRaisesRegex(ValueError, 'another capture'):
                self.verify(dict(clean, files=dict.fromkeys(clean['files'], 'b'*64)), q4, Path('scratch'))
            kv = 'kv-unquantized.attention' if q4 else 'kv-quantized.attention'
            for layer, group, step, value in (('37', 'native', 'attention', 1), ('37', 'reference', 'o', 1), ('37', 'controls', 'gate-silu.o_in', 0),
                                              ('37', 'controls', 'rope-bf16.q_rope', 0), ('51', 'controls', kv, 0)):
                cases = passing(q4)
                cases['tool'][layer]['spans']['697-729'][group][step][0] = value
                with self.subTest(step=step), self.assertRaisesRegex(ValueError, 'the W4A16 step check failed: ' + group):
                    self.verify(report(cases, q4), q4)
            with self.assertRaises(ValueError):
                self.verify(report(cuda.passing(q4), q4), q4)

    def test_a_refused_value_prints_the_whole_report_and_fails_the_run(self):
        text = json.loads((formats.DATA / 'geometry.json').read_bytes())['publisher']['int4']['config']
        fake = SimpleNamespace(torch=SimpleNamespace(
            __version__=mlx.TORCH, bfloat16=None, device=str, use_deterministic_algorithms=lambda _: None,
            inference_mode=contextlib.nullcontext), QuantReference=lambda *_: None, checkpoint=lambda *_: (text, {}, {}, None, None))
        modules = {'scripts.ci.glimmer_quant_reference_model': fake, 'scripts.ci.glimmer_reference_model': SimpleNamespace()}
        for refuse in (False, True):
            cases, log = passing(False), io.StringIO()
            cases['tool']['37']['spans']['697-729']['native']['down'][0] = int(refuse)
            with mock.patch.dict(sys.modules, modules), contextlib.redirect_stdout(log), \
                    mock.patch.object(scripts.ci, 'glimmer_quant_reference_model', fake, create=True), \
                    mock.patch.object(scripts.ci, 'glimmer_reference_model', SimpleNamespace(), create=True), \
                    mock.patch.object(locked, 'verify_binding', return_value=dict.fromkeys(locked.row_names(), 'c'*64)), \
                    mock.patch.object(rule, 'evidence', return_value=evidence(False)), \
                    mock.patch.object(rule, 'check_ends', side_effect=[{key: case[key] for key in ('embedding', 'head')} for case in cases.values()]), \
                    mock.patch.object(mlx, 'refused_ends', return_value={}), \
                    mock.patch.object(mlx, 'examine', side_effect=lambda q, ref, folder, case, layer, q4: (
                        cases[case['name']][str(layer)],
                        {f"{case['name']}.{layer}.{a}-{b}": {} for a, b in locked.spans_of(case['name'], layer)}, {})):
                def run():
                    return mlx.comparison(dict(request=request(), model={}), 'd'*64, None, Path('scratch'))
                if not refuse:
                    self.assertEqual(run(), report(cases, False))
                    continue
                with self.assertRaisesRegex(ValueError, 'the W4A16 step check failed 1 times: native'):
                    run()
            printed = json.loads(log.getvalue().splitlines()[-1])
            self.assertEqual((printed['accepted'], printed['refused']['count']), (False, 1))

    def test_a_published_receipt_binds_its_run_mode_and_verdict(self):
        model = formats.pinned_model('int4', json.loads((ctrl.ROOT / ctrl.oracle.MODEL_FILES).read_bytes()))
        for policy, q4 in ((policy, q4) for policy in mlx.W4A16_POLICIES for q4 in (False, True)):
            value = request('w4a16-q4kv' if q4 else 'w4a16-bf16kv', policy)
            proof, limits = ctrl.exact_request(value, cuda.SOURCE)
            plan = dict(request=value, proof=proof, policy=limits, source=dict(revision=cuda.SOURCE, tree='d'*40), model=model,
                        staged_model=ctrl.snapshots.staged_model('int4'))
            sha = hashlib.sha256(ctrl.canonical(plan)).hexdigest()
            bindings = dict(quant_reference_receipt_sha256='1'*64, bf16_reference_receipt_sha256='2'*64)
            architecture, chip = mlx.app_build.requested(value), 'Apple M5 Max'
            imitated = [] if architecture else [mlx.app_build.expected(chip, name) for name in mlx.app_build.IMITATED]
            receipt = dict(
                schema='glimmer-mlx-w4a16-steps-v1', accepted=False, source=plan['source'], request=value, run_id=7, run_attempt=1,
                plan_sha256=sha, **bindings, compiled=dict(executable='t', features=proof['cargo_features']), executable_sha256='3'*64,
                discovery={}, supervision={}, body_argv=['t', proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1'],
                input_assessment={}, execution=dict(actual_devices=['mlx-metal'], body_completed=1, parent_completed=None, successful_libtest_summaries=1),
                independent_supervision={}, independent_argv=['python', '-I', '/src/' + mlx.SCRIPT, 'plan', '/m', 'quant', 'rows', 'out'],
                runtime={}, build_preparation=dict(mlx.app_build.PREPARED), whole_model_misses=[],
                app_build=dict(app=mlx.app_build.expected(chip, architecture), older_mac=imitated),
                comparison=dict(report(passing(q4), q4), plan_sha256=sha))
            with mock.patch.multiple(ctrl, verify_identity=mock.DEFAULT, verify_process=mock.DEFAULT, verify_supervision=mock.DEFAULT,
                                     verify_loaded_shards=mock.DEFAULT):
                ctrl.verify_step_receipt(plan, receipt, 7, 1, bindings)
                other = mlx.app_build.expected(chip, None if architecture else 'applegpu_g16s')
                for change, message in ((dict(schema=mlx.SCHEMA), 'the W4A16 step receipt belongs to another source'), (dict(accepted=True), 'another source'),
                                        (dict(comparison=dict(receipt['comparison'], accepted=False)), 'the W4A16 step check refused this source'),
                                        (dict(app_build=dict(app=other, older_mac=imitated)), "app's build")):
                    with self.subTest(policy=policy, message=message), self.assertRaisesRegex(ValueError, message):
                        ctrl.verify_step_receipt(plan, receipt | change, 7, 1, bindings)


# One name only, so that unittest does not also collect the tests of the parent class.
class Synthetic(cuda.Synthetic if cuda.SYNTHETIC in os.environ else unittest.TestCase):
    """Random operands of the W4A8 tests, multiplied without activation codes."""

    MODE = 'w4a16-q4kv'

    @classmethod
    def setUpClass(cls):
        if cuda.SYNTHETIC not in os.environ:
            raise unittest.SkipTest('runs in the child process of Protocol')
        super().setUpClass()

    def reference(self, layer):
        ref, other = super().reference(layer), super().reference((layer+1) % 52)
        ref.mode = self.MODE
        ref.weights.update({name: value for name, value in other.weights.items() if name not in ref.weights})
        ref.dense.update(other.dense)
        return ref

    def capture(self, ref, layer, start, rows=32, q4=False):
        return w4a16.without_codes(super().capture(ref, layer, start, rows, q4))

    def ends(self, vocabulary=2048):
        ref, x = super().ends(vocabulary)
        ref.mode, multiplier = self.MODE, ref.text['output_multiplier']
        x['logits'] = 20. * (ref.linear(x['norm'], 'lm_head').float() * multiplier / 20.).tanh()
        return ref, dict(tap=x['tap'], norm=x['norm'], logits=x['logits'])

    def check(self, ref, x, layer, start, rows=32):
        with self.torch.inference_mode():
            result = rule.check_layer(self.q, ref, x, layer, ((start, start+rows),))
        return result['spans'][f'{start}-{start+rows}'], result.get('pack', {})

    def clean(self, span, pack=()):
        self.assertEqual(self.wrong(span['native'] | span['reference'] | dict(pack)), set())
        self.assertEqual(self.wrong(span.get('controls', {})), set(span.get('controls', {})))
        for name, row in span['rounding'].items():
            self.assertLessEqual(max(row['native'], row['reference']), row['permitted'], name)
            self.assertEqual(set(row['controls']), set(w4a16.ROUNDING_CONTROLS))
            self.assertGreater(min(row['controls'].values()), row['permitted'], (name, row))

    def test_correct_steps_pass_and_every_control_is_refused_at_covered_positions(self):
        for layer, start, rows, q4 in ((0, 0, 32, False), (0, 2032, 32, True), (49, 17135, 32, True), (3, 0, 32, True), (3, 0, 32, False),
                                       (3, 2335, 32, False), (51, 17135, 32, True), (51, 17135, 32, False),
                                       (20, 153, 8, False), (23, 153, 8, True), (23, 153, 8, False)):
            with self.subTest(layer=layer, start=start, q4=q4):
                ref = self.reference(layer)
                x = self.capture(ref, layer, start, rows, q4=q4 and locked.layer_global(layer))
                span, pack = self.check(ref, x, layer, start, rows)
                self.clean(span, pack)
                self.assertEqual({name.split('.')[0] for name in span['controls']}, {'gate-silu', *(
                    ['kv-unquantized' if q4 else 'kv-quantized'] if locked.layer_global(layer) else ['rope-bf16'])})
                self.assertFalse([name for name in span['native'] if '.' in name])

    def test_a_defect_in_the_native_step_fails_that_step(self):
        torch, q = self.torch, self.q
        for q4 in (False, True):
            ref, start = self.reference(3), 129
            x = self.capture(ref, 3, start, q4=q4)
            # The W4A8 path, the next layer's weights and BF16 partial sums, in place of the native output.
            wrong = {}
            for key, (module, before) in locked.components.PROJECTIONS.items():
                name = f'model.language_model.layers.3.{module}'
                _, _, controls = w4a16.projection(torch, q, ref, name, x[before])
                ref.mode = 'w4a8-q4kv'
                self.assertTrue(torch.equal(controls['activation-int8'], ref.linear(x[before], name)))
                ref.mode = self.MODE
                other = w4a16.neighbour(name)
                self.assertEqual(other, f'model.language_model.layers.4.{module}')
                self.assertTrue(torch.equal(controls['weights-swapped'], ref.linear(x[before], other)))
                wrong[key] = controls
            for control in w4a16.ROUNDING_CONTROLS:
                for key in locked.INPUT:
                    row = self.check(ref, {**x, key: wrong[key][control]}, 3, start)[0]['rounding'][key] if key in ('q', 'o', 'down') else None
                    if row:
                        self.assertEqual(row['native'], row['controls'][control])
                        self.assertGreater(row['native'], row['permitted'], (control, key))
            # Q4 KV omitted where it is due, and applied where it is not.
            history = [x[key].reshape(-1, 2, 128) for key in locked.HISTORY]
            keys = history if q4 else list(map(q.fractional_cache, history))
            attention = locked.sealed_attention(q, ref, x, 3, start, *keys)
            self.assertIn('attention', self.wrong(self.check(ref, {**x, 'attention': attention}, 3, start)[0]['native']))
            gated = {**x, 'o_in': x['attention'] * q.F.silu(x['gate'])}
            self.assertIn('o_in', self.wrong(self.check(ref, gated, 3, start)[0]['native']))

    def test_the_head_multiplies_the_final_norm_and_each_defect_fails(self):
        torch, q = self.torch, self.q
        ref, x = self.ends()
        with torch.inference_mode(), mock.patch.object(rule, 'VOCABULARY', 2048):
            result = rule.check_head(q, ref, x)
            self.clean(result)
            self.assertEqual(set(result['native']), {'norm', 'head', 'logits'})
            self.assertEqual(set(result['controls']), {'norm-scaled.norm', 'multiplier-bf16.logits'})
            limit = result['rounding']['head']['permitted']
            for name, value in w4a16.projection(torch, q, ref, 'lm_head', x['norm'])[2].items():
                logits = 20. * (value.float() * ref.text['output_multiplier'] / 20.).tanh()
                self.assertGreater(rule.check_head(q, ref, x | dict(logits=logits))['rounding']['head']['native'], limit, name)
            self.assertEqual(w4a16.neighbour('lm_head'), 'model.language_model.embed_tokens')

    def test_the_report_names_the_worst_value_of_a_refused_projection_and_head(self):
        torch, start, k = self.torch, 129, self.HIDDEN
        ref = self.reference(3)
        x = self.capture(ref, 3, start)
        value = x['down'].clone()
        column = int(value[7].abs().argmax())
        value[7, column] *= 1.5
        case = dict(name='short', input_ids=[0]*156, forced_ids=[0]*5)
        with torch.inference_mode(), mock.patch.object(locked, 'spans_of', return_value=((start, start+32),)), \
                mock.patch.object(rule, 'load', return_value={**x, 'down': value}):
            detail = mlx.examine(self.q, ref, None, case, 3, False)[2]
        found = detail['short.3.129-161.down']
        self.assertEqual((found[:2], found[2]), ([7, column], value[7, column].item()))
        self.assertGreater(found[-1], 1)
        ref, x = self.ends()
        logits = x['logits'].clone()
        logits[4, 9] += .5
        with tempfile.TemporaryDirectory() as root, torch.inference_mode():
            folder = Path(root, 'steps')
            folder.mkdir()
            for path, tensor in ((folder / 'short.head.norm', x['norm']), (folder / 'short.51.tap', x['tap']),
                                 (Path(root, 'short.logits.native.f32le'), logits)):
                path.write_bytes(tensor.contiguous().view(torch.uint8).numpy().tobytes())
            with mock.patch.object(locked, 'VOCABULARY', 2048), mock.patch.dict(locked.WIDTHS, tap=k), mock.patch.dict(rule.HEAD, norm=k):
                detail = mlx.refused_ends(self.q, ref, folder, case, dict(norm=[0, 1], head=[1, 1], logits=[1, 1]))
        self.assertEqual(detail['short.head.head'][:2], [4, 9])

    def test_captured_files_load_without_codes(self):
        torch, wide = self.torch, dict(mlp_gate=self.MLP, up=self.MLP, down_in=self.MLP)
        widths = {key: wide.get(key, self.HIDDEN if width == 6656 else width) for key, width in locked.WIDTHS.items()}
        for layer, q4 in ((3, True), (3, False), (0, True)):
            packed = q4 and locked.layer_global(layer)
            x = self.capture(self.reference(layer), layer, 129, q4=packed)
            with tempfile.TemporaryDirectory() as root, mock.patch.dict(locked.WIDTHS, widths):
                for key, value in x.items():
                    Path(root, f'short.{layer}.{key}').write_bytes(value.contiguous().view(torch.uint8).numpy().tobytes())
                loaded = rule.load(self.q, Path(root), 'short', layer, q4)
            self.assertEqual(set(loaded), set(x))
            self.assertEqual('kv_codes' in loaded, packed)
            for key, value in x.items():
                self.assertTrue(torch.equal(loaded[key].reshape(value.shape), value), key)

    def test_the_projection_bound_holds_for_every_order_and_separates_defects_at_every_width(self):
        import numpy as np
        torch, q = self.torch, self.q
        for k in (4096, 6656, 19968):
            n, name = 256, 'model.language_model.layers.0.p'
            ref = self.q.QuantReference(dict(text_config={}, vision_config={}), {}, torch.bfloat16, 'int4', self.MODE, {})
            for matrix in (name, w4a16.neighbour(name)):
                ref.weights.update({
                    matrix + '.weight_packed': torch.randint(0, 256, (n, k//2), generator=self.random).byte(),
                    matrix + '.weight_scale': (torch.rand(n, k//256, generator=self.random)*.004 + .001).half(),
                    matrix + '.weight_offset': (torch.rand(n, k//256, generator=self.random) - 8).half()})
            ref.dense = {matrix + '.weight': ('BF16', (n, k)) for matrix in (name, w4a16.neighbour(name))}
            x = self.normal(32, k)
            weight = ref.matrix(name, slice(0, n))
            (exact, bound), norm, wrong = w4a16.projection(torch, q, ref, name, x)
            permitted, _ = locked.rounding_limit(torch, exact, norm, k)
            rounded = locked.bf16(torch, exact)
            products = (x.float()[:, None] * weight).numpy()
            # Each product of two BF16 values is exact in FP32, so only the additions round.
            self.assertTrue((products == x.double()[:, None].numpy() * weight.double().numpy()).all())
            total = np.add.accumulate
            lanes = total(products.reshape(32, n, -1, 32), 2)[:, :, -1]
            halves = products[..., :k//2].sum(-1) + products[..., k//2:].sum(-1)
            for order, value in dict(gemm=(x.float() @ weight.T).numpy(), forward=total(products, -1)[..., -1],
                                     backward=total(products[..., ::-1], -1)[..., -1], lanes=total(lanes, -1)[..., -1], halves=halves).items():
                value = torch.from_numpy(np.ascontiguousarray(value))
                with self.subTest(k=k, order=order):
                    self.assertTrue(((value.double() - exact).abs() <= bound).all())
                    self.assertFalse(locked.refused(torch, value.bfloat16(), (exact, bound)).any())
                    self.assertLessEqual(int(locked.differs(torch, value.bfloat16(), rounded).sum()), permitted)
            for control, value in wrong.items():
                with self.subTest(k=k, control=control):
                    self.assertGreater(int(locked.differs(torch, value, rounded).sum()), permitted)


if cuda.SYNTHETIC in os.environ:
    for _name in [name for name in dir(cuda.Synthetic) if name.startswith('test_') and name not in vars(Synthetic)]:
        setattr(Synthetic, _name, None)

if __name__ == '__main__':
    unittest.main()
