"""MLX W4A8 step check: route, capture, report, published receipt and offline arithmetic."""
import base64
import contextlib
from copy import deepcopy
import hashlib
import inspect
import io
import json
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

import yaml

import scripts.ci
from scripts.ci import glimmer_quant_reference_formats as formats
from scripts.ci import glimmer_mlx_w4a8_steps as mlx, glimmer_quant_native as ctrl, glimmer_w4a8_steps as steps
from scripts.ci import glimmer_older_mac_native as older
from scripts.tests import test_glimmer_w4a8_steps as cuda

CAPTURE = 'crates/llm/mlx-llm/src/models/llama/glimmer_components/steps.rs'


def request(mode='w4a8-bf16kv', policy=mlx.POLICIES[0]):
    return dict(cuda.request(mode), backend='mlx', policy=policy)


def report(cases, q4=False):
    spans = [f'{name}.{layer}.{a}-{b}' for name in steps.frozen() for layer in steps.layers(name) for a, b in steps.spans_of(name, layer)]
    return dict(schema=mlx.SCHEMA, accepted=True, rule=steps.SCHEMA, plan_sha256='d'*64,
                mode='w4a8-q4kv' if q4 else 'w4a8-bf16kv', torch=mlx.TORCH, device='cpu',
                refused=dict(count=0, first=[]), method_failures=[], worst={},
                attention_forms=dict.fromkeys(spans, {}), cases=cases, rows=dict.fromkeys(steps.row_names(), 'c'*64), **evidence(q4))


def evidence(q4):
    return dict(files=dict.fromkeys(steps.sizes(q4), 'e'*64),
                samples={f'long.{layer}.{key}': base64.b64encode(bytes(size)).decode()
                         for layer in steps.LAYERS for key, size in steps.sample_sizes().items()})


def verify(document, q4=False, scratch=Path('scratch')):
    plan = dict(request=request('w4a8-q4kv' if q4 else 'w4a8-bf16kv'))
    with mock.patch.object(steps, 'verify_binding', return_value=dict.fromkeys(steps.row_names(), 'c'*64)), \
            mock.patch.object(steps, 'evidence', return_value=evidence(q4)):
        mlx.verify_report(plan, document, 'd'*64, None, scratch)


class Protocol(unittest.TestCase):
    def test_exact_request_selects_the_step_check_and_can_never_qualify_alone(self):
        for mode, chosen in ((mode, policy) for mode in ('w4a8-bf16kv', 'w4a8-q4kv') for policy in mlx.POLICIES):
            value = request(mode, chosen)
            proof, policy = ctrl.exact_request(value, cuda.SOURCE)
            self.assertEqual((proof['package'], policy), ('mlx-llm', ctrl.MLX_PACKED_POLICY))
            self.assertIs(ctrl.component_controller(value), mlx)
            # The registered build is the app's. The label keeps the run on a Mac with the M5 kernels.
            self.assertEqual({key: proof[key] for key in mlx.app_build.APP}, mlx.app_build.APP)
            self.assertLessEqual({'cv-validation', 'nax'}, set(ctrl.runner_for(value)))
            self.assertNotIn('nax', ctrl.runner_for(dict(value, policy='glimmer-quant-native-mlx-nax-cv-validation-packed-resident-v1')))
            self.assertTrue(ctrl.step_checked(value))
            self.assertEqual(ctrl.acceptance(value), dict(accepted=False, whole_model_limits=ctrl.WHOLE_MODEL))
            self.assertEqual(ctrl.WHOLE_MODEL['requires'], steps.SCHEMA)
            for check in (lambda: ctrl.verify_child(dict(request=value), None, None, None, None, None),
                          lambda: ctrl.verify_directory(None, dict(request=value), None, None, 1, 1)):
                with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                    check()
            for patch in (dict(backend='candle-cuda'), dict(mode='w4a16-bf16kv'), dict(layer_residency='sequential'),
                          dict(offload_policy='sequential'), dict(build='mlx_q8', mode='native-bf16kv'),
                          dict(materialization=ctrl.local_int4.POLICY)):
                with self.subTest(patch=patch), self.assertRaises(ValueError):
                    ctrl.exact_request(dict(value, **patch), cuda.SOURCE)
            mlx.validate_request(value)
            for patch in (dict(policy='other'), dict(backend='candle-cuda'), dict(build='nvfp4'), dict(mode='w4a16-bf16kv'),
                          dict(layer_residency='sequential'), dict(offload_policy='sequential')):
                with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, 'exact resident INT4 W4A8'):
                    mlx.validate_request(dict(value, **patch))
        self.assertEqual([mlx.app_build.requested(request(policy=policy)) for policy in mlx.POLICIES], [None, 'applegpu_g16s'])
        # The workflow sends every policy with an architecture to the controller that sets that Mac's kernels.
        self.assertEqual(['-applegpu_' in policy for policy in mlx.POLICIES], [False, True])
        for policy in mlx.POLICIES:
            environment = dict(MODEL_PROOF_REQUEST=json.dumps(request(policy=policy)))
            argv = ['x', '--request-env', 'MODEL_PROOF_REQUEST', '--expected-sha', cuda.SOURCE, '--execute']
            with mock.patch.dict(os.environ, environment), mock.patch.object(sys, 'argv', argv), \
                    mock.patch.object(ctrl, 'require_caller'), mock.patch.object(ctrl, 'plan', return_value={}), \
                    mock.patch.object(ctrl, 'execute') as execute:
                if policy == mlx.POLICIES[0]:
                    with self.assertRaisesRegex(ValueError, 'only the policies of an older Mac'):
                        older.main()
                    execute.assert_not_called()
                else:
                    older.main()
                    execute.assert_called_once_with({})
                    self.assertEqual((os.environ['MLX_METAL_GPU_ARCH'], os.environ['GLIMMER_OLDER_MAC_MODEL']), ('applegpu_g16s',)*2)
        # The report is verified against the capture, which only this call receives.
        calls = re.search(r'if controller in \(([^()]*(?:\(\))?[^()]*)\):\n\s+controller\.verify_report\(document, comparison, plan_sha, quant_root, child\)',
                          inspect.getsource(ctrl.execute))
        self.assertIn('mlx_steps', calls[1])
        # The diagnostic records its build and its v1 misses, and keeps its rows.
        kept, = re.findall(r'if controller is mlx_steps:\n(.*?)\n            verify_snapshot\(\)', inspect.getsource(ctrl.execute), re.S)
        for text in ('build_preparation=preparation', 'app_build=app_build.verify(proof, preparation, text, app_build.requested(request))', 'whole_model_misses=limit_misses(document, child, quant_root, bf16_root, None)',
                     'mlx_steps.keep_rows(child, out)'):
            self.assertIn(text, kept)

    def test_native_capture_uses_the_cases_spans_and_layers_of_the_locked_rule(self):
        def table(path):
            text = (ctrl.ROOT / path).read_text(encoding='utf-8')
            return re.findall(r'\(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*&\[(.*?)\],?\s*\)', text, re.S), re.findall(
                r'^const (?:LAYERS|EVERY_LAYER).*;$', text, re.M)
        rows, constants = table(CAPTURE)
        self.assertEqual((len(rows), len(constants)), (len(steps.SPANS), 2))
        self.assertEqual([[re.sub(r'\s', '', part) for part in row] for row in rows],
                         [[re.sub(r'\s', '', part) for part in row] for row in table(cuda.CAPTURE)[0]])
        self.assertEqual(constants, table(cuda.CAPTURE)[1])
        for path in mlx.SOURCES:
            self.assertTrue((ctrl.ROOT / path).is_file(), path)
        self.assertIn(CAPTURE, mlx.SOURCES)

    def test_a_report_counts_only_if_the_locked_rule_refused_nothing(self):
        for q4 in (False, True):
            clean = report(cuda.passing(q4), q4)
            verify(clean, q4)
            verify(clean, q4, None)
            for field, value in (('accepted', False), ('accepted', 1), ('schema', 'glimmer-mlx-w4a8-steps-v1'), ('rule', 'other'),
                                 ('torch', '2.11.0+cu130'), ('device', 'mps'), ('plan_sha256', 'e'*64), ('refused', dict(count=1, first=['x'])),
                                 ('method_failures', ['x']), ('worst', dict(x=[])), ('rows', {}), ('files', {}), ('samples', {}),
                                 ('attention_forms', {}), ('extra', 1)):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    verify(dict(clean, **{field: value}), q4, None)
            for field in ('rows', 'files'):
                with self.assertRaisesRegex(ValueError, 'report evidence'):
                    verify(dict(clean, **{field: dict.fromkeys(clean[field], 'x')}), q4, None)
            # A complete report of another capture passes only where the capture is gone.
            for field in ('rows', 'files'):
                other = dict(clean, **{field: dict.fromkeys(clean[field], 'b'*64)})
                verify(other, q4, None)
                with self.assertRaisesRegex(ValueError, 'another capture'):
                    verify(other, q4)
            for group, step, value in (('native', 'attention', 3), ('controls', 'codes-truncated.q', 0), ('reference', 'attention', 1)):
                cases = deepcopy(cuda.passing(q4))
                cases['tool']['37']['spans']['697-729'][group][step][0] = value
                with self.subTest(group=group), self.assertRaisesRegex(ValueError, 'step check failed: ' + group):
                    verify(report(cases, q4), q4)

    def test_a_refused_value_prints_the_whole_report_and_fails_the_run(self):
        text = json.loads((formats.DATA / 'geometry.json').read_bytes())['publisher']['int4']['config']
        fake = SimpleNamespace(torch=SimpleNamespace(
            __version__=mlx.TORCH, bfloat16=None, device=str, use_deterministic_algorithms=lambda _: None,
            inference_mode=contextlib.nullcontext), QuantReference=lambda *_: None, checkpoint=lambda *_: (text, {}, {}, None, None))
        modules = {'scripts.ci.glimmer_quant_reference_model': fake, 'scripts.ci.glimmer_reference_model': SimpleNamespace()}
        for group, step, value in ((None, None, None), ('native', 'attention', 1), ('controls', 'codes-truncated.q', 0)):
            cases, clean = deepcopy(cuda.passing(False)), report({})
            if group is not None:
                cases['tool']['37']['spans']['697-729'][group][step][0] = value
            log = io.StringIO()
            with mock.patch.dict(sys.modules, modules), contextlib.redirect_stdout(log), \
                    mock.patch.object(scripts.ci, 'glimmer_quant_reference_model', fake, create=True), \
                    mock.patch.object(scripts.ci, 'glimmer_reference_model', SimpleNamespace(), create=True), \
                    mock.patch.object(steps, 'verify_binding', return_value=clean['rows']), \
                    mock.patch.object(steps, 'evidence', return_value=evidence(False)), \
                    mock.patch.object(steps, 'check_ends', side_effect=[{key: case[key] for key in ('embedding', 'head')} for case in cases.values()]), \
                    mock.patch.object(mlx, 'refused_ends', return_value={}), \
                    mock.patch.object(mlx, 'examine', side_effect=lambda q, ref, folder, case, layer, q4: (
                        cases[case['name']][str(layer)],
                        {f"{case['name']}.{layer}.{a}-{b}": {} for a, b in steps.spans_of(case['name'], layer)}, {})):
                def run():
                    return mlx.comparison(dict(request=request(), model={}), 'd'*64, None, Path('scratch'))
                if group is None:
                    self.assertEqual(run(), report(cases))
                    continue
                with self.assertRaisesRegex(ValueError, 'step check failed 1 times: ' + group):
                    run()
            printed = json.loads(log.getvalue().splitlines()[-1])
            self.assertEqual((printed['accepted'], printed['refused']['count'], len(printed['method_failures'])),
                             (False, int(group == 'native'), int(group == 'controls')))
            self.assertEqual(printed['cases'], json.loads(json.dumps(cases)))

    def test_published_receipt_binds_run_build_kernels_references_and_verdict(self):
        for policy in mlx.POLICIES:
            value = request('w4a8-q4kv', policy)
            proof, limits = ctrl.exact_request(value, cuda.SOURCE)
            model = formats.pinned_model('int4', json.loads((ctrl.ROOT / ctrl.oracle.MODEL_FILES).read_bytes()))
            plan = dict(request=value, proof=proof, policy=limits, source=dict(revision=cuda.SOURCE, tree='d'*40), model=model,
                        staged_model=ctrl.snapshots.staged_model('int4'))
            sha = hashlib.sha256(ctrl.canonical(plan)).hexdigest()
            bindings = dict(quant_reference_receipt_sha256='1'*64, bf16_reference_receipt_sha256='2'*64)
            architecture = mlx.app_build.requested(value)
            chip = 'Apple M5 Max'
            imitated = [] if architecture else [mlx.app_build.expected(chip, name) for name in mlx.app_build.IMITATED]
            receipt = dict(
                schema=mlx.SCHEMA, accepted=False, source=plan['source'], request=value, run_id=7, run_attempt=1, plan_sha256=sha, **bindings,
                compiled=dict(executable='t', features=proof['cargo_features']), executable_sha256='3'*64, discovery={}, supervision={},
                body_argv=['t', proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1'], input_assessment={},
                execution=dict(actual_devices=['mlx-metal'], body_completed=1, parent_completed=None, successful_libtest_summaries=1),
                independent_supervision={}, independent_argv=['python', '-I', '/src/' + mlx.SCRIPT, 'plan', '/m', 'quant', 'rows', 'out'],
                runtime={}, build_preparation=dict(mlx.app_build.PREPARED), whole_model_misses=[],
                app_build=dict(app=mlx.app_build.expected(chip, architecture), older_mac=imitated),
                comparison=dict(report(cuda.passing(True), True), plan_sha256=sha))
            with mock.patch.multiple(ctrl, verify_identity=mock.DEFAULT, verify_process=mock.DEFAULT, verify_supervision=mock.DEFAULT,
                                     verify_loaded_shards=mock.DEFAULT):
                def check(changed, run=7):
                    ctrl.verify_step_receipt(plan, changed, run, 1, bindings)
                check(receipt)
                other = mlx.app_build.expected(chip, None if architecture else 'applegpu_g16s')
                refused = dict(receipt['comparison'], accepted=False)
                missing = {key: item for key, item in receipt.items() if key != 'app_build'}
                script = [*receipt['independent_argv']]
                script[2] = '/src/' + ctrl.components.SCRIPT
                for changed, message in (
                        (receipt | dict(schema=ctrl.components.SCHEMA), 'another source'), (receipt | dict(accepted=True), 'another source'),
                        (missing, 'another source'), (receipt | dict(comparison=refused), 'refused this source'),
                        (receipt | dict(independent_argv=script), 'registered native body'),
                        (receipt | dict(build_preparation=dict(mlx.app_build.PREPARED, build_type='Debug')), "app's MLX"),
                        (receipt | dict(app_build=dict(app=other, older_mac=imitated)), "app's build"),
                        (receipt | dict(app_build=dict(receipt['app_build'], extra=1)), 'another build record')):
                    with self.subTest(policy=policy, message=message), self.assertRaisesRegex(ValueError, message):
                        check(changed)
                with self.assertRaisesRegex(ValueError, 'another source'):
                    check(receipt, 8)
                tampered = deepcopy(receipt)
                tampered['comparison']['cases']['long']['3']['spans']['17135-17167']['native']['attention'][0] = 1
                with self.assertRaisesRegex(ValueError, 'step check failed'):
                    check(tampered)

    def test_an_accepted_control_or_a_refused_reference_is_a_failure_of_the_method(self):
        for group, step, value in (('controls', 'codes-truncated.q', 0), ('reference', 'attention', 1)):
            cases = deepcopy(cuda.passing(False))
            cases['tool']['37']['spans']['697-729'][group][step][0] = value
            self.assertEqual([len(part) for part in mlx.split(steps.failures(cases, False))], [0, 1])
        for key, count in (('reference', 1), ('weight-fp32', -1)):
            cases = deepcopy(cuda.passing(False))
            row = cases['tool']['37']['spans']['697-729']['rounding']['up']
            if key == 'reference':
                row[key] = row['permitted'] + count
            else:
                row['controls'][key] = row['permitted']
            self.assertEqual([len(part) for part in mlx.split(steps.failures(cases, False))], [0, 1])

    def test_rows_of_two_runs_are_compared_and_never_judged(self):
        case = dict(name='short')
        record = dict(model={}, inputs={}, request=dict(backend='mlx', build='int4', mode='w4a8-bf16kv'))
        with tempfile.TemporaryDirectory() as root, mock.patch.object(mlx.artifact, 'cases', return_value=[case]), \
                mock.patch.object(mlx.artifact, 'matrix_shapes', return_value=dict(logits=(2, 4))), \
                mock.patch.object(steps, 'row_names', return_value=['short.logits.native.f32le']):
            def native(name, values, **patch):
                folder = Path(root, name)
                folder.mkdir()
                path = folder / 'short.logits.native.f32le'
                path.write_bytes(struct.pack('<8f', *values))
                value = record | dict(source=dict(revision=name), rows={path.name: dict(sha256=mlx.artifact.file_digest(path))}) | patch
                (folder / 'native.json').write_text(json.dumps(value), encoding='utf-8')
                return folder
            one, two = native('one', range(8)), native('two', (0, 1, 2, 3, 4, 5, 6, 10))
            same = dict(differ=0, max_abs=0, rmse=0)
            expected = dict(sources=['one', 'two'], rows={'short.logits': [same, dict(differ=1, max_abs=3, rmse=1.5)]})
            self.assertEqual(mlx.row_differences(one, two), expected)
            out = Path(root, 'out')
            out.mkdir()
            mlx.keep_rows(two, out)
            self.assertEqual(mlx.row_differences(one, out / mlx.WHOLE_MODEL), expected)
            for index, patch in enumerate((dict(model=1), dict(inputs=1), dict(request=dict(record['request'], mode='w4a8-q4kv')))):
                with self.assertRaisesRegex(ValueError, 'other inputs'):
                    mlx.row_differences(one, native(f'other{index}', range(8), **patch))
            (two / 'short.logits.native.f32le').write_bytes(bytes(32))
            with self.assertRaisesRegex(ValueError, 'differs from its record'):
                mlx.row_differences(one, two)

    def test_workflow_installs_the_locked_cpu_build_for_this_policy_only(self):
        workflow = yaml.safe_load((ctrl.ROOT / ctrl.WORKFLOW).read_text(encoding='utf-8'))
        plan, = [step['run'] for step in workflow['jobs']['plan']['steps'] if step.get('id') == 'plan']
        self.assertIn(f"print('mlx_steps=' + str('{mlx.SCRIPT}' in plan['native_files']).lower(), file=output)", plan)
        # The last name chosen for the artifact.
        self.assertIn("stem = 'glimmer-mlx-w4a8-steps'\nprint('component_stem=' + stem", re.sub(r'\n\s+', '\n', plan))
        self.assertEqual(workflow['jobs']['plan']['outputs']['mlx_steps'], '${{ steps.plan.outputs.mlx_steps }}')
        for name in ('CARGO_PROFILE_RELEASE_STRIP', 'CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_STRIP'):
            self.assertEqual(workflow['env'][name], 'none')
        published, = [step for step in workflow['jobs']['native']['steps'] if step.get('with', {}).get('path', '').endswith('/' + mlx.WHOLE_MODEL)]
        self.assertEqual(published['if'], "needs.plan.outputs.mlx_steps == 'true'")
        run, = [step['run'] for step in workflow['jobs']['native']['steps'] if 'MLX proof' in step.get('name', '')]
        lines = [line.strip() for line in run.splitlines()]
        index, = [i for i, line in enumerate(lines) if mlx.REQUIREMENTS in line]
        self.assertEqual(lines[index-1], 'if [[ "${{ needs.plan.outputs.mlx_steps }}" == "true" ]]; then')
        self.assertEqual(lines[index+1], 'fi')
        self.assertIn('--only-binary=:all: --require-hashes', lines[index])

        def pins(name):
            text = (ctrl.ROOT / '.github/requirements' / name).read_text(encoding='utf-8')
            return dict(re.findall(r'^([a-z0-9-]+)(==\S+ (?:\\\n    --hash=sha256:[0-9a-f]{64}\s*)+)', text, re.M))
        lock, hub = pins(Path(mlx.REQUIREMENTS).name), pins('real-weights-huggingface-hub-macos-arm64-py312.txt')
        self.assertTrue(lock['torch'].startswith(f'=={mlx.TORCH} '))
        # uv refuses a file with hashes that lacks any dependency, installed or not. These are all of them on macOS.
        self.assertEqual(set(lock), {'torch', 'filelock', 'typing-extensions', 'setuptools', 'sympy', 'networkx', 'jinja2', 'fsspec',
                                     'mpmath', 'markupsafe', 'numpy', 'safetensors'})
        shared = set(lock) & set(hub)
        self.assertEqual(shared, {'filelock', 'fsspec', 'typing-extensions'})
        for name in shared:
            self.assertEqual(lock[name].split(), hub[name].split())

    def test_synthetic_arithmetic_in_its_own_process(self):
        result = subprocess.run([sys.executable, '-m', 'unittest', 'scripts.tests.test_glimmer_mlx_w4a8_steps.Synthetic'],
                                cwd=ctrl.ROOT, env=os.environ | {cuda.SYNTHETIC: '1'}, capture_output=True, text=True, encoding='utf-8')
        if 'No module named' in result.stderr:
            self.skipTest('PyTorch is not installed')
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])


# One name only, so that unittest does not also collect the tests of the parent class.
class Synthetic(cuda.Synthetic if cuda.SYNTHETIC in os.environ else unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if cuda.SYNTHETIC not in os.environ:
            raise unittest.SkipTest('runs in the child process of Protocol')
        super().setUpClass()

    def test_excess_is_above_one_exactly_where_the_locked_rule_refuses(self):
        torch = self.torch
        exact = torch.cat((torch.randn(20000, generator=self.random).double(), torch.tensor([1., 2., -1., 0., 1-2**-9], dtype=torch.float64)))
        limit = exact, exact.abs()*2**-12 + 2**-20
        for shift in (0, 1, -1, 2):
            actual = steps.bf16(torch, exact*(1+shift*2**-8))
            over, refused = mlx.excess(torch, actual, limit), steps.refused(torch, actual, limit)
            # A bound that ends exactly on a midpoint rounds to even, so leave out that tie.
            clear = (over-1).abs() > 1e-9
            self.assertTrue(torch.equal((over > 1)[clear], refused[clear]))
            self.assertGreater(int(clear.sum()), 20000)
        row = mlx.worst(torch, (exact*1.5)[None], (exact[None], limit[1][None]))
        self.assertEqual(row[:2], [0, int(mlx.excess(torch, exact*1.5, limit).argmax())])

    def partial_sums(self, ref, x, layer, start, stop, blocks):
        """MLX's two-pass attention: strided key blocks, whose partial sums are stored in BF16."""
        torch = self.torch
        window = ref.text['sliding_window'] if ref.text['layer_rope_theta'][layer] else None
        out = []
        for index in range(start, stop):
            first = max(0, index+1-window) if window else 0
            query = x['q_rope'][index-start].reshape(2, 16, 128).float()
            key, value = (x[name][first:index+1].reshape(-1, 2, 128).transpose(0, 1).float() for name in ('k_rope', 'v'))
            weight = (query @ key.transpose(1, 2) * 128**-.5).softmax(-1)
            parts = [(weight[..., b::blocks] @ value[:, b::blocks]).bfloat16() for b in range(blocks)]
            out.append(sum(part.float() for part in parts).bfloat16().reshape(1, -1))
        return torch.cat(out)

    def test_bf16_partial_sums_are_named_and_a_wrong_key_is_still_refused(self):
        torch = self.torch
        ref, start, prompt = self.reference(49), 2335, 2361
        x = self.capture(ref, 49, start)
        case = dict(name='window', input_ids=[0]*prompt)

        def forms(value, layer=49):
            with torch.inference_mode(), mock.patch.object(steps, 'load', return_value=dict(x, attention=value)), \
                    mock.patch.object(steps, 'spans_of', return_value=((start, start+32),)):
                result, form, detail = mlx.examine(self.q, ref, None, case, layer, False)
            native = result['spans'][f'{start}-{start+32}']['native']['attention']
            self.assertEqual(native, form[f'window.{layer}.{start}-{start+32}']['locked'])
            return form[f'window.{layer}.{start}-{start+32}'], detail
        form, detail = forms(x['attention'])
        self.assertEqual((form['locked'][0], form['mlx'][0], form['partial_rows'], detail), (0, 0, 6, {}))
        split = prompt-start
        stored = x['attention'].clone()
        stored[split:] = self.partial_sums(ref, dict(x, q_rope=x['q_rope'][split:]), 49, prompt, start+32, 64)
        form, detail = forms(stored)
        self.assertGreater(form['locked'][0], 100)
        self.assertEqual(form['mlx'][0], 0)
        row, _, actual, exact, bound, over = detail[f'window.49.{start}-{start+32}.attention']
        self.assertGreaterEqual(row, split)
        self.assertGreater(over, 1)
        self.assertGreater(abs(actual-exact), bound)
        # The same rounding on a prompt row is not a known MLX form.
        early = x['attention'].clone()
        early[:4] = self.partial_sums(ref, x, 49, start, start+4, 64)
        self.assertGreater(forms(early)[0]['mlx'][0], 0)
        # The last row reads the keys of the row before it.
        shifted = x['attention'].clone()
        moved = dict(x, k_rope=x['k_rope'].roll(1, 0))
        shifted[-1:] = self.partial_sums(ref, dict(moved, q_rope=x['q_rope'][-1:]), 49, start+31, start+32, 1)
        self.assertGreater(forms(shifted)[0]['mlx'][0], 1000)

    def test_the_worst_value_of_each_refused_step_is_recorded(self):
        torch = self.torch
        ref, start = self.reference(3), 129
        x = self.capture(ref, 3, start, q4=True)
        case = dict(name='short', input_ids=[0]*156)
        with torch.inference_mode(), mock.patch.object(steps, 'spans_of', return_value=((start, start+32),)):
            for step in ('post_attn', 'down', 'attention', 'k_rope'):
                value = x[step].clone()
                row = 7 + (start if step in steps.HISTORY else 0)
                column = int(value[row].abs().argmax())
                value[row, column] *= 1.5
                with mock.patch.object(steps, 'load', return_value={**x, step: value}):
                    detail = mlx.examine(self.q, ref, None, case, 3, True)[2]
                found = detail[f'short.3.129-161.{step}']
                self.assertEqual((found[:2], found[2]), ([7, column], value[row, column].item()), step)
                self.assertGreater(found[-1], 1)
                json.dumps(detail, allow_nan=False)

    def test_a_refused_head_records_its_worst_value(self):
        torch, k = self.torch, self.HIDDEN
        ref, x = self.ends()
        logits = x['logits'].clone()
        logits[4, 9] += .5
        case = dict(name='short', forced_ids=[0]*5)
        with tempfile.TemporaryDirectory() as root, torch.inference_mode():
            folder = Path(root, 'steps')
            folder.mkdir()
            for key, value in dict(norm=x['norm'], codes=x['codes'], scale=x['scale']).items():
                (folder / f'short.head.{key}').write_bytes(value.contiguous().view(torch.uint8).numpy().tobytes())
            (folder / 'short.51.tap').write_bytes(x['tap'].contiguous().view(torch.uint8).numpy().tobytes())
            Path(root, 'short.logits.native.f32le').write_bytes(logits.numpy().tobytes())
            counts = dict(norm=[0, 1], head=[1, 1], logits=[1, 1])
            with mock.patch.object(steps, 'VOCABULARY', 2048), mock.patch.dict(steps.WIDTHS, tap=k), \
                    mock.patch.dict(steps.HEAD, norm=k, codes=k):
                detail = mlx.refused_ends(self.q, ref, folder, case, counts)
                self.assertEqual(mlx.refused_ends(self.q, ref, folder, case, dict.fromkeys(counts, [0, 1])), {})
        self.assertEqual(set(detail), {'short.head.head', 'short.head.logits'})
        self.assertEqual(detail['short.head.head'][:2], [4, 9])


if cuda.SYNTHETIC in os.environ:
    for _name in [name for name in dir(cuda.Synthetic) if name.startswith('test_')]:
        setattr(Synthetic, _name, None)

if __name__ == '__main__':
    unittest.main()
