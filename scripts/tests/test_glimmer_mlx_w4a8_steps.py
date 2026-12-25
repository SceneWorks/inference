"""MLX W4A8 step diagnostic: route, capture, report and offline arithmetic. It must never state a verdict."""
from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml

from scripts.ci import glimmer_mlx_w4a8_steps as mlx, glimmer_quant_native as ctrl, glimmer_w4a8_steps as steps
from scripts.tests import test_glimmer_w4a8_steps as cuda

CAPTURE = 'crates/llm/mlx-llm/src/models/llama/glimmer_components/steps.rs'
EVIDENCE = dict(files={'a': '0'}, samples={'b': '1'})
ROWS = {'short.logits.native.f32le': 'c'*64}


def request(mode='w4a8-bf16kv'):
    return dict(cuda.request(mode), backend='mlx', policy=mlx.POLICY)


def report(cases, q4=False):
    refused, method = mlx.split(steps.failures(cases, q4))
    spans = [f'{name}.{layer}.{a}-{b}' for name in steps.frozen() for layer in steps.layers(name) for a, b in steps.spans_of(name, layer)]
    return dict(schema=mlx.SCHEMA, accepted=False, verdict=None, decided_by=mlx.DECIDED_BY, rule=steps.SCHEMA, plan_sha256='d'*64,
                mode='w4a8-q4kv' if q4 else 'w4a8-bf16kv', torch=mlx.TORCH, device='cpu',
                refused=dict(count=len(refused), first=refused[:mlx.WORST]), method_failures=method, worst={},
                attention_forms=dict.fromkeys(spans, {}), cases=cases, rows=ROWS, **EVIDENCE)


def verify(document, q4=False):
    plan = dict(request=request('w4a8-q4kv' if q4 else 'w4a8-bf16kv'))
    with mock.patch.object(steps, 'verify_binding', return_value=ROWS), mock.patch.object(steps, 'evidence', return_value=EVIDENCE):
        mlx.verify_report(plan, document, 'd'*64, None, Path('scratch'))


class Protocol(unittest.TestCase):
    def test_exact_request_selects_the_diagnostic_and_can_never_qualify(self):
        for mode in ('w4a8-bf16kv', 'w4a8-q4kv'):
            value = request(mode)
            proof, policy = ctrl.exact_request(value, cuda.SOURCE)
            self.assertEqual((proof['package'], policy), ('mlx-llm', ctrl.MLX_PACKED_POLICY))
            self.assertIs(ctrl.component_controller(value), mlx)
            # Built and placed for the M5 kernels that the app uses. The registered proof keeps its own build.
            self.assertEqual({key: proof[key] for key in mlx.APP_BUILD}, dict(cargo_profile='release', deployment_target='26.2'))
            self.assertIn('--release', ctrl.native.command(proof, False))
            self.assertEqual(ctrl.native.mlx_build_deployment(proof), '26.2')
            self.assertLessEqual({'cv-validation', 'nax'}, set(ctrl.runner_for(value)))
            other = dict(value, policy='glimmer-quant-native-mlx-nax-cv-validation-packed-resident-v1')
            self.assertFalse(set(mlx.APP_BUILD) & set(ctrl.exact_request(other, cuda.SOURCE)[0]))
            self.assertNotIn('nax', ctrl.runner_for(other))
            # The owner's decision covers the two CUDA modes only.
            self.assertFalse(ctrl.step_checked(value))
            self.assertEqual(ctrl.acceptance(value), dict(accepted=True))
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
        self.assertNotIn(mlx.POLICY, ctrl.components.STEP_POLICIES)
        # The report is verified against the capture, which only this call receives.
        calls = re.search(r'if controller in \(([^()]*(?:\(\))?[^()]*)\):\n\s+controller\.verify_report\(document, comparison, plan_sha, quant_root, child\)',
                          inspect.getsource(ctrl.execute))
        self.assertIn('mlx_steps', calls[1])
        # The diagnostic records its build and its v1 misses, and keeps its rows.
        kept, = re.findall(r'if controller is mlx_steps:\n(.*?)\n            verify_snapshot\(\)', inspect.getsource(ctrl.execute), re.S)
        for text in ('build_preparation=preparation', 'whole_model_misses=limit_misses(document, child, quant_root, bf16_root, None)',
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

    def test_a_report_states_no_verdict_with_or_without_a_refused_value(self):
        for q4 in (False, True):
            clean = report(cuda.passing(q4), q4)
            verify(clean, q4)
            for field, value in (('accepted', True), ('accepted', 0), ('verdict', 'passed'), ('decided_by', 'steps'),
                                 ('rule', 'other'), ('torch', '2.11.0+cu130'), ('device', 'mps'), ('plan_sha256', 'e'*64),
                                 ('rows', {}), ('files', {}), ('samples', {}), ('attention_forms', {}), ('extra', 1)):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    verify(dict(clean, **{field: value}), q4)
            cases = deepcopy(cuda.passing(q4))
            span = cases['tool']['37']['spans']['697-729']
            span['native']['attention'][0] = 3
            span['rounding']['up']['native'] = span['rounding']['up']['permitted'] + 1
            fault = report(cases, q4)
            self.assertEqual((fault['refused']['count'], fault['method_failures'], fault['accepted']), (2, [], False))
            verify(fault, q4)
            with self.assertRaisesRegex(ValueError, 'hides a refused value'):
                verify(dict(fault, refused=dict(count=0, first=[])), q4)

    def test_an_accepted_control_or_a_refused_reference_is_a_failure_of_the_method(self):
        for group, step, value in (('controls', 'codes-truncated.q', 0), ('reference', 'attention', 1)):
            cases = deepcopy(cuda.passing(False))
            cases['tool']['37']['spans']['697-729'][group][step][0] = value
            document = report(cases)
            self.assertEqual((document['refused']['count'], len(document['method_failures'])), (0, 1))
            verify(document)
            with self.assertRaisesRegex(ValueError, 'hides a refused value'):
                verify(dict(document, method_failures=[]))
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
                (folder / 'native.json').write_text(json.dumps(value))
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
            return dict(re.findall(r'^([a-z0-9-]+)==(\S+) \\$', text, re.M))
        lock, hub = pins(Path(mlx.REQUIREMENTS).name), pins('real-weights-huggingface-hub-macos-arm64-py312.txt')
        self.assertEqual(lock['torch'], mlx.TORCH)
        # Every requirement of this wheel on macOS, in one of the two locks and never in both.
        self.assertLessEqual({'filelock', 'typing-extensions', 'setuptools', 'sympy', 'networkx', 'jinja2', 'fsspec',
                              'mpmath', 'markupsafe', 'numpy', 'safetensors'}, set(lock) | set(hub))
        self.assertFalse(set(lock) & set(hub))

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
