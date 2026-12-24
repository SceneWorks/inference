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


RECORD = g.ROOT/'crates/llm/testdata/glimmer/speed_probe_record.json'
BINDINGS = dict(base_receipt_sha256='a'*64, draft_reference_receipt_sha256='b'*64)


def record():
    """The child record as the Rust producer writes it, with invented times. Its Rust test keeps the file current."""
    return json.loads(RECORD.read_text(encoding='utf-8'))


def generation():
    return record()['generation']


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

    def test_every_qualification_reader_refuses_the_probe(self):
        for document in ({probe.FIELD: probe.route('draft', request()), 'request': dict(request(), policy='other')}, dict(request=request())):
            with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
                g.verify_child('draft', document, None, None, None, None, None)
            with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
                g.verify_directory('draft', None, document, None, 1, 1)

    def test_summary_reduces_measured_times(self):
        result = probe.summarize(request(), generation())
        self.assertIs(result['accepted'], False)
        short, long = result['prompts']
        self.assertEqual((len(short['steps']), len(long['steps'])), (36, 18))
        self.assertEqual((short['prefill'][0]['ms_per_token'], short['steps'][0]['ms'], short['steps'][0]['waits_per_step']), (0.006, 1, 28))
        split = next(s for s in short['steps'] if s['arm'] == 'split')
        self.assertEqual(split['phase_ms_per_step'], dict.fromkeys(speed.PHASES, 0.077))

    def test_wrong_measurements_refuse(self):
        def change(path, value):
            result = copy.deepcopy(generation())
            target = result
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return result
        for path, value in ((('accepted',), True), (('matrices', 0, 'ns'), [1]), (('matrices', 1, 'name'), 'x'),
                            (('prompts', 0, 'steps', 0, 'compared'), 1), (('prompts', 0, 'steps', 0, 'equal'), 99),
                            (('prompts', 1, 'tokens'), 5), (('prompts', 0, 'prefill', 0, 'arm'), 'split'),
                            (('prompts', 0, 'steps', 0, 'report', 'phases'), dict(packed={})), (('draft', 1, 'rows'), 9),
                            (('served', 0, 'limit'), 2), (('served', 1, 'same_tokens'), 1), (('served', 1, 'elapsed_ns'), 1.5)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.summarize(request(), change(path, value))

    def test_the_timed_phases_are_the_ones_the_layers_name(self):
        clock = '\n'.join((g.ROOT/path).read_text(encoding='utf-8') for path in (*speed.SOURCES[2:4], 'crates/llm/mlx-llm/src/models/llama.rs'))
        for name in speed.PHASES:
            self.assertIn(f'"{name}"', clock)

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
        test_binary.write_text('binary')
        reference = root/'reference'
        reference.mkdir()

        def discovery(argv, *, stdout_path, stderr_path, **_):
            stdout_path.write_text('discovered\n')
            stderr_path.write_text('')
            return SimpleNamespace()

        def body(argv, backend, policy, work, env, label):
            (work/'body.stdout.log').write_text('GLIMMER_SPEED_PROBE matrices '+json.dumps(record()['generation']['matrices'])+'\n')
            (work/'body.stderr.log').write_text('')
            child = native_record(doc, env['GLIMMER_NATIVE_PLAN_SHA256'], change)
            (Path(env['GLIMMER_NATIVE_OUTPUT'])/'native.json').write_text(json.dumps(child, indent=2))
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
            for name, value in dict(verified_toolchain={}, prepare_build={}, command=[], verify_discovery=compiled, verify_execution={}).items():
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
            report = json.loads((out/'diagnostic.json').read_text())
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
                self.assertIs(json.loads((kept/'unaccepted.json').read_text())['accepted'], False)
                self.assertEqual(json.loads((kept/'native.json').read_text())['generation']['matrices'], generation()['matrices'])
                line, = (kept/'body.stdout.log').read_text().splitlines()
                self.assertEqual(json.loads(line.removeprefix('GLIMMER_SPEED_PROBE matrices ')), generation()['matrices'])
                self.assertFalse((root/'glimmer-draft-native-7-1/diagnostic.json').exists())
        body = (g.ROOT/speed.SOURCES[-1]).read_text(encoding='utf-8')
        for part in ('publish("matrices"', 'publish("prompt", &short)', 'publish("draft"', 'publish("prompt", &long)', 'publish("served"'):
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
