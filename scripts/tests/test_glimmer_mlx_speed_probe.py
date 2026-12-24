"""Routing, refusal and result reading of the nonqualifying MLX Q8 speed probe. No model or GPU."""
import copy
import unittest

from scripts.ci import glimmer_kernel_probe as probe, glimmer_mlx_speed_probe as speed, glimmer_native as g
from scripts.tests import test_glimmer_nvfp4_draft_parity as fixtures


def request():
    return dict(selection='glimmer-draft-native', source_sha=fixtures.SOURCE, backend='mlx', policy=speed.POLICY, build='mlx_q8',
                mode='native-bf16kv', download_missing=True, layer_residency='resident', offload_policy='resident',
                bf16_reference=fixtures.p.BF16, base_reference=fixtures.p.BF16, draft_tier='bf16', draft_reference=fixtures.p.BF16,
                adapter_origin=None, adapter_digest=None, adapter_reference=None, adapted_bf16_reference=None)


def report(arm):
    phases = {name: dict(calls=2, rows=2, ns=13_000_000) for name in speed.PHASES} if arm == 'split' else {}
    return dict(waits=364*(speed.STEPS+1), phases=phases)


def prompt(case, tokens, arms):
    return dict(case=case, tokens=tokens, prefill=[dict(arm=arm, ns=tokens*4_000_000, report=report(arm)) for arm in arms],
                steps=[{'arm': arm, 'pass': n, 'rows': rows, 'ns': [2_000_000]*speed.STEPS, 'compared': rows*(speed.STEPS+1),
                        'equal': rows*(speed.STEPS+1), 'report': report(arm)}
                       for n, order in enumerate((arms, arms[::-1])) for arm in order for rows in speed.ROWS])


def generation():
    sample = [1_000_000]*speed.SAMPLES
    names = [('empty_wait', 1), ('widen_tables', 1), *((name, rows) for rows in speed.BLOCKS for name in speed.PRODUCTS)]
    drafted = [('committed_context', rows) for rows in speed.ROWS]+[('proposal', 1), ('proposal', 3)]
    return dict(accepted=False, matrices=[dict(name=name, rows=rows, ns=sample) for name, rows in names],
                prompts=[prompt('short', 156, speed.ARMS), prompt('long', speed.LONG, speed.LONG_ARMS)],
                draft=[dict(name='prompt_context', rows=156, ns=[5]), *(dict(name=n, rows=r, ns=sample) for n, r in drafted)],
                served=[dict(arm=arm, limit=limit, requested_depth=depth, effective_depth=depth or None, prompt_tokens=176,
                             generated_tokens=limit, elapsed_ns=9, target_forwards=1, verify_steps=0, proposed_tokens=0,
                             accepted_tokens=0, same_tokens=True) for arm, limit, depth in speed.REQUESTS])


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
        self.assertEqual((short['prefill'][0]['ms_per_token'], short['steps'][0]['ms'], short['steps'][0]['waits_per_step']), (4, 2, 364))
        split = next(s for s in short['steps'] if s['arm'] == 'split')
        self.assertEqual(split['phase_ms_per_step'], dict.fromkeys(speed.PHASES, 1))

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

    def test_the_native_body_uses_the_same_plan_and_names(self):
        body = (g.ROOT/speed.SOURCES[-1]).read_text(encoding='utf-8')
        for line in (f'POLICY: &str = "{speed.POLICY}"', f'SAMPLES: usize = {speed.SAMPLES}', f'STEPS: usize = {speed.STEPS}',
                     f'LONG: usize = {speed.LONG}', f'SERVED: u32 = {speed.SERVED}', 'ROWS: [i32; 3] = [1, 2, 4]',
                     'for rows in [1, 2, 4, 16, 128]', *(f'"{name}"' for name in (*speed.PRODUCTS, *speed.ARMS))):
            self.assertIn(line, body)
        clock = '\n'.join((g.ROOT/path).read_text(encoding='utf-8') for path in (*speed.SOURCES[2:4], 'crates/llm/mlx-llm/src/models/llama.rs'))
        for name in speed.PHASES:
            self.assertIn(f'"{name}"', clock)


if __name__ == '__main__':
    unittest.main()
