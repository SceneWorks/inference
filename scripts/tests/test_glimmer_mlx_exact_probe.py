"""Routing, refusal and result reading of the nonqualifying MLX Q8 product probe. No model or GPU."""
import copy
import json
import unittest

from scripts.ci import glimmer_kernel_probe as probe, glimmer_mlx_exact_probe as exact, glimmer_native as g
from scripts.tests import test_glimmer_mlx_speed_probe as speed_tests


def request():
    return dict(speed_tests.request(), policy=exact.POLICY)


def generation():
    """The result as the Rust producer writes it, with invented numbers. Its Rust test keeps the file current."""
    return json.loads((g.ROOT/'crates/llm/testdata/glimmer/exact_probe_generation.json').read_text(encoding='utf-8'))


class ExactProbe(unittest.TestCase):
    def test_exact_route_uses_the_guarded_q8_mac_policy(self):
        _, guard, runner = g.exact_request('draft', request(), speed_tests.fixtures.SOURCE)
        self.assertEqual(guard, g.quant_native.MLX_Q8_POLICY)
        self.assertIn('nax', runner)
        self.assertEqual(probe.sources(exact.POLICY), exact.SOURCES)
        for source in exact.SOURCES:
            self.assertTrue((g.ROOT/source).is_file(), source)
        with self.assertRaisesRegex(ValueError, 'kernel probe requires'):
            probe.route('draft', dict(request(), build='int4'))

    def test_every_qualification_reader_refuses_the_probe(self):
        with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
            g.verify_child('draft', dict(request=request()), None, None, None, None, None)

    def test_the_child_record_is_read_by_this_probe(self):
        doc = dict(speed_tests.document(), request=request(), **{probe.FIELD: probe.route('draft', request())})

        def change(child):
            child['generation'] = generation()
        child = speed_tests.native_record(doc, 'c'*64, change)
        result = probe.verify_child(doc, child, speed_tests.BINDINGS, 'c'*64)
        self.assertEqual(result, probe.summarize(request(), generation()))

    def test_summary_reduces_errors_against_one_rounding(self):
        result = probe.summarize(request(), generation())
        self.assertIs(result['accepted'], False)
        self.assertEqual(len(result['products']), 3*56)
        fc, k, v = result['products'][:3]
        self.assertEqual((fc['name'], k['name'], v['name']), ('fc', 'layer0_context_k', 'layer0_context_v'))
        self.assertEqual((fc['mlx']['error'], fc['fp32']['error'], fc['mlx_kept']['error'], fc['reference_kept']['error']), (2, 1.1, 1.5, 1))
        self.assertEqual((fc['mlx']['other'], fc['mlx_kept']['other']), (40/16000, round(20/3000, 5)))
        self.assertNotIn('reference_kept', k)
        self.assertEqual(len(result['steps']), 3*57)
        self.assertEqual([s['name'] for s in result['steps'][:3]], ['context_norm', 'layer0_context_k_norm', 'layer1_context_k_norm'])
        # Every invented error is 2 where the best is 1.
        self.assertEqual(len(result['faults']), 3*(56+57))

    def test_a_fault_is_an_error_beyond_fp32_with_one_rounding(self):
        def faults(mlx, fp32=10):
            result = copy.deepcopy(generation())
            for part in result['products']+result['steps']:
                part['lines']['mlx'] = dict(dict(other=20, squares=1., sum=.25), **(mlx if part['name'] == 'layer2_attention' else {}))
                part['lines']['fp32']['other'] = fp32
            return probe.summarize(request(), result)['faults']
        named = [f'{case} layer2_attention' for case in exact.CASES]
        self.assertEqual(faults({}), [])
        self.assertEqual(faults(dict(squares=1.02)), [])
        self.assertEqual(faults(dict(squares=1.03)), named)
        self.assertEqual(faults(dict(other=160)), [])
        self.assertEqual(faults(dict(other=161)), named)
        self.assertEqual(faults(dict(other=161), fp32=50), [])
        # One rounding has an RMS error of 1/sqrt(16000), so 6.3 is .05 of it over 16000 values.
        self.assertEqual(faults(dict(sum=6.5)), [])
        self.assertEqual(faults(dict(sum=-6.5)), named)

    def test_wrong_measurements_refuse(self):
        for path, value in ((('accepted',), True), (('products', 0, 'name'), 'q'), (('products', 0, 'values'), 0),
                            (('products', 0, 'lines', 'mlx', 'other'), 16001), (('products', 0, 'lines', 'mlx', 'squares'), -1),
                            (('products', 0, 'lines', 'mlx', 'sum'), float('nan')), (('products', 1, 'lines', 'mlx_kept'), {}),
                            (('steps', 4, 'name'), 'layer4_silu'), (('steps', 0, 'lines', 'mlx', 'other'), -1), (('steps',), [])):
            result = copy.deepcopy(generation())
            target = result
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.summarize(request(), result)


if __name__ == '__main__':
    unittest.main()
