"""Routing, refusal and result reading of the nonqualifying MLX Q8 long request timing. No model or GPU."""
import copy
import unittest

from scripts.ci import glimmer_kernel_probe as probe, glimmer_mlx_pieces_probe as pieces, glimmer_native as g
from scripts.tests import test_glimmer_mlx_speed_probe as speed_tests


def request():
    return dict(speed_tests.request(), policy=pieces.POLICY)


def generation():
    return dict(accepted=False, requests=[[a, 30_000_000_000+n*1_000_000_000, 900_000_000] for n, a in enumerate(pieces.AHEAD)])


class PiecesProbe(unittest.TestCase):
    def test_exact_route_uses_the_guarded_q8_mac_policy(self):
        proof, guard, runner = g.exact_request('draft', request(), speed_tests.fixtures.SOURCE)
        self.assertEqual(guard, g.quant_native.MLX_Q8_POLICY)
        self.assertEqual((proof['cargo_profile'], proof['deployment_target']), ('release', '26.2'))
        self.assertIn('nax', runner)
        for source in probe.sources(pieces.POLICY):
            self.assertTrue((g.ROOT/source).is_file(), source)
        with self.assertRaisesRegex(ValueError, 'kernel probe requires'):
            probe.route('draft', dict(request(), build='int4'))

    def test_every_qualification_reader_refuses_the_probe(self):
        with self.assertRaisesRegex(ValueError, 'kernel probe cannot qualify'):
            g.verify_child('draft', dict(request=request()), None, None, None, None, None)

    def test_the_child_record_is_read_by_this_probe(self):
        doc = dict(speed_tests.document(), request=request(), **{probe.FIELD: probe.route('draft', request())})
        child = speed_tests.native_record(doc, 'c'*64, lambda child: child.update(generation=generation()))
        result = probe.verify_child(doc, child, speed_tests.BINDINGS, 'c'*64)
        self.assertEqual((result['accepted'], result['one_ahead']['seconds'], result['each_waits']['median_seconds']),
                         (False, [32.0, 33.0, 36.0], 34.0))

    def test_wrong_measurements_refuse(self):
        for path, value in ((('accepted',), True), (('requests',), []), (('requests', 0, 0), 0), (('requests', 1, 1), 0),
                            (('requests', 1, 2), 0), (('requests', 1), [0, 1])):
            result = copy.deepcopy(generation())
            target = result
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.summarize(request(), result)


if __name__ == '__main__':
    unittest.main()
