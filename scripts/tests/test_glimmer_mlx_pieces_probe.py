"""Routing, refusal and result reading of the nonqualifying MLX Q8 prompt piece timing. No model or GPU."""
import copy
import unittest

from scripts.ci import glimmer_kernel_probe as probe, glimmer_mlx_pieces_probe as pieces, glimmer_native as g
from scripts.tests import test_glimmer_mlx_speed_probe as speed_tests


def request():
    return dict(speed_tests.request(), policy=pieces.POLICY)


def generation():
    sample = [900_000, 1_000_000, 700_000, 5000, 400]
    arms = [dict(arm=arm, samples=[sample]*pieces.TURNS, peak_bytes=100_000_000, equal=True) for arm in pieces.ARMS]
    phases = [{'head': [1, [0, 0], [2_000_000, 1_500_000]], 'widen': [313, [0, 0], [20_000_000, 10_000_000]]}]*pieces.TURNS
    ends = [0, 128, *range(512, pieces.PROMPT, 512), pieces.PROMPT]
    return dict(accepted=False, served_ns=50_000_000_000, fill=[[a, b-a, sample, 1000] for a, b in zip(ends, ends[1:])],
                pieces=[dict(start=start, rows=rows, arms=arms, phases=phases) for start, rows in pieces.PIECES])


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
        piece = result['pieces'][0]
        self.assertEqual((result['accepted'], result['fill_ms'], piece['arms']['present']['idle_ms']), (False, 35.0, 0.3))
        self.assertEqual(piece['phases']['widen'], dict(calls=313, own_ms=20, own_gpu_ms=10, before_ms=0, before_gpu_ms=0))

    def test_wrong_measurements_refuse(self):
        for path, value in ((('accepted',), True), (('served_ns',), 0), (('fill', 1, 0), 0), (('fill', 0, 2, 0), 2_000_000),
                            (('pieces', 0, 'start'), 0), (('pieces', 0, 'arms', 0, 'arm'), 'x'), (('pieces', 0, 'arms', 0, 'equal'), 1),
                            (('pieces', 0, 'arms', 0, 'samples'), []), (('pieces', 1, 'phases'), [])):
            result = copy.deepcopy(generation())
            target = result
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.summarize(request(), result)


if __name__ == '__main__':
    unittest.main()
