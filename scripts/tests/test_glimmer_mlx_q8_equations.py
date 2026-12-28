"""Only synthetic scratch, comparator plumbing and proof metadata. No model or device."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.ci import glimmer_mlx_q8_equations as e, glimmer_quant_native as n
from scripts.media_campaign_supervisor import canonical
from scripts.tests import test_glimmer_mlx_q8_components as affine


class Equations(unittest.TestCase):
    def setUp(self):
        source = affine.Q8Controls()
        source.setUp()
        self.request = dict(source.request, policy=e.POLICY)
        self.plan = dict(request=self.request, q8_control=e.CONTROL)

    def test_exact_nonqualifying_route(self):
        req = self.request
        self.assertEqual(n.exact_request(req, req['source_sha'])[1], n.MLX_Q8_POLICY)
        self.assertEqual(n.runner_for(req), ['self-hosted', 'macOS', 'ARM64', 'cv-validation', 'rw-llm', 'real-weights'])
        self.assertIs(n.component_controller(req), e)
        self.assertIn(n.components.SCRIPT, e.SOURCES)
        self.assertNotIn(n.nvfp4_components.SCRIPT, e.SOURCES)
        self.assertEqual(e.CONTROL['environment'], {'MLX_ENABLE_TF32':'0'})
        self.assertEqual(e.CONTROL['extra_bytes'], 1 << 30)
        for change in (dict(build='int4'), dict(mode='w4a8-bf16kv'), dict(offload_policy='sequential'),
                       dict(quant_reference=req['bf16_reference']), dict(q8_control=e.CONTROL)):
            with self.assertRaises(ValueError):
                n.exact_request(dict(req, **change), req['source_sha'])
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            n.verify_child(self.plan, None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            n.verify_directory(None, self.plan, None, None, 1, 1)
        with self.assertRaisesRegex(ValueError, 'wrong Q8'):
            e.validate_request(dict(req, policy=e.q8.POLICY))

    def test_control_measures(self):
        entries = [e.MEASURE.pack(*size, 0, 0., 0., b'x'*32) for size in e.measures('window').values()]
        raw = b''.join(entries)
        self.assertEqual(e.read_measures(io.BytesIO(raw), 'window')['block']['calls'], 416)
        for bad in (raw[:-1], raw+b'!', bytes(len(raw)), raw[:-32]+bytes(32),
                    e.MEASURE.pack(8,2367*6656,1,float('nan'),0.,b'x'*32)+b''.join(entries[1:])):
            with self.assertRaises(ValueError):
                e.read_measures(io.BytesIO(bad), 'window')

    def test_frozen_control_before_comparing_and_no_raw_rows(self):
        files = e.inventory()
        self.assertEqual((len(files), sum(files.values())), (56, 82177856))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'rows'
            root.mkdir()
            private = n.PrivateRows(root, e)
            for name, size in files.items():
                path = root/name
                path.parent.mkdir(exist_ok=True)
                with path.open('xb') as f:
                    f.truncate(size)
                    if name.endswith('.trace'):
                        measures = e.measures(path.stem)
                        f.seek(size-len(measures)*e.MEASURE.size)
                        for expected in measures.values():
                            f.write(e.MEASURE.pack(*expected, 0, 0., 0., b'x'*32))
            (root/'runtime.json').write_bytes(canonical(dict.fromkeys((
                'build mode repo revision load_required_bytes working_room_bytes peak_allocated_bytes '
                'config_sha256 device local_kv global_kv activation layer_residency offload_policy').split())))
            args = self.plan, '1'*64, root.parent/'quant-reference', root
            with mock.patch.object(e.q8, 'compare_arms') as compare:
                with self.assertRaisesRegex(ValueError, 'twelve'):
                    e.comparison(*args)
                compare.assert_not_called()
            digests = {f'{name}.{k}': e.artifact.file_digest(root/'wide'/f'{name}.{k}.native.f32le')
                       for name, case in e.q8.cases().items() for k in e.artifact.matrix_shapes(case)}
            def pair(_, case, key, shape, __, arms):
                matrix = case['name']+'.'+key
                def row(a=None):
                    miss = a == 'wide' and matrix == 'window.tap37'
                    return dict(errors=dict(max_abs=6.5 if miss else 0.), within_frozen_limits=not miss,
                                actual=1.0, expected=2.0)
                return dict(reference_sha256='a'*64, limits=dict(max_abs=5.60888671875),
                            arms={a:dict(sha256=digests[matrix], rows=[row(a)]) for a in arms}, delta=[row()])
            with (mock.patch.dict(e.EARLIER, matrices_sha256=hashlib.sha256(canonical(digests)).hexdigest()),
                  mock.patch.object(e.q8.paired, 'compare_matrix', pair),
                  mock.patch.object(e.artifact, 'analyze_matrix', return_value=(None,None,None,{})) as analyze):
                report = e.comparison(*args)
                self.assertIs(report['accepted'], False)
                self.assertEqual(analyze.call_count, 8)
                self.assertEqual(len(report['traces']['window']['rows']), 208)
                self.assertEqual(len(report['matrices']), 12)
                self.assertEqual(set(report['matrices']['short.logits']['arms']), set(e.ARMS))
                self.assertNotIn(b'"actual":', canonical(report))
                self.assertNotIn(b'"expected":', canonical(report))
                with (root/'attention'/'short.tap1.native.f32le').open('r+b') as f:
                    f.write(b'x')
                with self.assertRaisesRegex(ValueError, 'residual'):
                    e.trace(root, 'short')
            private.discard()
            self.assertFalse(root.exists())
