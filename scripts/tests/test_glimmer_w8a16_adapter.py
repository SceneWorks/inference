"""No-model controls for the private W8A16 PEFT diagnostic."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

from scripts.ci import glimmer_native as g, glimmer_w8a16_adapter as w


def evidence():
    hashes = {k: 'b'*64 for k in (*w.inventory(), 'runtime.json')}
    loaded = sum(4*math.prod(shape) for _, shape in w.peft.fmt.expected_header().values())
    device = dict(torch='2.11.0+cu130', uuid='GPU-test', ordinal=0, tf32=False, reduced_bf16=False, deterministic=True,
                  loaded_bytes=loaded, peak_allocated_bytes=64 << 20, peak_reserved_bytes=128 << 20)
    delta = dict(changed=0, first_row=None, max_abs=0., predictor_changed=0, predictor_max_abs=0.)
    results = {}
    for site in w.SITES:
        results[site] = {}
        for arm in w.ARMS:
            controls = w.ARMS if arm == 'scheduled-view' else [arm]
            pairs = {label: dict(residual=delta.copy(), adapted=delta.copy()) for label in controls}
            results[site][arm] = dict(residual='b'*64, adapted='b'*64, comparisons=pairs)
    return dict(files=hashes.copy(), plan_sha256='a'*64, device=device, results=results), hashes


class AdapterWindow(unittest.TestCase):
    def test_exact_request_guard_and_no_qualification(self):
        req = w.request('a'*40)
        _, policy, runner = g.exact_request('adapter', req, req['source_sha'])
        self.assertEqual(policy, g.quant_native.POLICIES['glimmer-quant-native-gpu0-v1'])
        self.assertIn('real-weights', runner)
        for bad in (dict(build='bf16'), dict(backend='mlx'), dict(layer_residency='sequential'),
                    dict(mode='native-bf16kv'), dict(adapter_digest='sha256:'+'f'*64),
                    dict(base_reference=req['bf16_reference']), dict(draft_tier='bf16'),
                    dict(adapter_reference=dict(req['adapter_reference'], run_attempt=2))):
            with self.assertRaises(ValueError):
                w.route('adapter', dict(req, **bad))
        self.assertIsNone(w.route('adapter', dict(req, policy='glimmer-adapter-native-gpu0-v1')))
        for doc in (dict(request=req), {w.FIELD: w.geometry(), 'request': dict(req, policy='glimmer-adapter-native-gpu0-v1')}):
            with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                g.verify_child('adapter', doc, None, None, None, None, None)
            with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                g.verify_directory('adapter', None, doc, None, 1, 1)

    def test_bounded_private_files_and_exact_geometry(self):
        self.assertEqual(len(w.window()['position_ids']), w.N)
        self.assertEqual(sum(w.CHUNKS), w.N)
        self.assertEqual(sum(w.ORACLE), w.N)
        self.assertEqual(sum(w.inventory().values()), 424391296)
        self.assertLess(sum(w.inventory().values()) + 16384 + w.REPORT_BYTES, w.RAW_BYTES)
        self.assertEqual(len(w.inventory()), 58)
        for key, width in w.SITES.items():
            site = w.peft.fmt.target_map()[f'model.language_model.layers.0.self_attn.{key}_proj']
            self.assertEqual((site['in_features'], site['out_features']), (6656, width))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'teacher_raw.bin').write_bytes(b'unknown')
            with self.assertRaisesRegex(ValueError, 'inventory'):
                w.files(root)

    def test_only_original_miss_reproduces(self):
        row = ('tap25', 5, 'max_abs', 1.5, 1.272735595703125)
        w.verify_stock([row])
        for failures in ([], [row, row], [(*row[:-1], 1.5)], [('tap25', 4, *row[2:])]):
            with self.assertRaises(ValueError):
                w.verify_stock(failures)

    def test_all_controls_join_the_same_live_operand_hashes(self):
        doc = dict(policy=dict(cudaDeviceUuid='GPU-test'))
        report, files = evidence()
        w.verify_teacher(doc, report, files, 'a'*64)
        for mutate in (
            lambda d: d.update(plan_sha256='f'*64),
            lambda d: d['device'].update(peak_reserved_bytes=w.EXTRA_BYTES+1),
            lambda d: d['device'].update(tf32=True),
            lambda d: d['device'].update(loaded_bytes=1),
            lambda d: d['device'].update(uuid='GPU-foreign'),
            lambda d: d['files'].update({'x.bf16': 'c'*64}),
            lambda d: d['results']['k'].pop('view'),
            lambda d: d['results']['q']['scheduled-view']['comparisons'].pop('stock'),
            lambda d: d['results']['gate']['stock'].update(adapted='c'*64),
            lambda d: d['results']['gate']['view'].update(raw=[0.]),
            lambda d: d['results']['q']['stock']['comparisons']['stock']['residual'].update(max_abs=math.nan),
        ):
            changed = copy.deepcopy(report)
            mutate(changed)
            with self.assertRaises(ValueError):
                w.verify_teacher(doc, changed, files, 'a'*64)

    def test_control_tail_counts(self):
        d = dict(changed=4, max_abs=.01, first_row=w.N-1, predictor_changed=4, predictor_max_abs=.01)
        w.check_delta(d, 256, False)
        for bad in (dict(changed=0), dict(first_row=0), dict(predictor_changed=5),
                    dict(first_row=None), dict(predictor_max_abs=.02)):
            with self.assertRaises(ValueError):
                w.check_delta(dict(d, **bad), 256, False)
