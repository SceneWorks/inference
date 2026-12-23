"""No-model controls for the private W8A16 PEFT diagnostic."""
import copy
import hashlib
import io
import math
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest import mock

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

    def test_prior_member_requires_both_manifests_and_actual_bytes(self):
        name = 'window.tap1.native.f32le'
        member = 'rows/' + name
        data = bytes(8)
        sha = hashlib.sha256(data).hexdigest()

        def check(content=data, shape=None, child_sha=sha, outer_sha=sha):
            rows = {name: dict(shape=shape or [1, 2], sha256=child_sha)}
            receipt = dict(files={member: outer_sha}, result=dict(cases=[dict(name='window', tap1={})]))
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, 'w') as z:
                if content is not None:
                    z.writestr(member, content)
            with zipfile.ZipFile(buffer) as z, mock.patch.object(w.raw, 'matrix_shapes', return_value={'tap1': [1, 2]}):
                return w.plain_rows(z, rows, receipt)

        self.assertEqual(check(), {'tap1': (sha, {})})
        for bad in (dict(content=None), dict(content=data[:-1]), dict(shape=[2, 1]), dict(content=b'1'*8),
                    dict(child_sha='b'*64), dict(outer_sha='b'*64), dict(outer_sha='b'*64, child_sha='b'*64)):
            with self.assertRaises(ValueError):
                check(**bad)

    def test_adapted_gate_exact_outcome_and_private_field_refusals(self):
        limits = dict.fromkeys(w.raw.METRICS, .25)
        errors = dict.fromkeys(w.raw.METRICS, .125)
        relative = dict(max_relative_rmse=.01, max_relative_abs=.03, max_cosine_distance=.001)
        logits = dict(relative, mean_top5_overlap=.8, max_case_mean_kl_nats=.001,
                      max_case_mean_js_nats=.001, max_case_mean_nll_increase_nats=-.01)
        gate = dict(errors=errors, limits=limits, stable_top_ids=1,
                    unadapted_delta=logits, adapted_bf16_fidelity=logits)
        margins = [.5, .75]
        w.verify_gate(gate, limits, errors, margins)
        w.verify_gate(dict(gate, stable_top_ids=0, unadapted_delta=relative,
                           adapted_bf16_fidelity=relative), limits, errors, [])
        miss = dict(max_abs=.5, rmse=.125, cosine_distance=.125)
        numeric = dict(failure=w.NUMERIC_FAILURE, limits=limits, adapted_bf16_fidelity=logits)
        fidelity = dict(numeric, failure=w.FIDELITY_FAILURE,
                        adapted_bf16_fidelity=dict(logits, max_relative_rmse=1.))
        w.verify_gate(numeric, limits, miss, margins)
        w.verify_gate(fidelity, limits, errors, margins)
        for bad in (dict(gate, raw=[1]), dict(gate, stable_top_ids=True), dict(gate, stable_top_ids=2),
                    dict(gate, limits=dict(limits, max_abs=.5)), dict(gate, errors=dict(errors, rmse=math.nan)),
                    dict(gate, unadapted_delta=dict(logits, mean_top5_overlap=1.1)),
                    dict(gate, unadapted_delta=relative), dict(gate, adapted_bf16_fidelity=relative),
                    dict(gate, adapted_bf16_fidelity=dict(logits, max_relative_abs=math.inf)),
                    dict(gate, adapted_bf16_fidelity=dict(logits, max_relative_rmse=1.)),
                    dict(gate, adapted_bf16_fidelity=dict(logits, raw=[])), numeric,
                    dict(numeric, failure='unknown'), dict(numeric, failure=w.FIDELITY_FAILURE),
                    dict(fidelity, failure=w.NUMERIC_FAILURE), dict(fidelity, stable_top_ids=1)):
            with self.assertRaises(ValueError):
                w.verify_gate(bad, limits, errors, margins)
        for bad in (dict(numeric, failure=w.FIDELITY_FAILURE), dict(numeric, raw=[1]), gate):
            with self.assertRaises(ValueError):
                w.verify_gate(bad, limits, miss, margins)
