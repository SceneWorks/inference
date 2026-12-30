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

    def test_independent_original_limit_verdict_flags_masked_v1_failure(self):
        diag_row = dict(max_abs=1.5, rmse=0.0491041020161874, cosine_distance=0.00011340556132022339)
        verdict = w.original_limit_verdict(diag_row, w.V1_WINDOW_TAP25_LIMITS, w.V2_WINDOW_TAP25_LIMITS)
        self.assertFalse(verdict['original_v1_passed'])
        self.assertTrue(verdict['newer_rule_passed'])
        self.assertTrue(verdict['masked_by_newer_rule'])
        self.assertEqual(
            verdict['original_v1_failures'],
            [dict(metric='max_abs', observed=1.5, limit=1.272735595703125)],
        )

        later_row = dict(max_abs=0.75, rmse=0.04343729247811595, cosine_distance=8.985694781382669e-05)
        ok = w.original_limit_verdict(later_row, w.V1_WINDOW_TAP25_LIMITS, w.V2_WINDOW_TAP25_LIMITS)
        self.assertTrue(ok['original_v1_passed'])
        self.assertTrue(ok['newer_rule_passed'])
        self.assertFalse(ok['masked_by_newer_rule'])
        self.assertEqual(ok['original_v1_failures'], [])

    def test_recurrence_capture_localizes_first_diverging_site_and_kernel_settings(self):
        row0 = dict(max_abs=0.03125, rmse=0.003, cosine_distance=3.7e-6)
        row1_base = dict(max_abs=0.0625, rmse=0.0031, cosine_distance=3.9e-6)
        row1_cand = dict(max_abs=0.0625, rmse=0.0029, cosine_distance=3.4e-6)
        row5_fail = dict(max_abs=1.5, rmse=0.049, cosine_distance=0.00011)
        row5_ok = dict(max_abs=0.75, rmse=0.043, cosine_distance=8.9e-5)

        def make_matrices(r1, tap25_r5):
            out = {}
            for key in w.LAYER_ORDER:
                rows = [dict(row0), dict(r1), dict(row0), dict(row0), dict(row0), dict(row0), dict(row0)]
                limits = dict(max_abs=1.0, rmse=0.5, cosine_distance=0.01)
                if key == 'tap25':
                    rows[5] = dict(tap25_r5)
                    limits = dict(w.V1_WINDOW_TAP25_LIMITS)
                out[key] = dict(rows=rows, gate=dict(limits=limits))
            return out

        baseline = make_matrices(row1_base, row5_ok)
        candidate = make_matrices(row1_cand, row5_fail)
        runtime = dict(
            repo='SceneWorks/muse-glimmer-1.5-30b-candle-q8-v4',
            revision='0237c16133b18089684244e36e506f8c9d8c8c7d',
            config_sha256='4481790db8623f77ef5537dd29b81326a41a059e269a23c74a3d13f412cba86c',
            adapter_digest='sha256:502883fbd922181f4c334a5e6fbb4c9993eea576f7ef16d3768ba0a36479ff57',
            adapter_origin='bf16',
            adapter_base_revision='4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa',
            local_kv='bf16',
            global_kv='bf16',
            layer_residency='resident',
            offload_policy='resident',
            cuda_visibility='GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0',
            cuda_ordinal=0,
            kernel_settings=dict(
                fixed_order_decode=True,
                prefill_projection='cublas_bf16_w8a16',
                decode_projection='block_gemv_fixed_order',
                decode_attention='deterministic_in_place_kv',
                qk_norm_rope='fused_glimmer_rms_rope',
                direct_softmax=False,
                prefill_chunk_size=256,
                workspace_bytes=32 << 20,
            ),
        )
        file_hashes = {'x.bf16': 'a' * 64, 'stock.q.f32le': 'b' * 64}
        capture = w.build_recurrence_capture(
            candidate, file_hashes, runtime,
            baseline_matrices=baseline,
            v2_limits={'tap25': w.V2_WINDOW_TAP25_LIMITS},
        )
        self.assertFalse(capture['original_v1_passed'])
        self.assertEqual(len(capture['failing_rows']), 1)
        self.assertEqual(capture['failing_rows'][0]['matrix'], 'tap25')
        self.assertEqual(capture['failing_rows'][0]['row'], 5)
        self.assertTrue(capture['failing_rows'][0]['masked_by_newer_rule'])
        self.assertTrue(capture['first_diverging_site']['prefill_row0_identical'])
        self.assertEqual(capture['first_diverging_site']['first_diverging']['matrix'], 'tap1')
        self.assertEqual(capture['first_diverging_site']['first_diverging']['row'], 1)
        self.assertTrue(capture['kernel_settings']['recorded'])
        self.assertEqual(capture['kernel_settings']['decode_projection'], 'block_gemv_fixed_order')

        historical = copy.deepcopy(runtime)
        historical.pop('kernel_settings')
        hist_capture = w.build_recurrence_capture(baseline, file_hashes, historical)
        self.assertTrue(hist_capture['original_v1_passed'])
        self.assertFalse(hist_capture['kernel_settings']['recorded'])

        bad_settings = dict(runtime['kernel_settings'], workspace_bytes=16)
        with self.assertRaises(ValueError):
            w.verify_kernel_settings(bad_settings)

    def test_first_diverging_site_prefers_earlier_chronological_row_over_earlier_layer(self):
        row_ok = dict(max_abs=0.03125, rmse=0.003, cosine_distance=3.7e-6)
        row_diff = dict(max_abs=0.0625, rmse=0.004, cosine_distance=4.1e-6)
        baseline = {key: dict(rows=[dict(row_ok), dict(row_ok)]) for key in w.LAYER_ORDER}
        candidate = copy.deepcopy(baseline)
        candidate['tap13']['rows'][0] = dict(row_diff)
        candidate['tap1']['rows'][1] = dict(row_diff)

        result = w.first_diverging_site(baseline, candidate)
        self.assertFalse(result['prefill_row0_identical'])
        self.assertEqual(result['first_diverging']['matrix'], 'tap13')
        self.assertEqual(result['first_diverging']['row'], 0)

        mismatched = copy.deepcopy(baseline)
        mismatched['tap13']['rows'].append(dict(row_ok))
        with self.assertRaises(ValueError):
            w.first_diverging_site(mismatched, copy.deepcopy(mismatched))

    def test_retained_cuda_q8_lora_window_evidence_artifact(self):
        import json
        root = Path(__file__).resolve().parents[2]
        evidence = json.loads((root / w.EVIDENCE_PATH).read_text(encoding='utf-8'))
        w.verify_retained_evidence(evidence)
        for mutate in (
            lambda d: d['diagnostic_evidence'].update(evidence_role='qualifying'),
            lambda d: d['diagnostic_evidence'].update(qualifying=True),
            lambda d: d['later_retained_runs'][0].update(comparable_target_rows=293),
            lambda d: d['later_retained_runs'][1].update(v1_rejected_rows=1),
            lambda d: d['later_retained_runs'][0]['window_tap25_row5'].update(max_abs=1.5),
            lambda d: d['bounded_residual_uncertainty'].update(historical_cause_identified=True),
            lambda d: d['old_vs_new_localization'].update(prefill_row0_identical_all_six_matrices=False),
        ):
            changed = copy.deepcopy(evidence)
            mutate(changed)
            with self.assertRaises(ValueError):
                w.verify_retained_evidence(changed)
