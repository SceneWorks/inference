"""Metadata-only and refusal tests for the independent packed-provider proof route."""
from copy import deepcopy
import hashlib
import io
import zipfile
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import yaml

from scripts.ci import glimmer_quant_native as ctrl
from scripts.ci import glimmer_quant_reference_formats as formats
from scripts.ci import glimmer_quant_reference as oracle
from scripts.ci import glimmer_quant_history as history
from scripts.check_model_inference_policy import automatic_jobs
from scripts.media_campaign_supervisor import canonical, load_policy, runtime_guarded_admission

PLAN_CHILD = 'GLIMMER_PLAN_IMPORT_CHECK'


class NativeQuantTests(unittest.TestCase):
    def test_portable_controller_does_not_import_the_posix_metal_lock(self):
        script = ("import sys; sys.modules['scripts.ci.metal_execution_lock'] = None; "
                  "from scripts.ci import glimmer_quant_native")
        subprocess.run([sys.executable, '-c', script], cwd=ctrl.ROOT, check=True)
        if sys.platform != 'win32':
            from scripts.ci.metal_execution_lock import PROTOCOL
            self.assertEqual(ctrl.METAL_PROTOCOL, PROTOCOL)

    def setUp(self):
        self.source = 'a' * 40
        ref = dict(source_sha='b'*40, run_id=7, run_attempt=1, artifact_id=8, artifact_sha256='c'*64)
        self.request = dict(selection=ctrl.SELECTION, source_sha=self.source, backend='mlx',
                            policy='glimmer-quant-native-mlx-nax-v1', build='mlx_q8', mode='native-bf16kv',
                            download_missing=True, quant_reference=dict(ref, run_id=9), bf16_reference=ref,
                            layer_residency='resident', offload_policy='resident')
        self.manifest = json.loads((ctrl.ROOT / oracle.MODEL_FILES).read_bytes())

    def document(self, request=None):
        request = self.request if request is None else request
        row, policy = ctrl.exact_request(request, self.source)
        model = formats.pinned_model(request['build'], self.manifest)
        return dict(schema=ctrl.SCHEMA, source=dict(revision=self.source, tree='d'*40), request=request,
                    proof=row, model=model, policy=policy, runner=ctrl.runner_for(request),
                    staged_model=ctrl.snapshots.staged_model(request["build"]))

    def test_w4a16_projection_diagnostic_exact_reference_and_nonqualifying_route(self):
        diagnostic = ctrl.w4a16_components
        req = diagnostic.request(self.source)
        doc = self.document(req)
        self.assertIs(ctrl.component_controller(req), diagnostic)
        self.assertEqual(doc['policy'], ctrl.POLICIES['glimmer-quant-native-gpu0-v1'])
        self.assertEqual(len(diagnostic.inventory()), 182)
        self.assertLess(sum(diagnostic.inventory().values()), diagnostic.MAX_SCRATCH)
        for patch in (dict(mode='w4a8-bf16kv'), dict(mode='w4a16-q4kv'), dict(layer_residency='sequential'),
                      dict(offload_policy='sequential'), dict(quant_reference=dict(req['quant_reference'], run_id=1))):
            with self.assertRaises(ValueError):
                self.document(dict(req, **patch))
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_directory(None, doc, None, None, 1, 1)
        self.assertIsNone(ctrl.component_controller(dict(req, policy='glimmer-quant-native-gpu0-v1')))
        with tempfile.TemporaryDirectory() as temporary:
            bits = Path(temporary) / 'bits'
            bits.write_bytes(struct.pack('<4H', 0x3f80, 0xbf80, 0, 0x8000))
            self.assertEqual(diagnostic.predictor_digest(bits), hashlib.sha256(struct.pack('<4f', 1., -1., 0., -0.)).hexdigest())
        diagnostic.verify_metrics(dict(elements=4, differing=1, max_abs=1., rmse=.5), 4)
        with self.assertRaises(ValueError):
            diagnostic.verify_metrics(dict(elements=4, differing=5, max_abs=1., rmse=.5), 4)

    def test_w4a16_prior_failure_requires_exact_assertion_plan_and_upload(self):
        diagnostic = ctrl.w4a16_components
        mark = ('ValueError: '+diagnostic.MISS).encode()
        plan = f'GLIMMER_QUANT_NATIVE_PLAN_SHA256: {diagnostic.PRIOR_PLAN_SHA256}'.encode()
        digest = f"SHA256 digest of uploaded artifact is {diagnostic.PRIOR['artifact_sha256']}".encode()
        upload = f"Final size is 18911 bytes. Artifact ID is {diagnostic.PRIOR['artifact_id']}".encode()
        log = b'\n'.join((b'2026-12-23T17:03:48Z '+mark, plan, digest, upload))
        with mock.patch.object(diagnostic, 'PRIOR_JOB_LOG_BYTES', len(log)), \
             mock.patch.object(diagnostic, 'PRIOR_JOB_LOG_SHA256', hashlib.sha256(log).hexdigest()):
            diagnostic.verify_job_log(log)
            with self.assertRaises(ValueError):
                diagnostic.verify_job_log(log[:-1]+b'x')
        for changed in (log.replace(mark, mark+b' extra'), log.replace(plan, b'wrong plan'),
                        log.replace(digest, b'wrong digest'), log.replace(upload, b'wrong upload'), log+b'\n'+mark):
            with mock.patch.object(diagnostic, 'PRIOR_JOB_LOG_BYTES', len(changed)), \
                 mock.patch.object(diagnostic, 'PRIOR_JOB_LOG_SHA256', hashlib.sha256(changed).hexdigest()):
                with self.assertRaises(ValueError):
                    diagnostic.verify_job_log(changed)

    def test_w4a16_q4_short_diagnostic_distinct_policy_and_bounded_legal_tile(self):
        diagnostic = ctrl.w4a16_q4_components
        req = diagnostic.request(self.source)
        doc = self.document(req)
        self.assertIs(ctrl.component_controller(req), diagnostic)
        self.assertEqual(doc['policy'], ctrl.POLICIES['glimmer-quant-native-gpu1-v1'])
        self.assertEqual(diagnostic.case()['name'], 'short')
        self.assertLess(diagnostic.TOKENS+diagnostic.PREDICTORS-1, 256)
        self.assertEqual(diagnostic.LEGAL+diagnostic.MASKED, diagnostic.HEADS*diagnostic.TOKENS**2)
        self.assertLess(sum(diagnostic.inventory().values()), diagnostic.MAX_SCRATCH)
        self.assertEqual(set(diagnostic.ARMS), {'stock', 'projection-f32', 'probability-before-value'})
        for patch in (dict(mode='w4a16-bf16kv'), dict(mode='w4a8-q4kv'), dict(backend='mlx'), dict(offload_policy='sequential'),
                      dict(quant_reference=dict(req['quant_reference'], run_id=1))):
            with self.assertRaises(ValueError):
                self.document(dict(req, **patch))
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_directory(None, doc, None, None, 1, 1)
        self.assertIsNone(ctrl.component_controller(dict(req, policy='glimmer-quant-native-gpu1-v1')))

    def test_materialization_only_for_explicit_int4_native_or_diagnostic(self):
        req = dict(self.request, policy='glimmer-quant-native-mlx-nax-packed-resident-v1',
                   build='int4', mode='w4a8-bf16kv')
        local = dict(req, materialization='verified-local-int4-v1')
        for mode in formats.MODES['int4']:
            self.assertEqual(self.document(dict(local, mode=mode))['policy'], self.document(req)['policy'])
        rope = self.document(dict(local, policy=ctrl.mlx_rope_components.POLICY))
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_directory(None, rope, None, None, 1, 1)
        for patch in (dict(materialization=None), dict(materialization=True), dict(materialization='local'),
                      dict(path='caller-supplied'), dict(layer_residency='sequential'), dict(offload_policy='sequential'),
                      dict(policy=ctrl.mlx_components.POLICY), dict(policy='glimmer-quant-native-mlx-nax-v1'),
                      dict(policy='glimmer-quant-native-mlx-nax-cv-validation-packed-resident-v1'),
                      dict(policy='glimmer-quant-native-gpu0-v1', backend='candle-cuda'),
                      dict(policy='glimmer-quant-native-mlx-nax-q8-resident-v3', build='mlx_q8', mode='native-bf16kv')):
            with self.assertRaises(ValueError):
                self.document(dict(local, **patch))
        steps = yaml.safe_load((ctrl.ROOT / ctrl.WORKFLOW).read_text(encoding='utf-8'))['jobs']['native']['steps']
        cleanup = steps[-1]
        self.assertIn('--cleanup', cleanup['run'])
        self.assertIn("needs.plan.outputs.local_snapshot == 'true'", cleanup['if'])
        for step in ('proof', 'components', 'failed'):
            self.assertIn(f"steps.{step}.outputs.artifact-id != ''", cleanup['if'])
            upload, = [s for s in steps[:-1] if s.get('id') == step]
            self.assertIn('actions/upload-artifact@', upload['uses'])

    def test_components_exact_cuda_request_cannot_qualify(self):
        for index in (0, 1):
            request = dict(self.request, backend='candle-cuda', build='int4', mode='w4a8-bf16kv',
                           policy=f'glimmer-w4a8-components-gpu{index}-v1')
            doc = self.document(request)
            self.assertEqual(doc['policy'], ctrl.POLICIES[f'glimmer-quant-native-gpu{index}-v1'])
            self.assertTrue(ctrl.components.selected(request))
            for patch in (dict(backend='mlx'), dict(build='candle_q8', mode='native-bf16kv'),
                          dict(mode='w4a16-bf16kv'), dict(mode='w4a8-q4kv'),
                          dict(layer_residency='sequential'), dict(offload_policy='sequential')):
                with self.assertRaises(ValueError):
                    self.document(dict(request, **patch))
            with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                ctrl.verify_child(doc, None, None, None, None, None)
            with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                ctrl.verify_directory(None, doc, None, None, 1, 1)
        workflow = yaml.safe_load((ctrl.ROOT / ctrl.WORKFLOW).read_text(encoding='utf-8'))
        publish = [s for s in workflow['jobs']['native']['steps'] if s.get('name', '').startswith('Publish')]
        self.assertEqual([s['if'] for s in publish], [
            "success() && needs.plan.outputs.softmax == 'true'",
            "needs.plan.outputs.components == 'true' && needs.plan.outputs.nvfp4_components == 'false'",
            "needs.plan.outputs.components == 'true' && needs.plan.outputs.nvfp4_components == 'true'",
            "needs.plan.outputs.components == 'false' && needs.plan.outputs.softmax == 'false'",
            "needs.plan.outputs.mlx_steps == 'true'",
        ])
        self.assertTrue(publish[0]['with']['name'].startswith('glimmer-softmax-components-'))
        for step in publish[1:3]:
            self.assertTrue(step['with']['name'].startswith('${{ needs.plan.outputs.component_stem }}-'))
            self.assertEqual(len(step['with']['path'].splitlines()), 2)
            self.assertNotIn('rows', step['with']['path'])

    def test_mlx_components_exact_resident_tool_only(self):
        comp = ctrl.mlx_components
        req = dict(self.request, policy=comp.POLICY, build='int4', mode='w4a8-bf16kv')
        plan = self.document(req)
        self.assertIs(ctrl.component_controller(req), comp)
        self.assertEqual(plan['policy'], ctrl.MLX_PACKED_POLICY)
        self.assertEqual(len(comp.case()['input_ids']), 724)
        self.assertIn(ctrl.components.SCRIPT, comp.SOURCES)
        self.assertNotIn(ctrl.nvfp4_components.SCRIPT, comp.SOURCES)
        for patch in (dict(mode='w4a8-q4kv'), dict(mode='w4a16-bf16kv'), dict(layer_residency='sequential'),
                      dict(offload_policy='sequential'), dict(backend='candle-cuda'),
                      dict(build='mlx_q8', mode='native-bf16kv')):
            with self.assertRaises(ValueError):
                self.document(dict(req, **patch))
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_child(plan, None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_directory(None, plan, None, None, 1, 1)

    def test_mlx_components_refuse_wrong_metric_or_native_predictor(self):
        comp = ctrl.mlx_components
        self.assertEqual(len(comp.METRICS), 37)
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            import struct
            predictor = struct.pack('<f', 1.) * comp.WIDTH
            (scratch / comp.ADDS).write_bytes(predictor * 4)
            (scratch / comp.TAP).write_bytes(predictor * comp.ROWS)
            (scratch / 'runtime.json').write_bytes(canonical(dict.fromkeys((
                'build mode repo revision load_required_bytes working_room_bytes peak_allocated_bytes '
                'config_sha256 device local_kv global_kv activation layer_residency offload_policy').split())))
            metrics = {}
            for label, width in comp.METRICS.items():
                digest = hashlib.sha256(struct.pack('<f', 1.) * width).hexdigest()
                metrics[label] = dict(elements=width, channel=0, different=0, max_abs=0., rmse=0.,
                                      actual=0., host=0., actual_sha256=digest, host_sha256=digest)
            data = dict(case='tool', position=723, layer=37, kv_rows=724, input_sha256=hashlib.sha256(predictor).hexdigest(), key_sha256='b'*64,
                        value_sha256='c'*64, metrics=metrics)
            path = scratch / 'components.json'
            path.write_bytes(canonical(data))
            self.assertEqual(comp.verify_scratch(scratch), data)
            req = dict(self.request, policy=comp.POLICY, build='int4', mode='w4a8-bf16kv')
            plan = self.document(req)
            with tempfile.TemporaryDirectory() as ref:
                reference = Path(ref)
                changed = bytearray(predictor * comp.ROWS)
                struct.pack_into('<f', changed, 4 * 123, 5.)
                for precision in ('primary', 'shadow'):
                    (reference / f'tool.tap37.{precision}.f32le').write_bytes(changed)
                report = comp.comparison(plan, 'a'*64, reference, scratch)
                self.assertEqual(report['channel'], 123)
                self.assertEqual(report['errors']['max_abs'], 4.)
                self.assertEqual(report['limits']['max_abs'], 0.)
                self.assertFalse(report['accepted'])
                comp.verify_report(plan, report, 'a'*64, reference, scratch)
                report['accepted'] = True
                with self.assertRaisesRegex(ValueError, 'predictor'):
                    comp.verify_report(plan, report, 'a'*64, reference, scratch)
            for patch in (dict(layer=36), dict(kv_rows=723), dict(position=724), dict(case='schema'),
                          dict(metrics=dict(metrics, raw=[])), dict(metrics=dict(metrics, tap=dict(metrics['tap'], actual_sha256='a'*64))),
                          dict(metrics=dict(metrics, q=dict(metrics['q'], max_abs=1.)))):
                path.write_bytes(canonical(dict(data, **patch)))
                with self.assertRaises(ValueError):
                    comp.verify_scratch(scratch)
            path.write_bytes(canonical(data))
            (scratch / comp.TAP).write_bytes(b'x' * len(predictor) * comp.ROWS)
            with self.assertRaisesRegex(ValueError, 'predictor'):
                comp.verify_scratch(scratch)
            (scratch / 'foreign').touch()
            with self.assertRaisesRegex(ValueError, 'inventory'):
                comp.verify_scratch(scratch)

    def test_mlx_rms_diagnostic_requires_original_refs_and_private_snapshot(self):
        self.check_private_w4a8(ctrl.mlx_rms_components)

    def test_mlx_projection_diagnostic_requires_original_refs_and_private_snapshot(self):
        self.check_private_w4a8(ctrl.mlx_projection)

    def test_mlx_vision_only_diagnostic_requires_verified_prior_and_no_teacher_arm(self):
        comp = ctrl.mlx_vision
        self.check_private_w4a8(comp)
        req = self.private_request(comp)
        with self.assertRaises(ValueError):
            ctrl.mlx_projection.validate_request(req)
        with self.assertRaises(ValueError):
            comp.validate_request(dict(req, policy=ctrl.mlx_projection.POLICY))
        for key in ('prior_failure', 'materialization'):
            with self.assertRaises(ValueError):
                self.document({k: v for k, v in req.items() if k != key})
        req['prior_failure']['run_attempt'] += 1
        with self.assertRaises(ValueError):
            self.document(req)
        sizes = comp.inventory()
        self.assertEqual(len(list(comp.stages())), 516)
        self.assertEqual(len(sizes), 24)
        self.assertEqual({p.split('/')[0] for p in sizes}, {'stock', 'device', 'welford'})
        self.assertEqual(sum(sizes.values()) + 16384, 92607784)
        self.assertLess(sum(sizes.values()) + 16384, comp.MAX_SCRATCH)
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp) / "rows"
            scratch.mkdir()
            owner = ctrl.PrivateRows(scratch, comp)
            for arm in comp.ARMS:
                (scratch / arm).mkdir()
                (scratch / arm / 'vision.bin').touch()
            (scratch / 'teacher').mkdir()
            with self.assertRaises(ValueError):
                owner.discard()
            (scratch / 'teacher').rmdir()
            owner.terminal = False
            with self.assertRaisesRegex(ValueError, 'completion'):
                owner.discard()
            self.assertTrue((scratch / 'stock/vision.bin').exists())
            owner.terminal = True
            owner.discard()
            self.assertFalse(scratch.exists())

    def test_mlx_vision_stage_controls_and_counters(self):
        comp = ctrl.mlx_vision
        labels = ('input', 'pre', 'frequencies', 'layer0.q', 'layer0.q_rope', 'features')
        def streams(changed=None):
            files = {}
            for arm in comp.ARMS:
                out = bytearray()
                for name in labels:
                    x = 1.0
                    if (arm, name) in (('device', 'frequencies'), ('welford', 'pre')):
                        x = 2.0
                    if changed and (arm, name) == changed[:2]:
                        x = changed[2]
                    out.extend(comp.HEADER.pack(name.split('.')[-1].encode(), 1))
                    out.extend(struct.pack('<f', x))
                out.extend(comp.TRAILER.pack(*comp.COUNTS[arm]))
                files[arm] = io.BytesIO(out)
            return files
        with mock.patch.object(comp, 'stages', return_value=[(name, 1) for name in labels]):
            report = comp.stage_comparison(streams())
            self.assertEqual(report['first_change'], dict(device='frequencies', welford='pre'))
            self.assertEqual(report['stages']['pre']['vs_stock']['welford'], dict(different=1, max_abs=1.0))
            for mutation in [('device', 'layer0.q', 3), ('welford', 'input', 3), ('welford', 'frequencies', 3),
                             ('stock', 'pre', float('nan'))]:
                with self.assertRaises(ValueError):
                    comp.stage_comparison(streams(mutation))
            for pos in (0, -1):
                files = streams()
                raw = bytearray(files['stock'].getvalue())
                raw[pos] ^= 1
                files['stock'] = io.BytesIO(raw)
                with self.assertRaises(ValueError):
                    comp.stage_comparison(files)

    def test_mlx_vision_report_requires_the_recorded_projection_and_only_original_failure(self):
        comp = ctrl.mlx_vision
        request = self.private_request(comp)
        plan = dict(request=request, projection_control=comp.validate_request(request))
        geometry = ctrl.mlx_projection.case()
        shapes = ctrl.artifact.matrix_shapes(geometry)
        self.assertEqual(sum(n for n, _ in shapes.values()), 38)
        sha = 'd'*64
        fake = {arm: sha for arm in comp.ARMS}
        features = {'stages': {'features': {'sha256': fake}}}
        hashes = {f'image.{key}.native.f32le': sha for key in shapes}
        earlier = hashlib.sha256(canonical(hashes)).hexdigest()
        failures = {'tap25'}
        def compare(_, __, key, shape, ___, arms):
            rows = [dict(within_frozen_limits=True) for _ in range(shape[0])]
            if key in failures:
                rows[0] = dict(within_frozen_limits=False, errors=dict(max_abs=11.))
            return dict(arms={a: dict(sha256=sha, rows=rows) for a in arms}, limits=dict(max_abs=7.039306640625))
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(comp, 'verify_scratch'),
            mock.patch.object(comp, 'stage_comparison', return_value=features),
            mock.patch.object(comp.paired, 'compare_matrix', side_effect=compare) as paired,
            mock.patch.dict(ctrl.mlx_projection.EARLIER, matrices_sha256=earlier),
        ):
            root = Path(tmp)
            for arm in comp.ARMS:
                (root / arm).mkdir()
                (root / arm / 'vision.bin').touch()
            (root / 'runtime.json').touch()
            plan['projection_control'] = comp.validate_request(request)
            report = comp.comparison(plan, sha, root, root)
            self.assertFalse(report['accepted'])
            self.assertEqual(paired.call_count, 14)
            self.assertEqual(set(report['comparisons']), {'device', 'welford'})
            report['accepted'] = True
            with self.assertRaisesRegex(ValueError, 'report differs'):
                comp.verify_report(plan, report, sha, root, root)
            fake['device'] = 'a'*64
            with self.assertRaisesRegex(ValueError, 'features differ'):
                comp.comparison(plan, sha, root, root)
            fake['device'] = sha
            failures.add('tap1')
            with self.assertRaisesRegex(ValueError, 'failure set'):
                comp.comparison(plan, sha, root, root)

    def private_request(self, comp):
        req = dict(self.request, policy=comp.POLICY, build='int4', mode='w4a8-bf16kv',
                   materialization=ctrl.local_int4.POLICY)
        for key, (run, digest) in ctrl.mlx_rms_components.REFERENCE.items():
            req[key] = dict(req[key], run_id=run, artifact_sha256=digest)
        req['quant_reference'].update(artifact_id=17623731206, source_sha='a4e510aa24d74e8b14cc9a9db7ab29c5624908ef')
        req['bf16_reference'].update(artifact_id=17614912489, source_sha='b8025f7f5ead38930859bd1f0ae575ce833af110')
        if comp in (ctrl.mlx_projection, ctrl.mlx_vision):
            req['prior_failure'] = dict(ctrl.mlx_projection.OWNER, artifact_id=1, archive_bytes=1, artifact_sha256='a'*64)
        return req

    def check_private_w4a8(self, comp):
        req = self.private_request(comp)
        plan = self.document(req)
        self.assertIs(ctrl.component_controller(req), comp)
        self.assertEqual(plan['policy'], ctrl.MLX_PACKED_POLICY)
        self.assertIn('scripts/ci/glimmer_w4a8_components.py', comp.SOURCES)
        for patch in (dict(backend='candle-cuda'), dict(build='mlx_q8', mode='native-bf16kv'),
                      dict(mode='w4a8-q4kv'), dict(mode='w4a16-bf16kv'), dict(materialization=None),
                      dict(layer_residency='sequential'), dict(offload_policy='sequential'),
                      dict(quant_reference=self.request['quant_reference']),
                      dict(bf16_reference=self.request['bf16_reference'])):
            with self.assertRaises(ValueError):
                self.document(dict(req, **patch))
        with self.assertRaises(ValueError):
            self.document({k: v for k, v in req.items() if k != 'materialization'})
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_child(plan, None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_directory(None, plan, None, None, 1, 1)

    def test_projection_requires_authentic_prior_failure_archive_and_device(self):
        comp = ctrl.mlx_projection
        req = self.private_request(comp)
        plan = self.document(req)
        source, rid = comp.OWNER['source_sha'], comp.OWNER['run_id']
        body = b'Glimmer MLX FP32 vector RMS reduction and BF16 rounding verified'
        refusal = dict(accepted=False, failure='ValueError', kind=ctrl.SELECTION,
                       run_attempt=1, run_id=rid, source_sha=source)
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as archive:
            archive.writestr('unaccepted.json', canonical(refusal))
            for stage in ('body', 'discovery'):
                for suffix in ('stdout.log', 'stderr.log', 'events.jsonl'):
                    archive.writestr(stage+'.'+suffix, body if (stage, suffix) == ('body', 'stdout.log') else b'')
        raw = data.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        run = dict(id=rid, event='workflow_dispatch', path='.github/workflows/real-weights.yml',
                   head_repository=dict(full_name='SceneWorks/inference'), head_sha=source,
                   run_attempt=1, status='completed', conclusion='failure')
        job = dict(run, id=comp.OWNER['job_id'], run_id=rid, labels=plan['runner'], steps=[
            dict(name='Execute exact MLX proof with independent oracle', conclusion='failure'),
            dict(name="Remove only this attempt's private INT4 snapshot after evidence upload", conclusion='success')])
        item = dict(id=1, expired=False, name=f'glimmer-quant-native-diagnostic-{source}-{rid}-1',
                    workflow_run=run, size_in_bytes=len(raw), digest='sha256:' + sha)
        log = b'ValueError: image.tap25 native row 0: max_abs 11.0 > 7.039306640625'
        req['prior_failure'].update(archive_bytes=len(raw), artifact_sha256=sha)
        prior = comp.validate_request(req)
        log += (f"\nGLIMMER_QUANT_NATIVE_PLAN_SHA256: {prior['plan_sha256']}"
                f"\nSHA256 digest of uploaded artifact is {sha}"
                f"\nFinal size is {len(raw)} bytes. Artifact ID is 1").encode()
        plan.update(reference_files={}, projection_control=prior)
        with (mock.patch.object(comp, 'bind', return_value=prior),
              mock.patch.object(ctrl.bf16, 'api') as api, mock.patch.object(ctrl.native, 'verify_execution') as verify,
              mock.patch.object(ctrl, 'assess_inputs'), mock.patch.object(ctrl, 'verify_loaded_shards') as readers):
            api.side_effect = [run, job, item, raw, log]
            comp.verify_prior(plan)
            verify.assert_called_once()
            readers.assert_called_once()
            for index, changed in enumerate((dict(run, head_sha='b'*40), dict(job, run_attempt=2),
                                             dict(item, expired=True), raw+b'x', log+b'\n'+log)):
                responses = [run, job, item, raw, log]
                responses[index] = changed
                api.side_effect = responses
                with self.assertRaises(ValueError):
                    comp.verify_prior(plan)
            api.side_effect = [run, job, item, raw, log.replace(sha.encode(), b'a'*64)]
            with self.assertRaisesRegex(ValueError, 'artifact upload'):
                comp.verify_prior(plan)
            for failed in (dict(job, conclusion='success'), dict(job, steps=[])):
                api.side_effect = [run, failed, item, raw, log]
                with self.assertRaises(ValueError):
                    comp.verify_prior(plan)
            with self.assertRaises(ValueError):
                comp.verify_prior(dict(plan, projection_control=dict(prior, run_attempt=2)))
        with self.assertRaises(ValueError):
            comp.bind(req, plan['model'], {})
        with self.assertRaises(ValueError):
            self.document(dict(req, quant_reference=dict(req['quant_reference'], artifact_id=9)))

        for change in (dict(source_sha='b'*40), dict(run_attempt=2), dict(job_id=True), dict(run_id=0),
                       dict(artifact_id=False), dict(artifact_sha256='A'*64), dict(archive_bytes=0), dict(extra=True)):
            with self.assertRaises(ValueError):
                self.document(dict(req, prior_failure=dict(req['prior_failure'], **change)))
        for policy in ('glimmer-quant-native-mlx-nax-packed-resident-v1', ctrl.mlx_q8_components.POLICY):
            with self.assertRaises(ValueError):
                self.document(dict(req, policy=policy))
        with self.assertRaises(ValueError):
            self.document({k: v for k, v in req.items() if k != 'prior_failure'})

    def test_private_scratch_cleanup_requires_both_supervised_releases(self):
        plan = self.document(self.private_request(ctrl.mlx_projection))

        def incomplete(command, *args, **kwargs):
            command(None)
            raise RuntimeError('comparison failed')

        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            root = work / 'rows'
            root.mkdir()
            owner = ctrl.PrivateRows(root, ctrl.mlx_projection)
            file = root / 'runtime.json'
            file.write_text('{}', encoding='utf-8')
            with (mock.patch.object(ctrl, 'guarded', side_effect=lambda cmd, *a, **kw: cmd(None)),
                  mock.patch.object(ctrl, 'verify_supervision')):
                owner.supervise(plan, ['proof'], None, work, {}, 'body')
            with mock.patch.object(ctrl, 'guarded', side_effect=incomplete):
                with self.assertRaisesRegex(RuntimeError, 'comparison failed') as seen:
                    owner.supervise(plan, ['compare'], None, work, {}, 'components')
            with mock.patch('sys.stderr', io.StringIO()):
                owner.on_error(seen.exception)
            self.assertTrue(file.exists())
            self.assertIn('completion or release unverified', seen.exception.__notes__[0])
            with self.assertRaisesRegex(ValueError, 'unverified'):
                owner.discard()

    def test_private_scratch_rejects_bad_claim_and_cleans_confirmed_no_child(self):
        plan = self.document(self.private_request(ctrl.mlx_projection))
        for comp in (ctrl.mlx_projection, ctrl.mlx_q8_components, ctrl.w8a16_components):
            with self.subTest(controller=comp.POLICY), tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / 'rows'
                root.mkdir()
                owner = ctrl.PrivateRows(root, comp)
                for name in owner.sizes:
                    path = root / name
                    path.parent.mkdir(exist_ok=True)
                    path.touch()
                uncreated = ctrl.SupervisionError('denied', 'test')
                uncreated.owned_completion = dict(scope='supervisor-no-child-created', creation_attempted=False)

                def denied(command, *args, **kwargs):
                    command(None)
                    raise uncreated

                with mock.patch.object(ctrl, 'guarded', side_effect=denied):
                    with self.assertRaises(ctrl.SupervisionError):
                        owner.supervise(plan, ['proof'], None, root.parent, {}, 'body')
                owner.on_error(uncreated)
                self.assertFalse(root.exists())
                root.mkdir()
                owner = ctrl.PrivateRows(root, comp)
                def no_release(command, *args, **kwargs):
                    command(None)
                    return dict(process={}, device_claim={'post_execution_verified': False})

                with mock.patch.object(ctrl, 'guarded', side_effect=no_release), mock.patch.object(ctrl, 'verify_process'):
                    with self.assertRaisesRegex(ValueError, 'lease'):
                        owner.supervise(plan, ['proof'], None, root.parent, {}, 'body')
                self.assertFalse(owner.terminal)

    def test_private_scratch_preserves_foreign_entry_and_owner_replacement(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'rows'
            root.mkdir()
            owner = ctrl.PrivateRows(root, ctrl.mlx_projection)
            file = root / 'runtime.json'
            file.write_text('{}', encoding='utf-8')
            (root / 'foreign').touch()
            with self.assertRaises(ValueError):
                owner.discard()
            self.assertTrue(file.is_file())
            (root / 'foreign').unlink()
            if sys.platform != 'win32':
                (root / 'teacher').symlink_to(root.parent, target_is_directory=True)
                with self.assertRaises(ValueError):
                    owner.discard()
                (root / 'teacher').unlink()
            root.rename(root.parent / 'old')
            root.mkdir()
            with self.assertRaisesRegex(ValueError, 'owner changed'):
                owner.discard()

    def test_mlx_projection_control_binds_all_predictors_injection_and_original_failure(self):
        comp = ctrl.mlx_projection
        files = comp.inventory()
        self.assertEqual(len(files), 17)
        self.assertLess(sum(files.values()) + 2 * 65536 + 16384, comp.MAX_SCRATCH)
        self.assertEqual(files[comp.INJECTED], 2 * 6656 * 4)
        self.assertEqual(files['stock/image.logits.native.f32le'], 6 * 202048 * 4)
        self.assertTrue(all(k in comp.METRICS for k in ('q.codes', 'q.scale', 'down.codes', 'down.scale',
                                                       'layer0.150.q.codes', 'layer0.151.q.scale')))
        traces = {arm: {'metrics': {key: 1 for key in comp.METRICS}} for arm in comp.ARMS}
        traces['teacher']['metrics']['layer0.150.q.codes'] = 2
        comp.check_text_control(traces)
        traces['teacher']['metrics']['layer0.158.q.codes'] = 2
        with self.assertRaisesRegex(ValueError, 'text row'):
            comp.check_text_control(traces)
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            for arm in comp.ARMS:
                (scratch / arm).mkdir()
                (scratch / arm / 'components.json').write_bytes(b'{}')
            (scratch / 'runtime.json').write_bytes(b'{}')
            for name, size in files.items():
                with (scratch / name).open('xb') as f:
                    f.truncate(size)
            with self.assertRaisesRegex(ValueError, 'runtime'):
                comp.verify_scratch(scratch)
            (scratch / comp.INJECTED).write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'size'):
                comp.verify_scratch(scratch)
            (scratch / 'teacher/components.json').write_bytes(bytes(65537))
            with self.assertRaisesRegex(ValueError, 'unbounded'):
                comp.verify_scratch(scratch)

        arms = {arm: dict(sha256='a'*64, rows=[dict(errors={'max_abs': 11.}, within_frozen_limits=False)])
                for arm in comp.ARMS}
        matrices = {'image.'+k: dict(arms=deepcopy(arms), reference_sha256='b'*64, limits={'max_abs': comp.EARLIER['limit']})
                    for k in comp.artifact.matrix_shapes(comp.case())}
        hashes = {k+'.native.f32le': 'a'*64 for k in matrices}
        with self.assertRaisesRegex(ValueError, 'stock arm'):
            comp.require_control(matrices, 'b'*64)
        with mock.patch.dict(comp.EARLIER, matrices_sha256=hashlib.sha256(canonical(hashes)).hexdigest()):
            comp.require_control(matrices, 'b'*64)
            with self.assertRaisesRegex(ValueError, 'injection'):
                comp.require_control(matrices, 'f'*64)
            for key, arm in [('image.logits', 'stock'), ('image.projection', 'teacher')]:
                changed = deepcopy(matrices)
                changed[key]['arms'][arm]['sha256'] = 'f'*64
                with self.assertRaises(ValueError):
                    comp.require_control(changed, 'b'*64)
            changed = deepcopy(matrices)
            changed['image.tap25']['limits']['max_abs'] = 8.
            with self.assertRaisesRegex(ValueError, 'reproduce'):
                comp.require_control(changed, 'b'*64)
            matrices['image.tap25']['arms']['stock']['rows'][0]['errors']['max_abs'] = 10.
            with self.assertRaisesRegex(ValueError, 'reproduce'):
                comp.require_control(matrices, 'b'*64)

    def test_mlx_rms_bound_closed_normal_arm_and_controls(self):
        comp = ctrl.mlx_rms_components
        files = comp.inventory()
        self.assertEqual(len(files), 41)
        self.assertEqual(sum(files.values()), 42196880)
        self.assertLess(sum(files.values()) + 16384, comp.MAX_SCRATCH)
        digests = {k.removeprefix('stock/'): 'a'*64 for k in files if k.startswith('stock/')}
        with self.assertRaisesRegex(ValueError, 'stock RMS arm'):
            comp.require_baseline(digests)
        with mock.patch.dict(comp.EARLIER, matrices_sha256=hashlib.sha256(canonical(digests)).hexdigest()):
            comp.require_baseline(digests)
            digests['image.projection.native.f32le'] = 'b'*64
            with self.assertRaisesRegex(ValueError, 'stock RMS arm'):
                comp.require_baseline(digests)
        with tempfile.TemporaryDirectory() as temp:
            scratch = Path(temp)
            (scratch / 'runtime.json').write_bytes(b'{}')
            for arm in comp.ARMS:
                (scratch / arm).mkdir()
            for name, size in files.items():
                with (scratch / name).open('xb') as stream:
                    stream.truncate(size)
            comp.verify_scratch(scratch)
            (scratch / 'image.rms.f32le').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'file or size'):
                comp.verify_scratch(scratch)
            (scratch / 'extra').touch()
            with self.assertRaisesRegex(ValueError, 'inventory'):
                comp.verify_scratch(scratch)

    def test_mlx_rms_control_reconstructs_ordered_mean_and_rejects_drift(self):
        comp = ctrl.mlx_rms_components
        # 4096^2 loses all following unit contributions in a serial FP32 sum.
        row = [4096.] + [1.] * 6655
        self.assertEqual(comp.vector_mean(row), 2521.607666015625)
        self.assertNotEqual(comp.vector_mean(row), comp.f32(4096.**2 / len(row)))
        self.assertEqual(comp.vector_mean([1.]*128), 1.)
        with self.assertRaises(ValueError):
            comp.vector_mean([1.]*64)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(
                comp, 'sites', return_value=[(0, 'query', 128, 1.e-5, False)]):
            path = Path(temp) / 'probe'
            planes = struct.pack('<128f', *([1.]*128)) * 3
            path.write_bytes(struct.pack('<2f', 1.e-5, 1.) + planes)
            record, = comp.controls(path)['rows']
            self.assertEqual(record['changed'], 0)
            self.assertEqual(record['vector_vs_host'], 0)
            path.write_bytes(struct.pack('<2f', 1.e-5, 1.25) + planes)
            with self.assertRaisesRegex(ValueError, 'mean'):
                comp.controls(path)

    def test_mlx_rope_diagnostic_exact_resident_tool_route(self):
        comp = ctrl.mlx_rope_components
        req = dict(self.request, policy=comp.POLICY, build='int4', mode='w4a8-bf16kv')
        plan = self.document(req)
        self.assertIs(ctrl.component_controller(req), comp)
        self.assertEqual(plan['policy'], ctrl.MLX_PACKED_POLICY)
        self.assertIn('scripts/ci/glimmer_w4a8_components.py', comp.SOURCES)
        self.assertEqual(comp.CHUNKS, (724, 1, 1, 1, 1, 1))
        self.assertLess(sum(comp.inventory().values()) + 32768, comp.MAX_SCRATCH)
        for patch in (dict(backend='candle-cuda'), dict(build='mlx_q8', mode='native-bf16kv'),
                      dict(mode='w4a8-q4kv'), dict(mode='w4a16-bf16kv'),
                      dict(layer_residency='sequential'), dict(offload_policy='sequential')):
            with self.assertRaises(ValueError):
                self.document(dict(req, **patch))
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_child(plan, None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_directory(None, plan, None, None, 1, 1)

    def test_mlx_rope_diagnostic_preserves_baseline_and_fixed_reference(self):
        comp = ctrl.mlx_rope_components
        req = dict(self.request, policy=comp.POLICY, build='int4', mode='w4a8-bf16kv')
        plan = self.document(req)
        bits = [struct.unpack('<I', struct.pack('<f', 1. / (i+1)))[0] for i in range(64)]
        frequencies = dict(host_bits=bits, device_bits=bits, **{
            key: dict(host_sha256='a'*64, device_sha256='a'*64, changed=0, max_abs=0., first=None)
            for key in ('cos', 'sin')})
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(comp, 'WIDTHS', {'tap37': 2}):
            root = Path(temp)
            scratch, quant = root / 'scratch', root / 'quant-reference'
            scratch.mkdir()
            quant.mkdir()
            (scratch / 'runtime.json').write_bytes(b'{}')
            (scratch / 'frequencies.json').write_bytes(canonical(frequencies))
            native = struct.pack('<2f', 1., 2.) * comp.ROWS
            alternate = struct.pack('<2f', 1., 4.) * comp.ROWS
            for arm, values in [('host', native), ('device', alternate)]:
                folder = scratch / arm
                folder.mkdir()
                (folder / 'tool.tap37.native.f32le').write_bytes(values)
            for precision in ('primary', 'shadow'):
                (quant / f'tool.tap37.{precision}.f32le').write_bytes(alternate)
            report = comp.comparison(plan, 'a'*64, quant, scratch)
            self.assertFalse(report['accepted'])
            self.assertFalse(report['earlier_tap37_reproduced'])
            row = report['matrices']['tap37']['arms']
            self.assertEqual(row['host']['rows'][0]['errors']['max_abs'], 2.)
            self.assertFalse(row['host']['rows'][0]['within_frozen_limits'])
            self.assertTrue(row['device']['rows'][0]['within_frozen_limits'])
            comp.verify_report(plan, report, 'a'*64, quant, scratch)
            with self.assertRaisesRegex(ValueError, 'exact guarded scratch'):
                comp.verify_report(plan, dict(report, accepted=True), 'a'*64, quant, scratch)
            broken = deepcopy(frequencies)
            broken['cos']['changed'] = 1
            (scratch / 'frequencies.json').write_bytes(canonical(broken))
            with self.assertRaisesRegex(ValueError, 'trigonometric comparison'):
                comp.verify_scratch(scratch)

    def test_w8a16_exact_gpu1_window_components_never_qualify(self):
        comp = ctrl.w8a16_components
        req = dict(self.request, backend='candle-cuda', policy=comp.POLICY,
                   build='candle_q8', mode='w8a16-bf16kv', **comp.REFERENCES)
        doc = self.document(req)
        self.assertIs(ctrl.component_controller(req), comp)
        self.assertEqual(doc['policy'], ctrl.POLICIES['glimmer-quant-native-gpu1-v1'])
        self.assertNotIn(comp.POLICY, ctrl.POLICIES)
        self.assertIn(comp.blas.SCRIPT, comp.SOURCES)
        # The kernels of a W8A16 decode step bind this proof. The one they replaced does not.
        kernels = 'crates/kernels/candle-quant-kernels/src/'
        for name in ('block_gemv.cu', 'block_gemv.rs', 'decode_attention.cu', 'decode_attention.rs'):
            self.assertIn(kernels + name, comp.SOURCES)
        self.assertNotIn(kernels + 'moe_gemv.cu', comp.SOURCES)
        for patch in (dict(policy=comp.POLICY.replace('gpu1', 'gpu0')), dict(mode='native-bf16kv'),
                      dict(policy='glimmer-w8a16-components-gpu1-v1'),
                      dict(policy='glimmer-w8a16-components-gpu1-v2'),
                      dict(quant_reference=self.request['quant_reference']),
                      dict(bf16_reference=self.request['bf16_reference']),
                      dict(build='int4', mode='w4a8-bf16kv'), dict(layer_residency='sequential'),
                      dict(offload_policy='sequential'), dict(backend='mlx')):
            with self.assertRaises(ValueError):
                self.document(dict(req, **patch))
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_directory(None, doc, None, None, 1, 1)
        with self.assertRaisesRegex(ValueError, 'cannot qualify'):
            ctrl.verify_child(doc, None, None, None, None, None)
        workflow = (ctrl.ROOT / ctrl.WORKFLOW).read_text(encoding='utf-8')
        self.assertIn(f"'glimmer-w8a16-components' if '{comp.SCRIPT}' in plan['native_files'] "
                      "else 'glimmer-nvfp4-components'", workflow)
        self.assertIn(comp.metrics.SCRIPT, comp.SOURCES)
        self.assertIn(comp.shared.SCRIPT, comp.SOURCES)
        self.assertTrue(all((ctrl.ROOT / name).is_file() for name in comp.SOURCES))
        self.assertEqual(len(comp.case()['input_ids']), 2361)
        self.assertEqual(comp.CHUNKS, [256] * 9 + [57] + [1] * 6)
        self.assertEqual(comp.schedule.static_first(2361, 2048), 58)
        self.assertEqual(sum(comp.TILES), comp.MLP)
        sizes = comp.inventory()
        self.assertEqual(len(sizes), 104)
        self.assertEqual(sum(sizes.values()), 1_439_147_264)
        self.assertEqual(sizes['mlp_gate.tiles'], 319 * 19_968 * 4)
        self.assertEqual(sizes['up.sha256'], 20 * 32)
        self.assertEqual(sizes['up.gemv'], 6 * 19_968 * 4)
        with mock.patch.object(comp, 'MAX_SCRATCH', sum(sizes.values())):
            with self.assertRaisesRegex(ValueError, 'cap'):
                self.document(req)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'window.current'
            folder.mkdir()
            (root / 'runtime.json').write_text('{}', encoding='utf-8')
            encoded = struct.pack('<16I', *comp.CHUNKS) * comp.TEXT_LAYERS
            chunks = folder / 'chunks.u32le'
            chunks.write_bytes(encoded)
            scales = folder / 'up.sha256'
            scales.write_bytes(bytes(640))
            with self.assertRaisesRegex(ValueError, 'inventory'):
                comp.verify_scratch(root)
            with (mock.patch.object(comp, 'inventory', return_value={
                    'chunks.u32le': len(encoded), 'up.sha256': 640}),
                  mock.patch.object(comp.workspace, 'verify_root', return_value=[])):
                self.assertEqual(len(comp.verify_scratch(root)), 3)
                chunks.write_bytes(encoded[:-1] + bytes([1]))
                with self.assertRaisesRegex(ValueError, 'schedule'):
                    comp.verify_scratch(root)
                scales.write_bytes(bytes(639))
                with self.assertRaisesRegex(ValueError, 'wrong-sized'):
                    comp.verify_scratch(root)
            scales.write_bytes(bytes.fromhex('803f00c0'))
            with mock.patch.object(comp, 'PREDICTORS', 1):
                self.assertEqual(comp.bf16_hashes(scales, 1),
                                 tuple(hashlib.sha256(struct.pack('<'+'f'*len(r), *r)).hexdigest()
                                       for r in [(1., -2.), (-2.,)]))

    def test_w8a16_diagnostic_binds_predictors_source_and_same_input(self):
        comp = ctrl.w8a16_components
        doc = self.document(dict(self.request, backend='candle-cuda', policy=comp.POLICY,
                                 build='candle_q8', mode='w8a16-bf16kv', **comp.REFERENCES))
        def measure(n, width):
            def witness(i):
                return dict(row=i, col=0, actual=0., expected=0.)
            return dict(shape=[n, width], actual_sha256='a'*64, expected_sha256='a'*64,
                        actual_predictor_sha256='a'*64, expected_predictor_sha256='a'*64,
                        mismatched_rows=0, mismatched_values=0, first=None, worst=witness(0),
                        max_abs=0., rmse=0., predictor_errors=[0]*7, predictor_max_abs=[0.]*7,
                        predictor_rmse=[0.]*7, predictor_worst=[witness(i) for i in range(n-7, n)])

        report = dict(schema=comp.SCHEMA, accepted=False, plan_sha256='b'*64,
                      device_uuid=doc['policy']['cudaDeviceUuid'], torch='2.11.0+cu130',
                      peak_allocated_bytes=1, peak_reserved_bytes=2, quant_reference_receipt_sha256='a'*64,
                      case_sha256=hashlib.sha256(canonical(comp.case())).hexdigest(), producer={'id': 'v4'},
                      chunks=comp.CHUNKS, scratch={}, layers={}, packed={}, handle={}, workspace={}, logits=measure(7, comp.VOCAB),
                      predictors={str(i): measure(7, comp.HIDDEN) for i in range(52)})
        for i in ('0', '1'):
            report['layers'][i] = {
                group: {key: measure(comp.ROWS, w) for key, w in comp.WIDTHS.items()
                        if key != 'input' or group == 'observed'}
                for group in ('observed', 'same_input', 'same_input_chunked', 'chunk_effect')}
        result = {}
        for name in comp.shared.PROJECTIONS:
            packed = name in comp.PACKED
            result[name] = {dtype: {label: {arm: measure(comp.DIRECT if packed else comp.ROWS, comp.WIDTHS[name])
                                            for arm in ('delta', 'matched', 'full')}
                                    for label in comp.blas.settings(packed)}
                            for dtype in (('bf16', 'fp32') if packed else ('bf16',))}
        report['blas'] = dict(version=130000, settings=comp.blas_settings(), results=result)
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(comp, 'BASELINE', hashlib.sha256(canonical({})).hexdigest()),
              mock.patch.object(comp, 'case', return_value=comp.case()),
              mock.patch.object(comp, 'scratch_hashes', return_value={}),
              mock.patch.object(comp, 'handle', return_value={}),
              mock.patch.object(comp.workspace, 'verify_projections'),
              mock.patch.object(comp.workspace, 'inventory', return_value=comp.workspace.inventory()),
              mock.patch.object(comp, 'bf16_hashes', return_value=('a'*64, 'a'*64)),
              mock.patch.object(comp, 'packed_hashes', return_value={k: ('a'*64, 'a'*64) for k in
                                ('native', 'tiled', 'rounded_native', 'rounded_tiled')}),
              mock.patch.object(ctrl.artifact, 'file_digest', return_value='a'*64),
              mock.patch.object(ctrl.artifact, 'read_json', return_value={'q8_producer_identity': {'id':'v4'}})):
            scratch = Path(tmp)
            folder = scratch / 'window.current'
            folder.mkdir()
            for name in comp.PACKED:
                (folder / f'{name}.sha256').write_bytes(bytes(640))
                report['packed'][name] = dict(tiles='00'*640, **{
                    key: measure(comp.DIRECT, comp.MLP)
                    for key in ('full', 'chunked', 'effect', 'gemv_vs_tiled', 'tiled_vs_chunked', 'rounded')})
            comp.verify_report(doc, report, 'b'*64, Path('quant'), scratch)
            for path, bad in [('accepted', True), ('producer', {}), ('handle', {'math': 0}),
                              ('layers.1.observed.tap.actual_predictor_sha256','0'*64),
                              ('predictors.37.expected_sha256','0'*64), ('packed.mlp_gate.tiles','ff'*640),
                              ('blas.settings.fp32.workspace', []),
                              ('blas.results.q.bf16.single.delta.expected_sha256', '0'*64),
                              ('blas.results.k.bf16.full.matched.expected_predictor_sha256', '0'*64),
                              ('blas.results.mlp_gate.fp32.sgemm.full.actual_sha256', '0'*64),
                              ('blas.results.up.bf16.strided.matched.expected_predictor_sha256', '0'*64),
                              ('blas.results.up.fp32.default_math.delta.expected_sha256', '0'*64),
                              ('packed.up.tiled_vs_chunked.actual_sha256','0'*64),
                              ('packed.up.rounded.actual_predictor_sha256','0'*64),
                              ('layers.0.same_input_chunked.attention.actual_sha256','0'*64)]:
                changed = deepcopy(report)
                node = changed
                *steps, field = path.split('.')
                for step in steps:
                    node = node[step]
                node[field] = bad
                with self.assertRaises(ValueError, msg=path):
                    comp.verify_report(doc, changed, 'b'*64, Path('quant'), scratch)

            # Consistent substitutions used to pass the cross-arm checks.
            for plane in ('layer', 'native', 'tiled', 'rounded'):
                changed = deepcopy(report)
                pack = changed['packed']['up']
                if plane == 'layer':
                    for key in ('observed', 'same_input', 'same_input_chunked'):
                        changed['layers']['0'][key]['attention']['actual_sha256'] = 'b'*64
                elif plane == 'native':
                    for key in ('full', 'chunked', 'gemv_vs_tiled'):
                        pack[key]['actual_predictor_sha256'] = 'b'*64
                elif plane == 'tiled':
                    pack['gemv_vs_tiled']['expected_sha256'] = 'b'*64
                    pack['tiled_vs_chunked']['actual_sha256'] = 'b'*64
                else:
                    pack['rounded']['expected_predictor_sha256'] = 'b'*64
                with self.assertRaisesRegex(ValueError, 'substituted W8A16 operand', msg=plane):
                    comp.verify_report(doc, changed, 'b'*64, Path('quant'), scratch)

    def test_w8a16_native_workspace_inventory_handle_and_restoration(self):
        comp = ctrl.w8a16_components
        ws = comp.workspace
        sizes = ws.inventory()
        self.assertEqual((len(sizes), sum(sizes.values())), (84, 102158592))
        self.assertEqual(sum(comp.inventory().values()) + sum(sizes.values()) + 3*1024 + 16384, 1541325312)
        self.assertEqual(sizes['restored.up.f32'], 57 * 19968 * 4)
        self.assertEqual(sizes['workspace.tool.logits.f32le'], 6 * 202048 * 4)
        self.assertEqual(sizes['stock.window.tap37.f32le'], 7 * 6656 * 4)
        self.assertEqual(list(range(2367))[ws.TAIL], list(range(2304, 2361)))
        self.assertEqual(list(range(319))[ws.TAIL], list(range(256, 313)))
        state = dict(stream='own', config=None, tf32_override=None, math=16, version=120901,
                     workspace_bytes=32 << 20, proof_pool=False, restored=True)
        ws.verify_handle(state)
        ws.verify_handle(dict(state, config=':4096:8', tf32_override='0'))
        for key, bad in [('stream','legacy'), ('config',':16:8'), ('tf32_override','1'), ('math',0),
                         ('version',130000), ('workspace_bytes', 0), ('proof_pool',True),
                         ('restored',False), ('restored',1), ('foreign',True)]:
            with self.assertRaisesRegex(ValueError, 'workspace settings'):
                ws.verify_handle(dict(state, **{key:bad}))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ws, 'inventory', return_value={'stock.x': 4}):
            root = Path(tmp)
            (root / 'runtime.json').write_text('{}', encoding='utf-8')
            (root / 'window.current').mkdir()
            for case in ws.CASES:
                (root / f'{case}.handle.json').write_bytes(canonical(state))
            with self.assertRaisesRegex(ValueError, 'inventory'):
                ws.verify_root(root)
            (root / 'stock.x').write_bytes(bytes(4))
            self.assertEqual(len(ws.verify_root(root)), 4)
            self.assertEqual(comp.handle(root), state)
            (root / 'tool.handle.json').write_bytes(canonical(dict(state, version=120900)))
            with self.assertRaisesRegex(ValueError, 'across cases'):
                comp.handle(root)
            (root / 'stock.x').write_bytes(bytes(5))
            with self.assertRaisesRegex(ValueError, 'wrong-sized'):
                ws.verify_root(root)
        rows = {'stock.short.tap1.f32le':'a'*64, 'stock.o.bf16':'b'*64,
                'restored.short.tap1.f32le':'a'*64, 'restored.o.bf16':'b'*64}
        with mock.patch.object(ws, 'STOCK', hashlib.sha256(canonical({'short.tap1':'a'*64})).hexdigest()):
            ws.verify_baseline(rows)
            rows['restored.o.bf16'] = 'c'*64
            with self.assertRaisesRegex(ValueError, 'restored'):
                ws.verify_baseline(rows)
            rows['restored.o.bf16'] = 'b'*64
            rows['restored.short.tap1.f32le'] = rows['stock.short.tap1.f32le'] = 'd'*64
            with self.assertRaisesRegex(ValueError, 'preserved'):
                ws.verify_baseline(rows)

    def test_w8a16_native_workspace_binds_direct_prefill_and_operand_hashes(self):
        comp = ctrl.w8a16_components
        ws = comp.workspace
        with (tempfile.TemporaryDirectory() as tmp, mock.patch.object(ws,'PLANES',{'up.bf16':1, 'up.f32':1}),
              mock.patch.object(ws.metrics,'verify_metrics')):
            root = Path(tmp)
            (root / 'window.current').mkdir()
            values = struct.pack('<57f', *range(57))
            bits = b''.join(values[i+2:i+4] for i in range(0, len(values), 4))
            (root / 'window.current/0.up').write_bytes(bytes(2304*2)+bits)
            summary = {}
            for suffix, data in [('bf16',bits), ('f32', values)]:
                summary['up.' + suffix] = {}
                for arm in ('stock', 'workspace'):
                    (root / f'{arm}.up.{suffix}').write_bytes(data)
                    summary['up.' + suffix][arm] = {
                        geometry: dict(actual_sha256=hashlib.sha256(values).hexdigest(),
                                       actual_predictor_sha256=hashlib.sha256(values[-4:]).hexdigest(),
                                       expected_sha256='a'*64, expected_predictor_sha256='b'*64)
                        for geometry in ('full','matched')}
            def verify():
                ws.verify_projections(root, summary, comp.widened, comp.round_bf16)
            verify()
            for key in ('actual_sha256','actual_predictor_sha256','expected_sha256','expected_predictor_sha256'):
                row = summary['up.f32']['workspace']['matched']
                old = row[key]
                row[key] = 'c'*64
                with self.assertRaisesRegex(ValueError, 'substituted'):
                    verify()
                row[key] = old
            (root / 'workspace.up.f32').write_bytes(bytes(len(values)))
            with self.assertRaisesRegex(ValueError, 'BF16 cast'):
                verify()
            (root / 'stock.up.bf16').write_bytes(bytes(len(bits)))
            with self.assertRaisesRegex(ValueError, 'actual window prefill'):
                verify()

    def test_native_workspace_preserves_original_numerical_miss_and_hard_refusals(self):
        ws = ctrl.w8a16_components.workspace
        case = {'name': 'window'}
        shape = [7, 6656]
        limits = dict(max_abs=1.)
        miss = 'window.tap37 native row 0: max_abs 5.0 > 1.0'
        files = {f'{arm}.window.tap37.f32le':'a'*64 for arm in ws.ARMS}
        with (mock.patch.object(ws,'cases',return_value=[case]),
              mock.patch.object(ws.raw,'matrix_shapes',return_value={'tap37':shape}),
              mock.patch.object(ws.raw,'analyze_matrix',return_value=(limits,)),
              mock.patch.object(ws.raw,'file_digest',return_value='a'*64),
              mock.patch.object(ws.raw,'verify_native_rows',side_effect=[ValueError(miss),dict(limits=limits)]) as gate,
              mock.patch.object(ws.schedule,'compare',return_value=[])):
            roots = Path('rows'),Path('quant'),Path('bf16')
            matrix = ws.gates(*roots,files)['window.tap37']
            self.assertEqual(matrix['stock']['native_gate'], dict(failure=miss))
            self.assertEqual(matrix['workspace']['native_gate'], dict(limits=limits))
            gate.assert_called_with(Path('rows/workspace.window.tap37.f32le'), roots[1], case,
                                    'tap37', shape, roots[2])
            gate.side_effect = ValueError('wrong shape')
            with self.assertRaisesRegex(ValueError,'wrong shape'):
                ws.gates(*roots,files)
            files['stock.window.tap37.f32le'] = 'b'*64
            with self.assertRaisesRegex(ValueError,'changed workspace matrix'):
                ws.gates(*roots,files)

    def test_w8a16_projection_controls_change_one_variable_and_bind_stock(self):
        comp = ctrl.w8a16_components
        scratch = {'window.current/logits.f32le': 'a'*64}
        with mock.patch.object(comp, 'BASELINE', hashlib.sha256(canonical(scratch)).hexdigest()):
            comp.baseline(dict(scratch, **{'runtime.json': 'b'*64}))
            with self.assertRaisesRegex(ValueError, 'stock trace'):
                comp.baseline({'window.current/logits.f32le': 'b'*64})
        for packed in (False, True):
            settings = list(comp.blas.settings(packed).values())
            self.assertEqual(settings[0], ('cublasGemmStridedBatchedEx', 0, 16, 'chunks'))
            self.assertEqual(settings[-1], ('cublasSgemm_v2' if packed else 'cublasGemmEx',
                                            32 << 20, 0 if packed else 16, 'full'))
            for prev, current in zip(settings, settings[1:]):
                self.assertEqual(sum(x != y for x,y in zip(prev,current)), 1)
            if not packed:
                self.assertTrue(all(mode == 16 for _, _, mode, _ in settings))

    def test_w8a16_projection_api_layout_without_cuda(self):
        # Verify scalar and stride arguments only. No library call or tensor allocation.
        b = ctrl.w8a16_components.blas
        def operand(shape, ptr):
            return SimpleNamespace(shape=shape, data_ptr=lambda:ptr)
        for api, packed in [(b.STRIDED, True), (b.STRIDED, False), (b.SINGLE, False),
                            (b.SINGLE, True), (b.FP32, True)]:
            k, m, n = 6656, (1024 if packed else 256), 57
            with mock.patch.object(b, '_call') as call:
                b._gemm(None, 'handle', api, operand((n,k), 1), operand((m,k), 2), operand((n,m), 3), packed)
            _, name, types, *args = call.call_args.args
            self.assertEqual(len(types),len(args))
            self.assertEqual(name,api)
            self.assertEqual(args[:6], ['handle',1,0,m,n,k])
            dtype = 0 if packed else 14
            if api == b.STRIDED:
                self.assertEqual(args[7:15], [2,dtype,k,m*k,1,dtype,k,n*k])
                self.assertEqual(args[16:], [3,dtype,m,n*m,1,68,99])
            elif api == b.SINGLE:
                self.assertEqual(args[7:13], [2,dtype,k,1,dtype,k])
                self.assertEqual(args[14:], [3,dtype,m,68,99])
            else:
                self.assertEqual(args[7:11], [2,k,1,k])
                self.assertEqual(args[12:], [3,m])

    def test_w8a16_native_hash_replay_reorders_tiles_and_substitutes_only_decode(self):
        comp = ctrl.w8a16_components
        self.assertEqual(comp.round_bf16(struct.pack('<II', 0x3f808000, 0x3f818000)),
                         struct.pack('<II', 0x3f800000, 0x3f820000))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(
                comp, MLP=3, TILES=[2, 1], ROWS=8, PREDICTORS=3, CAPTURE=[2, 2, 1, 1]):
            folder = Path(tmp)
            rows = [[3*i+j for j in range(3)] for i in range(8)]
            def encode(items):
                return b''.join(struct.pack('<f', value) for r in items for value in r)
            def pair(items):
                return tuple(hashlib.sha256(encode(r)).hexdigest() for r in (items, items[-3:]))
            native = rows[:2] + rows[4:]
            tiled = deepcopy(native)
            tiled[-1][1] = 42
            (folder / 'up.tiles').write_bytes(b''.join(
                encode([r[a:b] for r in chunk])
                for chunk in (tiled[:2], tiled[2:4], tiled[4:5], tiled[5:])
                for a, b in ((0, 2), (2, 3))))
            (folder / 'up.gemv').write_bytes(encode(native[-2:]))
            raw = encode(rows)
            (folder / '0.up').write_bytes(b''.join(raw[i:i+2] for i in range(2, len(raw), 4)))
            self.assertEqual(comp.packed_hashes(folder, 'up'), dict(
                native=pair(native), tiled=pair(tiled), rounded_native=pair(native), rounded_tiled=pair(tiled)))
            (folder / 'up.gemv').write_bytes(encode(tiled[-2:]))
            with self.assertRaisesRegex(ValueError, 'does not round'):
                comp.packed_hashes(folder, 'up')

    def test_nvfp4_component_policy_and_bounded_geometry(self):
        comp = ctrl.nvfp4_components
        for i in (0, 1):
            request = dict(self.request, backend='candle-cuda', build='nvfp4', mode='mixed-bf16kv',
                           policy=f'glimmer-nvfp4-components-gpu{i}-v1')
            doc = self.document(request)
            self.assertIs(ctrl.component_controller(request), comp)
            self.assertEqual(doc['policy'], ctrl.POLICIES[f'glimmer-quant-native-gpu{i}-v1'])
            for patch in (dict(backend='mlx'), dict(build='int4', mode='w4a8-bf16kv'),
                          dict(mode='mixed-nvfp4kv'), dict(layer_residency='sequential'),
                          dict(offload_policy='sequential')):
                with self.assertRaises(ValueError):
                    self.document(dict(request, **patch))
            with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                ctrl.verify_child(doc, None, None, None, None, None)
            with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                ctrl.verify_directory(None, doc, None, None, 1, 1)
        self.assertIsNone(ctrl.component_controller(self.request))
        self.assertEqual(comp.case()['position_ids'], list(range(215)))
        self.assertEqual((len(comp.case()['input_ids']), len(comp.case()['forced_ids'])), (206, 9))
        sizes = comp.inventory()
        self.assertEqual(len([k for k in sizes if '/predictor.' in k]), 52)
        self.assertEqual(sizes['schema.current/37.mlp_gate.codes'], 215 * 6656 // 2)
        self.assertEqual(sizes['schema.current/37.down.scales'], 215 * 19968 // 16)
        self.assertLess(sum(comp.inventory(215).values()) + 16384, comp.MAX_SCRATCH)
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            with self.assertRaises(ValueError):
                comp.verify_scratch(scratch)
            directory = scratch / 'schema.current'
            directory.mkdir()
            path = directory / 'chunks.u32le'
            row = [206] + [1] * 9
            encoded = struct.pack('<10I', *row)
            path.write_bytes(encoded * comp.TEXT_LAYERS)
            self.assertEqual(comp.chunk_schedule(scratch), row)
            path.write_bytes(encoded * (comp.TEXT_LAYERS - 1) + struct.pack('<10I', 205, *([1] * 8), 2))
            with self.assertRaisesRegex(ValueError, 'different layer chunks'):
                comp.chunk_schedule(scratch)
            path.write_bytes(struct.pack('<10I', 205, *([1] * 8), 2) * comp.TEXT_LAYERS)
            with self.assertRaisesRegex(ValueError, 'wrong native prompt/forced schedule'):
                comp.chunk_schedule(scratch)
            path.write_bytes(encoded)
            with self.assertRaisesRegex(ValueError, 'byte length'):
                comp.chunk_schedule(scratch)

    def test_nvfp4_chunked_reference_scopes_and_restores_schedule(self):
        calls = []

        class Rows:
            def __init__(self, n):
                self.shape = (n, 6656)

            def split(self, lengths, dim):
                assert dim == 0
                if isinstance(lengths, int):
                    lengths = [lengths] * self.shape[0]
                return [Rows(n) for n in lengths]

        def linear(x, w, b):
            calls.append(('linear', x.shape[0], w, b))
            return x

        def rms(x, eps, weight, offset):
            calls.append(('rms', x.shape[0], eps, weight, offset))
            return x

        attention = object()
        module = SimpleNamespace(torch=SimpleNamespace(cat=lambda rows, dim: [x.shape[0] for x in rows]),
                                 F=SimpleNamespace(linear=linear), rms=rms, causal_attention=attention)
        chunks = [206] + [1] * 9
        with self.assertRaisesRegex(ValueError, 'foreign independent'):
            with ctrl.nvfp4_components.schedule.chunked_reference(module, chunks, 10):
                self.assertEqual(module.F.linear(Rows(215), 'w', 'b'), chunks)
                self.assertEqual(module.rms(Rows(10), 1e-5, 'w', 1), [1] * 10)
                self.assertIsNot(module.causal_attention, attention)
                module.F.linear(Rows(214), 'w', 'b')
        self.assertIs(module.F.linear, linear)
        self.assertIs(module.rms, rms)
        self.assertIs(module.causal_attention, attention)
        self.assertEqual(len(calls), 20)

    def test_nvfp4_diagnostic_binds_pack_and_all_predictor_rows(self):
        comp = ctrl.nvfp4_components
        request = dict(self.request, backend='candle-cuda', build='nvfp4', mode='mixed-bf16kv',
                       policy='glimmer-nvfp4-components-gpu1-v1')
        plan = self.document(request)
        frozen = comp.case()
        scratch_hashes = dict(runtime='e'*64)
        scalar_bits = {}
        globals_ = '0000803f' * 2

        def metrics(n, width, actual='b', expected='c'):
            def witness(row):
                return dict(row=row, col=0, actual=0., expected=0.)
            return dict(shape=[n, width], actual_sha256=actual*64, expected_sha256=expected*64,
                        actual_predictor_sha256=actual*64, expected_predictor_sha256=expected*64,
                        mismatched_rows=0, mismatched_values=0, first=None, worst=witness(0),
                        max_abs=0., rmse=0., predictor_errors=[0]*comp.PREDICTORS,
                        predictor_max_abs=[0.]*comp.PREDICTORS, predictor_rmse=[0.]*comp.PREDICTORS,
                        predictor_worst=[witness(i) for i in range(n-comp.PREDICTORS, n)])

        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            folder = scratch / 'schema.current'
            folder.mkdir()
            chunks = [206] + [1] * 9
            (folder / 'chunks.u32le').write_bytes(struct.pack('<10I', *chunks) * comp.TEXT_LAYERS)
            report = dict(schema=comp.SCHEMA, accepted=False, plan_sha256='a'*64,
                          torch='2.11.0+cu130', device_uuid=plan['policy']['cudaDeviceUuid'],
                          peak_allocated_bytes=4, peak_reserved_bytes=8,
                          case_sha256=hashlib.sha256(canonical(frozen)).hexdigest(),
                          quant_reference_receipt_sha256='c'*64,
                          sealed={key: 'c'*64 for key in comp.SEALED}, scratch=scratch_hashes,
                          predictors={str(i): metrics(comp.PREDICTORS, comp.TEXT_WIDTH)
                                      for i in range(comp.TEXT_LAYERS)}, layers={}, chunks=chunks,
                          chunked_predictors={str(i): {
                              'native_vs_chunked': metrics(comp.PREDICTORS, comp.TEXT_WIDTH, 'b', 'd'),
                              'chunked_vs_full': metrics(comp.PREDICTORS, comp.TEXT_WIDTH, 'd', 'c')}
                              for i in range(comp.TEXT_LAYERS)},
                          chunked_logits=metrics(comp.PREDICTORS, 202048, 'd', 'c'),
                          layer0_rms_reductions={})
            for i in comp.LAYERS:
                layer = dict(observed={key: metrics(comp.ROWS, width) for key, width in comp.WIDTHS.items()},
                             same_input={key: metrics(comp.ROWS, width) for key, width in comp.WIDTHS.items()
                                         if key != 'input'}, packs={},
                             same_input_chunked={key: metrics(comp.ROWS, width, 'b', 'd')
                                                 for key, width in comp.WIDTHS.items() if key != 'input'},
                             chunk_effect={key: metrics(comp.ROWS, width, 'd', 'c')
                                           for key, width in comp.WIDTHS.items() if key != 'input'})
                for name, k in comp.PACKS.items():
                    (folder / f'{i}.{name}.globals').write_bytes(bytes.fromhex(globals_))
                    scalar_bits.update({key: '0000803f' for key in comp.scalar_keys(i, name)})
                    layer['packs'][name] = dict(globals=globals_, codes=metrics(comp.ROWS, k),
                                                scales=metrics(comp.ROWS, k//16),
                                                same_packed_projection=metrics(comp.ROWS, comp.WIDTHS[name]))
                report['layers'][str(i)] = layer
            for _, after, _ in comp.shared.RMS:
                width = comp.WIDTHS[after]
                groups = width//128 if after in ('q_norm', 'k_norm') else 1
                report['layer0_rms_reductions'][after] = {
                    'native_vs_vendor': metrics(comp.ROWS, width, 'b', 'd'),
                    'native_vs_vector': metrics(comp.ROWS, width, 'b', 'f'),
                    'vendor_vs_full': metrics(comp.ROWS, width, 'd', 'c'),
                    'vendor_mean_mul_vs_full': metrics(comp.ROWS, width, 'e', 'c'),
                    'vector_vs_full': metrics(comp.ROWS, width, 'f', 'c'),
                    'mean_factor_effect': metrics(comp.ROWS, groups),
                    'sum_order_effect': metrics(comp.ROWS, groups),
                }
            with mock.patch.object(comp, 'case', return_value=frozen), \
                    mock.patch.object(comp, 'scratch_hashes', return_value=scratch_hashes), \
                    mock.patch.object(ctrl.artifact, 'file_digest', return_value='c'*64), \
                    mock.patch.object(ctrl.artifact, 'read_json', return_value={'nvfp4_scalar_bits': scalar_bits}):
                comp.verify_report(plan, report, 'a'*64, Path('quant'), scratch)
                for mutation in ('accepted', 'predictor', 'pack_globals', 'pack_projection', 'tap',
                                 'chunks', 'chunked_predictor', 'chunked_component', 'rms_probe', 'rms_vector'):
                    changed = deepcopy(report)
                    if mutation == 'accepted':
                        changed['accepted'] = True
                    elif mutation == 'predictor':
                        del changed['predictors']['51']
                    elif mutation == 'pack_globals':
                        changed['layers']['37']['packs']['down']['globals'] = '0'*16
                    elif mutation == 'pack_projection':
                        changed['layers']['37']['packs']['down']['same_packed_projection']['actual_sha256'] = 'd'*64
                    elif mutation == 'tap':
                        changed['layers']['37']['observed']['tap']['expected_predictor_sha256'] = 'd'*64
                    elif mutation == 'chunks':
                        changed['chunks'][0] -= 1
                    elif mutation == 'chunked_predictor':
                        changed['chunked_predictors']['37']['chunked_vs_full']['expected_sha256'] = '0'*64
                    elif mutation == 'chunked_component':
                        changed['layers']['37']['same_input_chunked']['norm']['actual_sha256'] = '0'*64
                    elif mutation == 'rms_probe':
                        changed['layer0_rms_reductions']['norm']['vendor_vs_full']['actual_sha256'] = '0'*64
                    else:
                        changed['layer0_rms_reductions']['norm']['native_vs_vector']['expected_sha256'] = '0'*64
                    with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                        comp.verify_report(plan, changed, 'a'*64, Path('quant'), scratch)

    @mock.patch.object(ctrl.artifact, 'file_digest', return_value='c' * 64)
    def test_component_report_binds_both_arms_to_same_teacher(self, _digest):
        comp = ctrl.components
        request = dict(self.request, backend='candle-cuda', build='int4', mode='w4a8-bf16kv',
                       policy='glimmer-w4a8-components-gpu0-v1')
        plan = self.document(request)
        report = dict(schema=comp.SCHEMA, accepted=False, plan_sha256='a'*64, torch='2.11.0+cu130',
                      peak_allocated_bytes=4, peak_reserved_bytes=8,
                      device_uuid=plan['policy']['cudaDeviceUuid'], cases={})
        for name, case in comp.cases().items():
            count = 1 + len(case['forced_ids'])
            observed = {key: dict(shape=[len(case['position_ids']), width], actual_sha256='b'*64,
                                  actual_predictor_sha256='b'*64, expected_predictor_sha256='c'*64,
                                  expected_sha256='c'*64, mismatched_rows=1, mismatched_values=1,
                                  predictor_errors=[0]*count, predictor_max_abs=[0]*count, rmse=.1, max_abs=.2)
                        for key, width in comp.WIDTHS.items()}
            same = {k:v for k,v in observed.items() if k != 'input'}
            report['cases'][name] = {arm:[dict(observed=deepcopy(observed), same_input=deepcopy(same))
                                         for _ in range(2)] for arm in comp.ARMS}
        comp.verify_report(plan, report, 'a'*64, Path('quant'))
        with self.assertRaises(ValueError):
            comp.verify_report(plan, dict(report, accepted=True), 'a'*64, Path('quant'))
        bad = deepcopy(report)
        bad['cases']['tool']['current'][1]['observed']['tap']['expected_predictor_sha256'] = 'd'*64
        with self.assertRaisesRegex(ValueError, 'sealed tap1'):
            comp.verify_report(plan, bad, 'a'*64, Path('quant'))
        bad = deepcopy(report)
        bad['cases']['short']['rsqrt'][0]['observed']['q']['predictor_errors'][0] = 4097
        with self.assertRaisesRegex(ValueError, 'operands'):
            comp.verify_report(plan, bad, 'a'*64, Path('quant'))
        report['cases']['tool']['rsqrt'][1]['observed']['tap']['expected_sha256'] = 'd'*64
        with self.assertRaisesRegex(ValueError, 'operands'):
            comp.verify_report(plan, report, 'a'*64, Path('quant'))

    def test_components_bound_and_validate_exact_scratch(self):
        comp = ctrl.components
        cases = comp.cases()
        self.assertEqual({n:len(c['position_ids']) for n,c in cases.items()},
                         {'short':161, 'image':164, 'tool':729})
        self.assertEqual(sum(comp.WIDTHS.values()) * sum(len(c['position_ids']) for c in cases.values()) * 8,
                         1_282_212_080)
        # Exercise exact directory membership and refusal with small metadata fixtures.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(comp, 'cases', return_value={
                'short': dict(position_ids=[0, 1])}), mock.patch.object(comp, 'WIDTHS', {'tap': 4}):
            root = Path(tmp)
            (root / 'runtime.json').touch()
            for arm in comp.ARMS:
                folder = root / ('short.' + arm)
                folder.mkdir()
                for i in range(2):
                    (folder / f'{i}.tap').write_bytes(bytes(16))
            comp.verify_scratch(root)
            (folder / '1.tap').write_bytes(bytes(15))
            with self.assertRaisesRegex(ValueError, 'wrong-sized'):
                comp.verify_scratch(root)
            (folder / '1.tap').unlink()
            with self.assertRaisesRegex(ValueError, 'directory'):
                comp.verify_scratch(root)

    def test_packed_resident_mlx_policy_preserves_route_and_refuses_staging(self):
        for route in ('nax', 'nax-cv-validation'):
            for build in ('mlx_q8', 'int4'):
                for mode in formats.MODES[build]:
                    suffix, wrong, cap = (('q8-resident-v3','packed-resident-v1',66) if build=='mlx_q8'
                                          else ('packed-resident-v1','q8-resident-v3',56))
                    request = dict(self.request, build=build, mode=mode,
                                   policy=f'glimmer-quant-native-mlx-{route}-{suffix}')
                    _, policy = ctrl.exact_request(request, self.source)
                    self.assertEqual(policy, dict(ctrl.MLX_POLICY, childFootprintCapBytes=cap << 30))
                    self.assertEqual(ctrl.runner_for(request),
                                     ctrl.runner_for(dict(request, policy=f'glimmer-quant-native-mlx-{route}-v1')))
                    for change in (dict(layer_residency='sequential'), dict(offload_policy='sequential'),
                                   dict(backend='candle-cuda'), dict(build='bf16'),
                                   dict(policy=f'glimmer-quant-native-mlx-{route}-{wrong}')):
                        with self.assertRaises(ValueError):
                            ctrl.exact_request(dict(request, **change), self.source)

    def test_exact_backend_mode_policy_matrix_and_refusals(self):
        for backend, policy, builds in [
            ('mlx', 'glimmer-quant-native-mlx-nax-v1', ['mlx_q8','int4']),
            ('candle-cuda', 'glimmer-quant-native-gpu0-v1', ['candle_q8','int4','nvfp4']),
            ('candle-cuda', 'glimmer-quant-native-gpu1-v1', ['candle_q8','int4','nvfp4']),
        ]:
            for build, modes in formats.MODES.items():
                for mode in modes:
                    request = dict(self.request, backend=backend, policy=policy, build=build, mode=mode)
                    with self.subTest(backend=backend, build=build, mode=mode, policy=policy):
                        if build in builds:
                            ctrl.exact_request(request, self.source)
                        else:
                            with self.assertRaises(ValueError):
                                ctrl.exact_request(request, self.source)
        for prior in ('native-bf16kv', 'w8a8-bf16kv'):
            with self.assertRaises(ValueError):
                ctrl.exact_request(dict(self.request, backend='candle-cuda', build='candle_q8', mode=prior,
                                        policy='glimmer-quant-native-gpu0-v1'), self.source)
        for changed in (dict(selection='all'),dict(backend='candle-cpu'),dict(policy='unbounded'),dict(policy=[]),
                        dict(source_sha='main'),dict(build='bf16'),dict(mode='mixed-nvfp4kv'),dict(download_missing=1),
                        dict(layer_residency='auto'),dict(offload_policy=False),dict(extra=True),
                        dict(quant_reference=dict(self.request['quant_reference'], artifact_id=True)),
                        dict(bf16_reference=dict(self.request['bf16_reference'], run_attempt=0))):
            with self.subTest(change=changed), self.assertRaises(ValueError):
                ctrl.exact_request(dict(self.request, **changed), self.source)

    def test_staged_policy_and_explicit_cv_runner_preserve_admission(self):
        for route in ('nax', 'nax-cv-validation'):
            prefix = f'glimmer-quant-native-mlx-{route}'
            q8 = dict(self.request, layer_residency='sequential', offload_policy='sequential',
                      policy=prefix+'-q8-staged-v3')
            _, policy = ctrl.exact_request(q8, self.source)
            self.assertEqual(policy, dict(ctrl.MLX_STAGED_POLICY, childFootprintCapBytes=34 << 30))
            self.assertEqual(ctrl.runner_for(q8), ctrl.runner_for(dict(q8, policy=prefix+'-v1')))
            for change in (dict(policy=prefix+'-staged-v1'), dict(layer_residency='resident'),
                           dict(offload_policy='resident'), dict(build='int4', mode='w4a8-q4kv')):
                with self.assertRaises(ValueError):
                    ctrl.exact_request(dict(q8, **change), self.source)
            with self.assertRaises(ValueError):
                ctrl.exact_request(dict(self.request, policy=prefix+'-q8-resident-v2'), self.source)
        staged = dict(self.request, layer_residency='sequential', offload_policy='sequential',
                      build='int4', mode='w4a8-q4kv', policy='glimmer-quant-native-mlx-nax-cv-validation-staged-v1')
        row, policy = ctrl.exact_request(staged, self.source)
        self.assertEqual(row['backend'], 'mlx')
        self.assertEqual(policy['childFootprintCapBytes'], 32*1024**3)
        self.assertEqual(policy['hostFreeReserveBytes'], 8*1024**3)
        self.assertEqual(policy['deadlineSeconds'], 18000)
        self.assertIn('cv-validation', ctrl.runner_for(staged))
        self.assertIn('real-weights', ctrl.runner_for(staged))
        self.assertNotIn('cv-validation', ctrl.runner_for(self.request))
        for key in ('layer_residency', 'offload_policy'):
            with self.assertRaises(ValueError):
                ctrl.exact_request(dict(staged, **{key:'resident'}), self.source)
        with self.assertRaises(ValueError):
            ctrl.exact_request(dict(staged, backend='candle-cuda', build='int4', mode='w4a8-q4kv',
                                    policy='glimmer-quant-native-gpu1-v1', offload_policy='resident'), self.source)

    def test_separate_route_and_unchanged_independent_oracle_route(self):
        text = (ctrl.ROOT / ctrl.CALLER).read_text(encoding='utf-8')
        before = subprocess.check_output(['git','show','a4e510aa24d74e8b14cc9a9db7ab29c5624908ef:'+ctrl.CALLER], cwd=ctrl.ROOT, text=True)
        self.assertEqual(oracle.caller_route_fragment(before), oracle.caller_route_fragment(text))
        self.assertIn(ctrl.SELECTION, ctrl.caller_fragment(text)['profile'])
        for modified in (text.replace('request: ${{ inputs.glimmer_quant_native_request }}','request: ${{ inputs.glimmer_quant_reference_request }}'),
                         text.replace("github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-quant-native' &&", "github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-q8' &&"),
                         text.replace('uses: ./.github/workflows/glimmer-quant-native.yml','uses: ./.github/workflows/model-inference-proofs.yml')):
            with self.assertRaises(ValueError):
                ctrl.caller_fragment(modified)
        caller = yaml.safe_load(text)
        workflow = yaml.safe_load((ctrl.ROOT / ctrl.WORKFLOW).read_text(encoding='utf-8'))
        self.assertEqual(set(workflow[True]), {'workflow_call'})
        self.assertLessEqual(len(caller[True]['workflow_dispatch']['inputs']),25)
        selected = automatic_jobs(caller, 'workflow_dispatch', {'inputs.profile': {ctrl.SELECTION}})
        self.assertEqual({job for job, runs in selected.items() if runs}, {'validate-selection',ctrl.SELECTION})
        for event in ('push','pull_request','schedule'):
            self.assertFalse(automatic_jobs(caller,event).get(ctrl.SELECTION,True))
        self.assertNotIn('concurrency',workflow)
        self.assertEqual(workflow['jobs']['native']['runs-on'],'${{ fromJSON(needs.plan.outputs.runner) }}')
        native_job = workflow['jobs']['native']
        self.assertNotIn('MODEL_PROOF_RUNNER_ENVIRONMENT', native_job.get('env', {}))
        executions = [step for step in native_job['steps'] if step.get('name', '').startswith('Execute exact')]
        self.assertEqual(len(executions), 2)
        for step in executions:
            self.assertEqual(step['env']['MODEL_PROOF_RUNNER_ENVIRONMENT'], '${{ runner.environment }}')
        self.assertTrue(all(job['if']=="github.event_name == 'workflow_dispatch'" for job in workflow['jobs'].values()))
        generic = json.loads((ctrl.ROOT / 'scripts/ci/model-inference-proofs.json').read_text(encoding='utf-8'))
        registered = {row['fqn'] for row in ctrl.registry()}
        self.assertFalse(registered.intersection(row['fqn'] for row in generic))

    def test_plan_binds_exact_source_and_artifact_without_model_imports_or_staging(self):
        source = dict(revision=self.source, tree='d'*40)
        model = formats.pinned_model(self.request['build'], self.manifest)
        with mock.patch.object(ctrl.native,'repository_identity',return_value=source), \
                mock.patch.object(ctrl.bf16,'verify_ancestry') as bf16, \
                mock.patch.object(history,'verify_ancestry',return_value={'receipt':'f'*64}) as ancestry, \
                mock.patch.object(ctrl.oracle,'closure',return_value=({'receipt':'f'*64},model)), \
                mock.patch.object(ctrl.oracle,'stage') as stage:
            # Isolated controller branch intentionally gets backend test functions only when merged.
            result = ctrl.plan(self.request,self.source)
            bf16.assert_called_once_with(self.request['bf16_reference']['source_sha'],self.source)
            ancestry.assert_called_once_with(self.request['quant_reference'],'mlx_q8','native-bf16kv',self.source,{'receipt':'f'*64})
            stage.assert_not_called()
            self.assertEqual(result['model'],model)
            self.assertEqual(result['staged_model'],model)
            self.assertEqual(result['native_files'][ctrl.snapshots.SUPPLEMENT],ctrl.snapshots.SUPPLEMENT_SHA256)
            self.assertEqual(result['native_files'][ctrl.artifact.HISTORY],ctrl.digest(ctrl.ROOT / ctrl.artifact.HISTORY))
            self.assertEqual(result['policy'],ctrl.MLX_POLICY)
        if PLAN_CHILD in os.environ:
            for name in ('torch','numpy','safetensors','mlx'):
                self.assertNotIn(name,sys.modules)
            return
        # Another test module may load numpy into this process, so the import check needs its own.
        subprocess.run([sys.executable,'-m','unittest',
                        'scripts.tests.test_glimmer_quant_native.NativeQuantTests.'+self._testMethodName],
                       cwd=ctrl.ROOT,env=os.environ|{PLAN_CHILD:'1'},check=True,capture_output=True)

    def runtime(self, doc):
        request, model = doc['request'], doc['model']
        result = dict(build=request['build'], mode=request['mode'], repo=model['repo'], revision=model['revision'],
                      config_sha256=model['sha256']['config.json'], device=doc['proof']['expected_devices'][0],
                      local_kv='bf16', global_kv='bf16', activation=request['mode'].split('-')[0],
                      layer_residency=request['layer_residency'],offload_policy=request['offload_policy'])
        if request['backend']=='mlx':
            result.update(load_required_bytes=20*1024**3,working_room_bytes=1*1024**3,peak_allocated_bytes=28*1024**3)
        else:
            result.update(host_required_bytes=8*1024**3,device_required_bytes=24*1024**3,
                          cuda_ordinal=0,cuda_visibility=doc['policy']['cudaDeviceUuid'])
        return result

    def generation(self):
        return dict(case='short',text='OK',token_ids=[4,5],finish_reason='stop',done_events=1,
                    prompt_tokens=32,generated_tokens=2,target_forwards=2,
                    long_prompt_tokens=17161,long_generated_tokens=16,long_text='Complete reply',long_finish_reason='stop')

    def test_runtime_mutations_and_wrong_generation_refused(self):
        document=self.document()
        runtime, generation=self.runtime(document),self.generation()
        ctrl.verify_runtime(document,runtime,generation)
        for change in (dict(global_kv='q4'),dict(activation='w4a8'),dict(build='bf16'),dict(revision='x'),dict(offload_policy='sequential'),
                       dict(device='mlx-cpu'),dict(load_required_bytes=0),dict(peak_allocated_bytes=97*1024**3),dict(working_room_bytes=80*1024**3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctrl.verify_runtime(document,dict(runtime,**change),generation)
        for change in (dict(text=''),dict(case='image'),dict(done_events=True),dict(token_ids=[202048]),dict(token_ids=[]),
                       dict(finish_reason='cancelled'),dict(generated_tokens=1),dict(target_forwards=0),
                       dict(long_prompt_tokens=17160),dict(long_generated_tokens=0),dict(long_text=' '),
                       dict(long_finish_reason='length')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctrl.verify_runtime(document,runtime,dict(generation,**change))

    def test_native_child_rechecks_all_blobs_inputs_and_fidelity(self):
        doc=self.document()
        bindings=dict(quant_reference_receipt_sha256='1'*64,bf16_reference_receipt_sha256='2'*64)
        plan_sha='3'*64
        case=dict(name='small',input_ids=[8],position_ids=[0,1],forced_ids=[9],media=[])
        blob=b'\x00'*8
        shape=[1,2]
        name='small.logits.native.f32le'
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(ctrl.artifact,'cases',return_value=[case]), \
                mock.patch.object(ctrl.artifact,'matrix_shapes',return_value={'logits':shape}), \
                mock.patch.object(ctrl.artifact,'verify_native_rows',return_value={'bf16_fidelity':{'max_relative_abs':0}}) as compare, \
                mock.patch.object(ctrl.artifact,'fidelity_decision',return_value={'passed':True}) as fidelity:
            out=Path(directory)
            (out/name).write_bytes(blob)
            value=dict(schema='glimmer-quant-native-child-v1',source=doc['source'],request=doc['request'],model=doc['model'],proof=doc['proof'],
                       **bindings,plan_sha256=plan_sha,inputs={'small':dict(input_ids=[8],position_ids=[0,1],media_ranges=[])},
                       rows={name:dict(shape=shape,sha256=hashlib.sha256(blob).hexdigest())},runtime=self.runtime(doc),generation=self.generation())
            def verify(row):
                (out/'native.json').write_bytes(canonical(row))
                return ctrl.verify_child(doc,out,out,out,bindings,plan_sha)
            self.assertTrue(verify(value)['bf16_fidelity_decision']['passed'])
            compare.assert_called_once_with(out/name,out,case,'logits',shape,out)
            for change in (dict(plan_sha256='0'*64),dict(inputs={}),dict(rows={name:dict(shape=[2,1],sha256=hashlib.sha256(blob).hexdigest())}),
                           dict(request=dict(value['request'],mode='mixed-bf16kv')),dict(quant_reference_receipt_sha256='f'*64)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify(dict(value,**change))
            fidelity.return_value={'passed':False}
            with self.assertRaisesRegex(ValueError,'native Q8 fidelity'):
                verify(value)
            fidelity.return_value={'passed':True}
            (out/'foreign').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                verify(value)

    def test_silent_discovery_and_body_keep_empty_observer_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, out = Path(tmp) / 'work', Path(tmp) / 'out'
            work.mkdir()
            out.mkdir()
            ctrl.prepare_event_streams(work)
            # Cargo discovery and libtest can both write only their standard logs.
            for name in ('body.stdout.log', 'body.stderr.log'):
                (work / name).write_bytes(b'standard output')
            ctrl.copy_native_logs(work, out, ctrl.MLX_POLICY)
            ctrl.verify_event_streams(out, ctrl.MLX_POLICY)
            for name in ('discovery.events.jsonl', 'body.events.jsonl'):
                self.assertEqual((out / name).read_bytes(), b'')
                self.assertEqual(ctrl.digest(out / name), hashlib.sha256(b'').hexdigest())
                (out / name).unlink()
                with self.assertRaises(ValueError):
                    ctrl.verify_event_streams(out, ctrl.MLX_POLICY)
                (out / name).touch()

    def test_real_observer_bytes_survive_copy_with_caps_and_exclusive_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, out = Path(tmp) / 'work', Path(tmp) / 'out'
            work.mkdir()
            out.mkdir()
            ctrl.prepare_event_streams(work)
            for name in ('body.stdout.log', 'body.stderr.log'):
                (work / name).touch()
            stream = b'{"progress":1}\n'
            (work / 'body.events.jsonl').write_bytes(stream)
            with self.assertRaises(FileExistsError):
                ctrl.prepare_event_streams(work)
            policy = dict(ctrl.MLX_POLICY, eventCapBytes=len(stream))
            ctrl.copy_native_logs(work, out, policy)
            self.assertEqual((out / 'body.events.jsonl').read_bytes(), stream)
            ctrl.verify_event_streams(out, policy)
            for name in ctrl.EVENT_STREAMS:
                (out / name).write_bytes(stream + b'X')
                with self.assertRaises(ValueError):
                    ctrl.verify_event_streams(out, policy)
                (out / name).write_bytes(stream)
            (work / 'discovery.events.jsonl').unlink()
            with self.assertRaises(ValueError):
                ctrl.verify_event_streams(work, policy)

    def test_diagnostics_skip_invalid_streams_and_retain_unaccepted_record(self):
        for mutation in ('oversized', 'hardlink', 'symlink'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                work, out, diagnostic = [Path(tmp) / name for name in ('work', 'out', 'diagnostic')]
                for folder in (work, out, diagnostic):
                    folder.mkdir()
                (diagnostic / 'unaccepted.json').write_bytes(b'{"accepted":false}')
                foreign = Path(tmp) / 'unrelated'
                foreign.write_bytes(b'private')
                for path in (work / 'body.events.jsonl', work / 'body.stdout.log', out / 'discovery.stderr.log'):
                    if mutation == 'oversized':
                        path.write_bytes(b'X' * 9)
                    elif mutation == 'hardlink':
                        path.hardlink_to(foreign)
                    else:
                        try:
                            path.symlink_to(foreign)
                        except OSError as error:
                            self.skipTest(f'host cannot create symlinks: {error}')
                (work / 'discovery.events.jsonl').write_bytes(b'{"n":1}\n')
                (work / 'body.stderr.log').write_bytes(b'error')
                policy = dict(stdoutCapBytes=8, stderrCapBytes=8, eventCapBytes=8)
                with self.assertRaises(ValueError):
                    ctrl.verify_event_streams(work, policy)
                ctrl.copy_diagnostics(work, out, diagnostic, policy)
                self.assertEqual({p.name:p.read_bytes() for p in diagnostic.iterdir()}, {
                    'unaccepted.json': b'{"accepted":false}', 'body.stderr.log': b'error',
                    'discovery.events.jsonl': b'{"n":1}\n'})

    def test_candle_w4a8_plan_binds_its_grader(self):
        candle = dict(self.request, backend='candle-cuda', policy='glimmer-quant-native-gpu0-v1', build='int4', mode='w4a8-q4kv')
        with mock.patch.object(ctrl,'verify_reference_ancestry',side_effect=lambda req,_:({}, formats.pinned_model(req['build'],self.manifest))):
            files = {name: ctrl.plan_for_source(req, dict(revision=self.source, tree='d'*40))['native_files'] for name, req in
                     (('w4a8', candle), ('w4a16', dict(candle, mode='w4a16-q4kv')), ('mlx', self.request))}
        self.assertTrue(set(ctrl.misses.SOURCES) <= set(files['w4a8']))
        self.assertTrue(all(set(ctrl.misses.SOURCES).isdisjoint(files[name]) for name in ('w4a16', 'mlx')))

    def test_step_checked_receipt_is_never_complete_alone_and_takes_no_v2_limits(self):
        coordinate = self.request['bf16_reference']
        def receipt(req, **changes):
            doc = self.document(req)
            doc['native_files'] = {'rust-toolchain.toml':'5'*64}
            fields = dict.fromkeys(('plan_sha256','quant_reference_receipt_sha256','bf16_reference_receipt_sha256','compiled',
                                    'build_preparation','model_path','discovery','discovery_argv','body_argv','supervision',
                                    'execution','input_assessment','result','files'))
            value = dict(fields, schema='glimmer-quant-native-receipt-v1', source=doc['source'], run_id=7, run_attempt=1, request=req,
                         proof=doc['proof'], model=doc['model'], policy=doc['policy'], staged_model=doc['staged_model'],
                         executable_sha256='4'*64, toolchain=dict(declaration_sha256='5'*64), **changes)
            with tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                (out/'plan.json').write_bytes(canonical(doc))
                (out/'receipt.json').write_bytes(canonical(value))
                ctrl.verify_directory(out, doc, None, None, 7, 1)
        pending = dict(accepted=False, whole_model_limits=ctrl.WHOLE_MODEL)
        candle = [dict(self.request, backend='candle-cuda', policy='glimmer-quant-native-gpu0-v1', build='int4', mode=mode)
                  for mode in ('w4a8-q4kv', 'w4a8-bf16kv')]
        mlx = [dict(req, backend='mlx', policy='glimmer-quant-native-mlx-nax-packed-resident-v1') for req in candle]
        plain, direct = ([dict(req, mode=req['mode'].replace('w4a8', 'w4a16')) for req in rows] for rows in (candle, mlx))
        named = dict(accepted=False, whole_model_limits=dict(ctrl.WHOLE_MODEL, requires='glimmer-w4a16-steps-v1'))
        for req, good, wrong in (*((req, pending, dict(accepted=True)) for req in (*candle, *mlx)),
                                 *((req, named, other) for req in direct for other in (pending, dict(accepted=True))),
                                 *((req, dict(accepted=True), pending) for req in plain)):
            with self.subTest(backend=req['backend'], mode=req['mode']):
                with self.assertRaisesRegex(ValueError, 'evidence digest differs'):  # Past the identity check.
                    receipt(req, **good)
                for bad in (wrong, dict(pending, accepted=True), dict(accepted=False), dict(good, accepted=int(good['accepted']))):
                    with self.assertRaisesRegex(ValueError, 'receipt identity'):
                        receipt(req, **bad)
                limited = dict(req, limits_reference=coordinate)
                if req not in plain:
                    with self.assertRaisesRegex(ValueError, 'takes no v2 limits'):
                        ctrl.exact_request(limited, self.source)
                else:
                    ctrl.exact_request(limited, self.source)

    def test_supervision_and_cross_gpu_receipts_refused(self):
        doc=self.document(dict(self.request,backend='candle-cuda',policy='glimmer-quant-native-gpu1-v1',build='int4',mode='w4a16-bf16kv'))
        policy=doc['policy']; uuid=policy['cudaDeviceUuid']
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'policy.json'; path.write_bytes(canonical(policy))
            admission=runtime_guarded_admission(load_policy(path))
        admission.update(hostAvailableBytes=policy['childFootprintCapBytes']+policy['hostFreeReserveBytes'],
                         gpuAvailableBytes=policy['childGpuCapBytes']+policy['gpuFreeReserveBytes'],originalClaimDeadlineMonotonic=42.)
        owned=dict(scope='supervisor-owned-windows-job',root_pid=12,root_returncode=0,waited_returncode=0,job_member_pids=[],owned_pids=[])
        process=dict(pid=12,returncode=0,peak_host_bytes=20*1024**3,peak_gpu_bytes=None,host_free_at_launch=admission['hostAvailableBytes'],
                     gpu_free_at_launch=admission['gpuAvailableBytes'],elapsed_seconds=10.,admission=admission,owned_completion=owned,samples=[
                         dict(phase='process-sample',peak_bytes=20*1024**3),dict(phase='cuda-global-used-upper-bound-sample',cudaDeviceUuid=uuid,gpuFreeBytes=10*1024**3,childGlobalUsedGrowthBytes=10*1024**3)])
        claim=dict(activity_profile='non-isolated-correctness-headroom',device_uuid=uuid,physical_index=1,lease_released=True,
                   post_execution_verified=True,owned_execution_completion=owned,claim_deadline_monotonic=42.)
        supervision=dict(process=process,device_claim=claim)
        ctrl.verify_supervision(doc,supervision,['fixture'])
        for change in (dict(device_uuid=oracle.GPU0), dict(physical_index=0),dict(lease_released=False),dict(post_execution_verified=False)):
            with self.assertRaises(ValueError):
                ctrl.verify_supervision(doc,dict(supervision,device_claim=dict(claim,**change)),['fixture'])
        for change in (dict(returncode=1),dict(peak_host_bytes=policy['childFootprintCapBytes']+1),dict(elapsed_seconds=7201),dict(samples=[])):
            with self.assertRaises(ValueError):
                ctrl.verify_supervision(doc,dict(supervision,process=dict(process,**change)),['fixture'])
        other=deepcopy(supervision); other['process']['samples'][1]['cudaDeviceUuid']=oracle.GPU0
        with self.assertRaises(ValueError):
            ctrl.verify_supervision(doc,other,['fixture'])

    def test_cold_native_staging_preserves_every_reference_row(self):
        for key in ("bf16", *formats.MODES):
            frozen = next(r["files"] for r in self.manifest["builds"] if r["build"] == key)
            model = ctrl.snapshots.staged_model(key)
            expected = {f["path"]: f["sha256"] for f in frozen}
            if key.endswith("_q8"):
                self.assertEqual(model, formats.pinned_model(key, self.manifest))
            else:
                self.assertFalse(expected.keys() & formats.SOURCE_SIDECARS.keys())
                expected.update(formats.SOURCE_SIDECARS)
            self.assertEqual(model["sha256"], expected)
            self.assertEqual(model["file_sizes"].keys(), expected.keys())
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(oracle, "runner_hub_cache", return_value=Path(tmp)), \
                    mock.patch.object(oracle, "ensure_snapshot", side_effect=RuntimeError("cold download intercepted")) as fetch:
                with self.assertRaisesRegex(RuntimeError, "cold download intercepted"):
                    ctrl.snapshots.stage(model)
                for field in ("expected_files", "download_files"):
                    self.assertCountEqual(fetch.call_args.args[0][field], expected)

    def test_supplement_and_snapshot_refuse_mutation_before_download(self):
        model = ctrl.snapshots.staged_model("int4")
        with mock.patch.object(oracle, "stage") as stage:
            for field in ("file_sizes", "sha256"):
                for name in ("tokenizer.json", "config.json"):
                    changed = deepcopy(model)
                    del changed[field][name]
                    with self.assertRaisesRegex(ValueError, "staging differs"):
                        ctrl.snapshots.stage(changed)
            for changed in (dict(model, repo="foreign"), dict(model, revision="0"*40),
                            dict(model, file_sizes=dict(model["file_sizes"], **{"tokenizer.json":1}))):
                with self.assertRaisesRegex(ValueError, "staging differs"):
                    ctrl.snapshots.stage(changed)
            stage.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "release").mkdir()
            for name in (ctrl.snapshots.SUPPLEMENT, oracle.MODEL_FILES):
                (base / name).write_bytes((ctrl.ROOT / name).read_bytes())
            with mock.patch.object(oracle, "ROOT", base):
                for name in (ctrl.snapshots.SUPPLEMENT, oracle.MODEL_FILES):
                    target = base / name
                    data = target.read_bytes()
                    target.write_bytes(data.replace(b'"size": ', b'"size": 1', 1))
                    with self.assertRaisesRegex(ValueError, "manifest seal"):
                        ctrl.snapshots.staged_model("int4")
                    target.write_bytes(data)

    def test_qad_plan_binds_native_union_separately(self):
        request = dict(self.request, build="int4", mode="w4a8-q4kv")
        with mock.patch.object(ctrl.native,"repository_identity",return_value=dict(revision=self.source, tree="d"*40)), \
                mock.patch.object(ctrl,"verify_reference_ancestry",return_value=oracle.closure("int4")), \
                mock.patch.object(oracle,"stage") as stage:
            result = ctrl.plan(request,self.source)
            self.assertEqual(result, ctrl.plan_for_source(request, result["source"]))
            self.assertEqual(result["native_files"][ctrl.snapshots.SUPPLEMENT], ctrl.snapshots.SUPPLEMENT_SHA256)
            self.assertNotIn("tokenizer.json", result["model"]["sha256"])
            self.assertEqual(result["staged_model"]["sha256"],
                             result["model"]["sha256"] | formats.SOURCE_SIDECARS)
            stage.assert_not_called()

    def test_historical_reference_accepts_only_the_reviewed_pair(self):
        build, mode = "int4", "w4a8-bf16kv"
        ref = dict(source_sha=history.SOURCE, run_id=51236014013, run_attempt=1)
        self.assertFalse(any(build.endswith("_q8") for build, _ in history.RUNS))
        current = {name: "a"*64 for name in history.CHANGED}
        current[oracle.WORKFLOW] = "b"*64
        previous = current | {name: hashlib.sha256(name.encode()).hexdigest() for name in history.CHANGED}

        def blob(revision, path):
            self.assertEqual(revision, history.SOURCE)
            if path in (oracle.MODEL_FILES, oracle.CALLER_WORKFLOW):
                return (ctrl.ROOT / path).read_bytes()
            return path.encode()

        delta = "\n".join(history.CHANGED)
        with mock.patch.object(history, "blob", side_effect=blob), \
                mock.patch.object(subprocess, "run") as git, \
                mock.patch.object(subprocess, "check_output", return_value=delta) as diff, \
                mock.patch.dict(history.AUDITED, {build: formats.digest(current)}), \
                mock.patch.dict(history.ORIGINAL, {build: formats.digest(previous)}):
            self.assertEqual(history.verify_ancestry(ref, build, mode, self.source, current), previous)
            git.assert_called_once_with(["git", "merge-base", "--is-ancestor", history.SOURCE, self.source],
                                        cwd=ctrl.ROOT, check=True)
            for bad, bad_build in ((dict(ref, run_attempt=2), build), (dict(ref, run_id=1), build),
                                   (dict(ref, source_sha="b"*40), build), (ref, "candle_q8")):
                with self.assertRaises(ValueError):
                    history.verify_ancestry(bad, bad_build, mode, self.source, current)
            with self.assertRaisesRegex(ValueError, "current reference closure"):
                history.verify_ancestry(ref, build, mode, self.source, current | {oracle.SCRIPT: "c"*64})
            with mock.patch.object(history, "blob", return_value=b"foreign"), self.assertRaisesRegex(ValueError, "original"):
                history.reference_files(build, current)
            diff.return_value = delta + "\n" + oracle.WORKFLOW
            with self.assertRaisesRegex(ValueError, "source change"):
                history.verify_ancestry(ref, build, mode, self.source, current)

    def test_reference_history_is_bound_by_consumers_only(self):
        from scripts.ci import glimmer_adapter_reference as adapter
        self.assertIn(ctrl.artifact.HISTORY, adapter.CLOSURE)
        self.assertNotIn(ctrl.artifact.HISTORY, oracle.CLOSURE)
        script = ("import sys; sys.modules['scripts.ci.glimmer_quant_history'] = None; "
                  "from scripts.ci import glimmer_quant_native, glimmer_quant_reference, glimmer_quant_reference_artifact")
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ctrl.ROOT, check=True)

    def test_native_loaded_shards_are_exact_not_just_reader_count(self):
        document=self.document()
        snapshot='/models/selected' # fixture lexical identity only
        def item(name):
            display=snapshot+'/'+name
            return dict(absolute_lexical_path={'display':display,'os_encoded_hex':display.encode().hex()})
        items=[item(name) for name in document['model']['sha256'] if name.endswith('.safetensors')]
        assessment=dict(actual_inputs=[dict(role='model-weights',items=items),dict(role='tokenizer',items=[item('tokenizer.json')]),
                                       dict(role='artifact-input',items=[item('config.json')])])
        ctrl.verify_loaded_shards(document,assessment,snapshot)
        changed = deepcopy(document)
        del changed['staged_model']['sha256']['tokenizer.json']
        with self.assertRaisesRegex(ValueError, 'reader inventory'):
            ctrl.verify_loaded_shards(changed,assessment,snapshot)
        with self.assertRaises(ValueError):
            ctrl.verify_loaded_shards(document,assessment,'/models/foreign')
        assessment['actual_inputs'][0]['items'].pop()
        with self.assertRaises(ValueError):
            ctrl.verify_loaded_shards(document,assessment,snapshot)


if __name__ == '__main__':
    unittest.main()
