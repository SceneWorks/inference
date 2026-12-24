"""Metadata and failure paths only. No model import, staging or child execution."""
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.ci import glimmer_native_training as ctrl, glimmer_pass_rules_outcomes as outcomes
from scripts.check_model_inference_policy import automatic_jobs


class NativeTrainingTests(unittest.TestCase):
    def setUp(self):
        self.source = 'a'*40
        self.ref = dict(source_sha='b'*40, artifact_id=13, artifact_sha256='c'*64, gpu=0, run_id=6, run_attempt=1)
        self.request = dict(selection=ctrl.NAME, source_sha=self.source, training_reference=self.ref,
                            policy='gpu1', backend='candle-cuda', mode='numerical', download_missing=True)
        self.draw = dict(self.request, policy='gpu0', mode='grpo', devworks_sha='e'*40, runtime_sha=self.source)

    def training_plan(self, request):
        sha = ctrl.bridge.git(ctrl.ROOT, 'rev-parse', 'HEAD')
        request = dict(request, source_sha=sha, training_reference=dict(self.ref, source_sha=sha))
        if request['mode'] == 'grpo':
            request['runtime_sha'] = sha
        with patch.object(ctrl.native, 'repository_identity', return_value=dict(revision=sha)), \
                patch.object(ctrl.bridge, 'plan', return_value={'runtime_sha':sha}) as draw, \
                patch.object(ctrl.snapshots, 'stage') as stage:
            document = ctrl.plan(request, sha)
            self.assertEqual(draw.call_count, int(request['mode'] == 'grpo'))
            self.assertEqual(document['request'], request)
            stage.assert_not_called()
        return document

    def test_only_the_numerical_case_takes_v2_limits(self):
        coordinate = {k: v for k, v in self.ref.items() if k != 'gpu'}
        coordinate['source_sha'] = ctrl.bridge.git(ctrl.ROOT, 'rev-parse', 'HEAD')
        named = {ctrl.variants.FIELD: coordinate}
        document = self.training_plan(dict(self.request, **named))
        self.assertTrue(set(ctrl.variants.SOURCES) <= set(document['native_files']))
        self.assertFalse(set(ctrl.variants.SOURCES) & set(self.training_plan(self.request)['native_files']))
        with self.assertRaisesRegex(ValueError, 'diagnostic'):
            ctrl.exact_request(dict(self.request, mode='supervised', **named), self.source)

    def test_all_native_modes_bind_complete_inventory_and_exact_readers(self):
        def item(path, sha=None):
            packet = dict(display=str(path), os_encoded_hex=str(path).encode().hex())
            provenance = (dict(kind='same-read-buffer', content_integrity='same-buffer-sha256', sha256=sha)
                          if sha else dict(kind='successful-reader-binding', content_integrity='not_attested'))
            return dict(absolute_lexical_path=packet, literal_path=packet.copy(), os_encoding='rust-osstr-encoded',
                        provenance=provenance)
        reference = ctrl.ROOT / 'reference'
        for backend, policy in (('mlx','mlx-nax'), ('candle-cuda','gpu0')):
            for req in (self.request, dict(self.request, mode='supervised'), self.draw):
                with self.subTest(backend=backend, mode=req['mode']), tempfile.TemporaryDirectory() as tmp:
                    doc = self.training_plan(dict(req, backend=backend, policy=policy))
                    staged = ctrl.snapshots.bf16_inventory(doc)
                    self.assertNotIn('build', doc['request'])
                    self.assertNotIn('tokenizer.json', doc['model']['sha256'])
                    self.assertEqual(staged['sha256'], doc['model']['sha256'] | ctrl.snapshots.formats.SOURCE_SIDECARS)
                    self.assertEqual(doc['native_files'][ctrl.snapshots.SUPPLEMENT], ctrl.snapshots.SUPPLEMENT_SHA256)
                    root = 'D:/hub/snapshot' if backend == 'candle-cuda' else '/hub/snapshot'
                    shards = [item(root+'/'+name) for name in staged['sha256'] if name.endswith('.safetensors')]
                    self.assertEqual(len(shards), 12)
                    proof = doc['proof']
                    requirements = proof['input_contract']['requirements']
                    rows = [dict(reader=r['readers'][0], role=r['role'], items=items) for r, items in zip(
                        requirements, [shards, [item(root+'/tokenizer.json')],
                                       [item(root+'/config.json', staged['sha256']['config.json'])],
                                       [item(reference/'manifest.json', 'd'*64)]], strict=True)]
                    out = Path(tmp).resolve()
                    checkpoint = 'resumed' if req['mode'] == 'supervised' else 'step-2'
                    directory = out/checkpoint/'peft'
                    adapter = dict(reader=proof['package']+'::primitives::Weights::from_file', role='model-weights',
                                   items=[item(directory/'adapter_model.safetensors')])
                    result = {}
                    if req['mode'] != 'numerical':
                        directory.mkdir(parents=True)
                        for name in ctrl.peft.FILES:
                            (directory/name).write_bytes(name.encode())
                        result['adapter'] = ctrl.peft.adapter_digest({f:ctrl.digest(directory/f) for f in ctrl.peft.FILES})
                        rows.insert(1, adapter)
                    def verify(value):
                        ctrl.verify_readers(doc, dict(actual_inputs=value), root, reference, 'd'*64, out, result)
                    text = '\n'.join('MODEL_INFERENCE_INPUT_USED '+proof['fqn']+' '+
                                     json.dumps(dict(row, schema_version=1, complete=True)) for row in rows)
                    observed = ctrl.assess_inputs(proof, text)
                    verify(observed['actual_inputs'])
                    self.assertEqual(len(observed['actual_inputs']),len(rows))
                    with self.assertRaises(ValueError):
                        verify(rows + [adapter])
                    if req['mode'] != 'numerical':
                        with patch.dict(result, adapter='sha256:'+'e'*64), self.assertRaises(ValueError):
                            verify(rows)
                        for update in (dict(reader='foreign'), dict(role='reference'),
                                       dict(items=[item(out/'interrupted'/'peft'/'adapter_model.safetensors')]),
                                       dict(items=[dict(adapter['items'][0], provenance={})]),
                                       dict(items=[dict(adapter['items'][0], literal_path={})])):
                            with self.assertRaises(ValueError):
                                verify([dict(r, **update) if r is adapter else r for r in rows])
                        with self.assertRaises(ValueError):
                            verify([r for r in rows if r is not adapter])
                        extra = directory/'extra'
                        extra.touch()
                        with self.assertRaises(ValueError):
                            verify(rows)
                        extra.unlink()
                        for name in ctrl.peft.FILES:
                            path = directory/name
                            with path.open('wb') as stream:
                                stream.truncate((8 << 20) + 1)
                            with self.assertRaisesRegex(ValueError, 'unsafe serving'):
                                verify(rows)
                            path.write_bytes(b'mutated')
                            with self.assertRaises(ValueError):
                                verify(rows)
                            path.unlink()
                            with self.assertRaises(ValueError):
                                verify(rows)
                            path.write_bytes(name.encode())
                            link = out/name
                            link.hardlink_to(path)
                            with self.assertRaises(ValueError):
                                verify(rows)
                            link.unlink()
                    with_sidecar = deepcopy(rows)
                    with_sidecar[-2]['items'].append(item(root+'/tokenizer_config.json'))
                    verify(with_sidecar)
                    for index in range(len(rows)):
                        bad = deepcopy(rows)
                        bad[index]['items'].pop()
                        with self.assertRaises(ValueError):
                            verify(bad)
                        bad = deepcopy(rows)
                        bad[index]['items'][0]['absolute_lexical_path']['os_encoded_hex'] = 'dead'
                        with self.assertRaises(ValueError):
                            verify(bad)
                    for index in range(len(rows)):
                        bad = deepcopy(rows)
                        bad[index]['items'].append(item(root+'/foreign'))
                        with self.assertRaises(ValueError):
                            verify(bad)
                    rows[-1]['items'][0]['provenance']['sha256'] = '0'*64
                    with self.assertRaisesRegex(ValueError, 'selected manifest'):
                        verify(rows)

    def test_native_failure_phase_never_exposes_child_diagnostics(self):
        def fail(_):
            ctrl.phase('reader-binding')
            raise ValueError('private child output')
        with patch.object(ctrl.sys, 'argv', ['proof','execute']), patch.dict(ctrl.os.environ, GITHUB_SHA=self.source,
                MODEL_PROOF_REQUEST=json.dumps(self.request)), patch.object(ctrl,'require_caller'), \
                patch.object(ctrl,'plan'), patch.object(ctrl,'execute', side_effect=fail), \
                patch.object(ctrl.sys, 'stderr', new_callable=io.StringIO) as log:
            with self.assertRaises(SystemExit) as error:
                ctrl.main()
        self.assertEqual(str(error.exception),'native training unaccepted (ValueError)')
        self.assertEqual(log.getvalue(),'native training phase=reader-binding\n')

    def test_mlx_rms_progress_accepts_only_ordered_complete_markers(self):
        rms = ctrl.rms
        def marker(name):
            return b'GLIMMER_MLX_RMS_STAGE ' + name.encode() + b'\n'
        release = (b'MLX training peak=90 active_after_release=2 budget=100\n'
                   b'MLX post-drop process footprint=29 limit=30\n')
        for sequence in rms._MLX_PATHS:
            log = b'ignored test preamble\n'
            for step in sequence:
                log += marker(step)
                progress = rms.mlx_progress(log, 100)
                self.assertEqual(progress['stage'], step)
                if step in ('arm-release','final-release'):
                    log += release
                    self.assertEqual(rms.mlx_progress(log,100)['release'],
                                     dict(peak_bytes=90,active_bytes=2,footprint_bytes=29,limit_bytes=30))
                if step == 'sft-stash':
                    self.assertEqual(progress['arm'], 'saved' if marker('saved') in log else 'vector')
            self.assertIsNone(rms.mlx_progress(log + marker('controls'), 100))

        start = b''.join(marker(name) for name in rms._START)
        refused = start + release.replace(b'footprint=29', b'footprint=31')
        self.assertEqual(rms.mlx_progress(refused,100)['release']['footprint_bytes'],31)
        self.assertEqual(rms.mlx_progress(start + release.splitlines(True)[0],100)['release'],
                         dict(peak_bytes=90,active_bytes=2))
        for bad in (b'', refused + marker('controls'), marker('precision'), marker('metal')*2, marker('metal')+marker('allocation'),
                    marker('metal '), marker('metal')[:-1], b'private '+marker('metal'), start + marker('saved'),
                    start + release + marker('vector'), start + release*2, start + release.splitlines(True)[1],
                    start + release.replace(b'peak=90', b'peak=101'),
                    start + release.replace(b'budget=100', b'budget=101'),
                    start + release.replace(b'limit=30', b'limit=030'),
                    start + release.replace(b'peak=90', b'peak=1234567890123456'),
                    start + release.replace(b'footprint=29', b'footprint=29 private')):
            with self.subTest(bad=bad):
                self.assertIsNone(rms.mlx_progress(bad,100))

    def test_failed_child_keeps_only_mlx_rms_progress(self):
        request = dict(self.request, backend='mlx', mode=ctrl.rms.MODE, policy=ctrl.rms.POLICIES['mlx'],
                       training_reference=ctrl.rms.REFERENCE)
        for case in ('valid', 'wrong-mode', 'discovery', 'wrong-reason', 'missing', 'malformed'):
            req = dict(request, mode='numerical') if case=='wrong-mode' else request
            doc = dict(request=req, source=dict(revision=self.source), policy=ctrl.POLICIES[req['policy']])
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp, patch.dict(ctrl.os.environ,
                    GLIMMER_NATIVE_TRAINING_PLAN_SHA256=ctrl.bridge.sha(doc), RUNNER_TEMP=tmp):
                work=Path(tmp).resolve()
                if case!='missing':
                    log=b'private\nGLIMMER_MLX_RMS_STAGE metal\npanic: private\n'
                    (work/'training.stdout.log').write_bytes(log*2 if case=='malformed' else log)
                e=ctrl.SupervisionError('deadline' if case=='wrong-reason' else 'child-exit','private')
                e.pid=999
                stage='discovery' if case=='discovery' else 'guarded-execution'
                with self.assertRaises(ctrl.SupervisionError) as caught:
                    with ctrl.guarded_stage(doc,10,1,work/'marker',stage,work=work):
                        raise e
                self.assertIs(caught.exception,e)
                packet=json.loads((work/'glimmer-native-training-refusal-10-1/refusal.json').read_bytes())
                self.assertNotIn('private',json.dumps(packet))
                self.assertEqual(packet['reason'],e.reason)
                if case=='valid':
                    self.assertEqual(packet['rms_progress'],dict(stage='metal', arm=None, release=None))
                else:
                    self.assertNotIn('rms_progress', packet)

    def test_guard_refusal_has_typed_metadata_only(self):
        request = dict(self.request, backend='mlx', mode=ctrl.rms.MODE, policy=ctrl.rms.POLICIES['mlx'],
                       training_reference=ctrl.rms.REFERENCE)
        policy = ctrl.POLICIES[request['policy']]
        doc = dict(request=request, source=dict(revision=self.source), policy=policy)
        e = ctrl.SupervisionError('child-footprint', '/private command and output')
        e.admission = dict(policySha256=ctrl.bridge.sha(policy), hostAvailableBytes=80<<30, detail='private')
        e.pid = 12345
        e.watchdog_child_footprint = dict(footprintBytes=57<<30, elapsedMillis=100, processes=['private'])
        report = ctrl.refusal(doc, 'guarded-execution', 1, 2, e)
        self.assertEqual(report['schema'], 'glimmer-native-training-refusal-v1')
        self.assertIs(report['accepted'], False)
        self.assertTrue(report['spawned'])
        self.assertEqual(report['plan_sha256'], ctrl.bridge.sha(doc))
        self.assertEqual(report['policy_sha256'], ctrl.bridge.sha(policy))
        self.assertEqual(report['admission']['hostAvailableBytes'], 80<<30)
        self.assertEqual(report['limits']['childFootprintCapBytes'], 56<<30)
        self.assertEqual(report['watchdog']['footprintBytes'], 57<<30)
        self.assertEqual(report['watchdog']['elapsedMillis'], 100)
        self.assertIsNone(report['watchdog']['hostAvailableBytes'])
        self.assertNotIn('private', json.dumps(report))
        self.assertNotIn('pid', json.dumps(report))
        for bad in (True, -1, 1<<53, float('nan'), float('inf'), '/private'):
            e.watchdog_child_footprint['footprintBytes'] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ctrl.refusal(doc, 'guarded-execution', 1, 2, e)
        e.watchdog_child_footprint = None
        e.reason = 'host-memory'
        e.watchdog_host_memory = dict(availableBytes=6<<30, metric='private')
        self.assertEqual(ctrl.refusal(doc,'guarded-execution',1,2,e)['watchdog']['hostAvailableBytes'], 6<<30)
        e.admission['policySha256'] = '0'*64
        with self.assertRaises(ValueError):
            ctrl.refusal(doc,'guarded-execution',1,2,e)

    def test_device_refusal_keeps_global_and_owned_charges_distinct(self):
        policy = ctrl.POLICIES['gpu1']
        doc = dict(request=self.request, source=dict(revision=self.source), policy=policy)
        e = ctrl.SupervisionError('device-memory', 'private')
        e.watchdog_device_memory = dict(cudaDeviceUuid=policy['cudaDeviceUuid'], gpuFreeBytes=1,
                                        gpuUsageBasis='global-used-upper-bound', childGlobalUsedGrowthBytes=2)
        w = ctrl.refusal(doc, 'guarded-execution',1,2,e)['watchdog']
        self.assertEqual(w['childGlobalUsedGrowthBytes'],2)
        self.assertIsNone(w['ownedGpuBytes'])
        e.watchdog_device_memory['ownedGpuBytes'] = 2
        with self.assertRaises(ValueError):
            ctrl.refusal(doc,'guarded-execution',1,2,e)
        del e.watchdog_device_memory['ownedGpuBytes']
        e.watchdog_device_memory['gpuUsageBasis']='private'
        with self.assertRaises(ValueError):
            ctrl.refusal(doc,'guarded-execution',1,2,e)
        e.watchdog_device_memory = None
        e.reason = 'deadline'
        self.assertEqual(ctrl.refusal(doc,'discovery',1,2,e)['policy_sha256'],
                         ctrl.bridge.sha(ctrl.metadata_policy(policy)))
        for phase, reason in (('unknown','deadline'), ('teacher','deadline'), ('draw-build','deadline'),
                              ('guarded-execution','private')):
            e.reason = reason
            with self.assertRaises(ValueError):
                ctrl.refusal(doc,phase,1,2,e)

    def test_guard_refusal_only_publishes_after_complete_write_and_always_reraises(self):
        doc = dict(request=self.request, source=dict(revision=self.source), policy=ctrl.POLICIES['gpu1'])
        e = ctrl.SupervisionError('preflight-memory','private')
        for outcome in ('success','refusal','failed-write','changed-plan'):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as root, patch.dict(ctrl.os.environ,
                    GLIMMER_NATIVE_TRAINING_PLAN_SHA256=ctrl.bridge.sha(doc) if outcome!='changed-plan' else '0'*64,
                    RUNNER_TEMP=root):
                marker=Path(root)/'marker'
                path=Path(root)/'glimmer-native-training-refusal-10-1/refusal.json'
                if outcome=='success':
                    with ctrl.guarded_stage(doc,10,1,marker,'guarded-execution'):
                        pass
                else:
                    with patch.object(ctrl,'write', wraps=ctrl.write,
                                      side_effect=OSError('private') if outcome=='failed-write' else None), \
                            self.assertRaises(ctrl.SupervisionError) as error:
                        with ctrl.guarded_stage(doc,10,1,marker,'guarded-execution'):
                            raise e
                    self.assertIs(error.exception,e)
                self.assertEqual(marker.exists(),outcome=='refusal')
                self.assertEqual(path.exists(),outcome=='refusal')
                if outcome=='refusal':
                    self.assertEqual(marker.read_text(encoding='utf-8'),'guard_refusal=true\n')
                    self.assertFalse(json.loads(path.read_bytes())['spawned'])

    def test_cold_snapshot_uses_every_sealed_file_and_rejects_plan_drift(self):
        doc = self.training_plan(self.request)
        snapshots = ctrl.snapshots
        oracle = snapshots.oracle
        model = doc['staged_model']
        with tempfile.TemporaryDirectory() as folder, patch.object(oracle,'runner_hub_cache',return_value=Path(folder)), \
                patch.object(snapshots, 'check_source_disk') as disk, patch.object(oracle, 'ensure_snapshot') as ensure, \
                patch.object(oracle, 'verify_source_bytes') as verify:
            # Observe the real cold loader allowlist without creating a model or touching the Hub.
            ensure.side_effect = RuntimeError('before download')
            with self.assertRaisesRegex(RuntimeError, 'before download'):
                snapshots.stage_bf16(doc, Path(folder)/'disk.json')
            source, path = ensure.call_args.args[:2]
            self.assertFalse(path.exists())
            self.assertEqual(source['revision'], model['revision'])
            self.assertEqual(source['repository'], model['repo'])
            self.assertEqual(source['download_files'], source['expected_files'])
            self.assertCountEqual(source['download_files'], model['sha256'])
            self.assertEqual({f['path']:f['size'] for f in disk.call_args.args[1]['files']}, model['file_sizes'])
            snapshots.verify_bf16_bytes(doc, path)
            verify.assert_called_once_with(path, model, Path(folder).resolve())
            for field in ('model', 'staged_model'):
                for key in ('repo', 'revision', 'sha256'):
                    changed = deepcopy(doc)
                    changed[field][key] = 'other'
                    with self.assertRaises(ValueError):
                        snapshots.stage_bf16(changed, None)
            for changed in (dict(model, build='int4'), dict(model, file_sizes={}),
                            dict(model, sha256=model['sha256'] | {'extra':'a'*64}), None):
                with self.assertRaises(ValueError):
                    snapshots.stage_bf16(dict(doc, staged_model=changed), None)
            self.assertEqual((disk.call_count, ensure.call_count), (1, 1))

    def test_only_source_pinned_execution_at_registered_devices(self):
        for mode in ('numerical','supervised'):
            for policy in ctrl.POLICIES.keys() - ctrl.STAGED_GRPO.keys():
                backend = 'mlx' if policy.startswith('mlx') else 'candle-cuda'
                request = dict(self.request, backend=backend, mode=mode, policy=policy)
                self.assertEqual(ctrl.exact_request(request, self.source),ctrl.POLICIES[policy])
        for bad in (dict(mode='grpo'),dict(selection='all'),dict(backend='mlx'),dict(source_sha='1'*40),
                    dict(download_missing=1),dict(executable='other'),dict(artifact='saved'),dict(mode='training')):
            with self.assertRaises(ValueError):
                ctrl.exact_request(dict(self.request, **bad),self.source)
        for bad in (dict(run_id=True),dict(gpu=False),dict(artifact_sha256='x'),dict(run_attempt=0),dict(archive='/tmp')):
            with self.assertRaises(ValueError):
                ctrl.exact_request(dict(self.request,training_reference=dict(self.ref,**bad)),self.source)
        ctrl.exact_request(self.draw,self.source)
        ctrl.exact_request(dict(self.draw,backend='mlx',policy='mlx-nax'),self.source)
        for bad in (dict(policy='gpu1'),dict(runtime_sha=ctrl.UNADAPTED),dict(mode='supervised'),
                    dict(devworks_sha='HEAD'),dict(grant='persisted'),dict(reuse_raw_capture=True)):
            with self.assertRaises(ValueError):
                ctrl.exact_request(dict(self.draw, **bad),self.source)
        with self.assertRaises(ValueError):
            ctrl.exact_request(dict(self.draw, runtime_sha=ctrl.UNADAPTED, source_sha=ctrl.UNADAPTED),ctrl.UNADAPTED)

    def test_bounded_mlx_routes_only_admit_fixed_staged_probes(self):
        for route in ('mlx-nax', 'mlx-nax-cv-validation'):
            selected = route + '-bf16-512-v1'
            for mode in ('numerical', 'supervised'):
                with self.subTest(policy=selected, mode=mode):
                    request = dict(self.request, mode=mode, backend='mlx', policy=selected)
                    doc = self.training_plan(request)
                    original = self.training_plan(dict(request, policy=route))
                    self.assertIsNone(doc['draw'])
                    self.assertEqual(doc['runner'], original['runner'])
                    self.assertEqual(doc['proof'], original['proof'])
                    self.assertEqual(doc['reference_files'], original['reference_files'])
                    self.assertNotIn('mlx_512_estimate', original)
                    self.assertEqual(original['policy']['childFootprintCapBytes'], 96 << 30)
                    self.assertEqual(doc['policy'], dict(original['policy'], childFootprintCapBytes=56 << 30))
                    for policy in (doc['policy'], ctrl.metadata_policy_payload(doc['policy'])):
                        self.assertEqual(policy['childFootprintCapBytes'], 56 << 30)
                        self.assertEqual(policy['hostFreeReserveBytes'], 8 << 30)
                    self.assertEqual(doc['mlx_512_estimate'], dict(
                        max_seq_len=512, largest_source_bytes=5_275_714_656, training_bytes=29_953_885_376,
                        post_drop_allowance_bytes=4_299_161_600, staged_serving_bytes=40_336_183_296,
                        estimated_peak_bytes=40_336_183_296))
            live = dict(self.draw, backend='mlx', policy=route)
            self.assertEqual(ctrl.exact_request(live, self.source)['childFootprintCapBytes'], 96 << 30)
            for invalid in (dict(live, policy=selected), dict(self.request, policy=selected),
                            dict(request, max_seq_len=512), dict(request, policy=selected + '-other')):
                with self.assertRaises(ValueError):
                    ctrl.exact_request(invalid, self.source)

    def test_bounded_mlx_estimate_fails_closed(self):
        staged = ctrl.snapshots.staged_model('bf16')
        policy = ctrl.POLICIES['mlx-nax-bf16-512-v1']
        with self.assertRaisesRegex(ValueError, 'exceeds policy'):
            ctrl.mlx_512_estimate(staged, dict(policy, childFootprintCapBytes=40_336_183_295))
        with self.assertRaisesRegex(ValueError, 'exceeds policy'):
            ctrl.mlx_512_estimate(dict(staged, file_sizes={'large.safetensors': 32 << 30}), policy)
        with patch.object(ctrl.oracle.spec, 'read_input', return_value=b'{"max_seq_len":4096}'):
            with self.assertRaisesRegex(ValueError, 'geometry'):
                ctrl.mlx_512_estimate(staged, policy)

    def test_live_staged_grpo_has_its_own_guard_and_qualified_source(self):
        for name, route in ctrl.STAGED_GRPO.items():
            req = dict(self.draw, backend='mlx', policy=name)
            for invalid in (dict(self.request, backend='mlx', policy=name),
                            dict(self.request, backend='mlx', policy=name, mode='supervised'),
                            dict(req, backend='candle-cuda')):
                with self.assertRaises(ValueError):
                    ctrl.exact_request(invalid, self.source)
            original = self.training_plan(dict(req, policy=route))
            with patch.object(ctrl, 'staged_grpo_admission') as admission:
                doc = self.training_plan(req)
                admission.assert_called_once()
            self.assertEqual(doc['runner'], original['runner'])
            self.assertNotIn('staged_grpo', original)
            self.assertEqual(original['policy']['childFootprintCapBytes'], 96 << 30)
            self.assertEqual(doc['policy'], dict(original['policy'], childFootprintCapBytes=64 << 30))
            self.assertEqual(ctrl.metadata_policy_payload(doc['policy']), doc['policy'])
            self.assertEqual(doc['policy']['hostFreeReserveBytes'], 8 << 30)
            self.assertEqual(doc['staged_grpo'], dict(max_seq_len=4096, training_bytes=60_804_254_912,
                sampler_bytes=36_037_021_696, post_drop_allowance_bytes=4_299_161_600,
                max_parent_bytes=8_594_128_896, estimated_peak_bytes=65_103_416_512))
            with self.assertRaisesRegex(ValueError, 'exceeds policy'):
                ctrl.staged_grpo_estimate(doc['staged_model'], dict(doc['policy'], childFootprintCapBytes=65_103_416_511))
        from scripts.release import glimmer_qualification as gate
        with patch.object(gate, '_select_rows', return_value=({}, set())):
            with self.assertRaisesRegex(ValueError, 'missing qualified'):
                ctrl.staged_grpo_admission()

    def test_staged_grpo_checks_each_live_phase_and_parent_release(self):
        estimate = ctrl.staged_grpo_estimate(ctrl.snapshots.staged_model('bf16'),
                                             ctrl.POLICIES['mlx-nax-grpo-staged-v1'])
        for phase in ('sampler','training'):
            row = dict(group='g', phase=phase, baseline_bytes=4 << 30, parent_bytes=estimate['max_parent_bytes'],
                       host_available_bytes=estimate[phase+'_bytes'] + (8 << 30), active_bytes=128 << 20)
            self.assertEqual(ctrl.audit_preflight(estimate, row, 'g', phase, None), 4 << 30)
            for mutation in (dict(group='stale'), dict(phase='other'), dict(baseline_bytes=0),
                             dict(baseline_bytes=1), dict(parent_bytes=True), dict(active_bytes=(128<<20)+1),
                             dict(parent_bytes=row['parent_bytes']+1), dict(host_available_bytes=row['host_available_bytes']-1)):
                with self.assertRaisesRegex(ValueError, 'live MLX memory'):
                    ctrl.audit_preflight(estimate, dict(row, **mutation), 'g', phase, 4 << 30)

    def test_explicit_dispatch_and_exact_isolated_registry(self):
        text=(ctrl.ROOT / ctrl.oracle.CALLER).read_text(encoding='utf-8')
        ctrl.caller(text)
        ctrl.oracle.caller_route(text)
        ctrl.guard.caller_fragment(text)
        ctrl.guard.oracle.caller_route_fragment(text)
        for old in ('      glimmer_qualification_request:',"inputs.profile == 'glimmer-native-training' &&",
                    'uses: ./.github/workflows/glimmer-native-training.yml'):
            with self.assertRaises(ValueError):
                ctrl.caller(text.replace(old,'wrong'))
        caller = yaml.safe_load(text)
        self.assertLessEqual(len(caller[True]['workflow_dispatch']['inputs']),25)
        active = automatic_jobs(caller,'workflow_dispatch',{'inputs.profile':{ctrl.NAME}})
        self.assertEqual({name for name,value in active.items() if value},{'validate-selection',ctrl.NAME})
        for event in ('push','pull_request','schedule'):
            self.assertFalse(automatic_jobs(caller,event)[ctrl.NAME])
        workflow = yaml.safe_load((ctrl.ROOT/ctrl.WORKFLOW).read_bytes())
        self.assertEqual(set(workflow[True]),{'workflow_call'})
        self.assertTrue(all(job['if']=="github.event_name == 'workflow_dispatch'" for job in workflow['jobs'].values()))
        uploads = [step for step in workflow['jobs']['native']['steps'] if 'actions/upload-artifact' in step.get('uses','')]
        self.assertEqual(len(uploads),4)
        # A v3 refusal keeps one name, so that every later run of the same build finds it.
        self.assertEqual((uploads[3]['if'], uploads[3]['with']['name']), ('failure()', outcomes.ARTIFACT))
        self.assertIn('/'+outcomes.ARTIFACT+'-${{ github.run_id }}-${{ github.run_attempt }}/'+outcomes.FILE, uploads[3]['with']['path'])
        self.assertEqual((uploads[1]['if'], uploads[1]['with']['path']),
                         ('failure()', '${{ runner.temp }}/glimmer-native-training-diagnostic-${{ github.run_id }}-${{ github.run_attempt }}'))
        failure = uploads[2]
        self.assertIn('failure()', failure['if'])
        self.assertTrue(failure['continue-on-error'])
        for backend in ('mlx', 'cuda'):
            self.assertIn(f"steps.{backend}_execution.outcome == 'failure'", failure['if'])
            self.assertIn(f"steps.{backend}_execution.outputs.guard_refusal == 'true'", failure['if'])
        self.assertEqual(failure['with']['name'],
                         'glimmer-native-training-refusal-${{ github.sha }}-${{ github.run_id }}-${{ github.run_attempt }}')
        self.assertEqual(failure['with']['path'],
                         '${{ runner.temp }}/glimmer-native-training-refusal-${{ github.run_id }}-${{ github.run_attempt }}/refusal.json')
        self.assertEqual(uploads[0]['with']['path'],'${{ runner.temp }}/glimmer-native-training-${{ github.run_id }}-${{ github.run_attempt }}')
        generic = {r['fqn'] for r in json.loads((ctrl.ROOT/'scripts/ci/model-inference-proofs.json').read_bytes())}
        for row in ctrl.registry():
            self.assertNotIn(row['fqn'],generic)
            self.assertIn('MODEL_INFERENCE_BODY_COMPLETED '+row['fqn'],(ctrl.ROOT / row['source']).read_text(encoding='utf-8'))
            self.assertTrue({'--release','--ignored','--exact','--list','--locked'} <= set(ctrl.native.command(row,True)))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/ctrl.REGISTRY
            path.parent.mkdir(parents=True)
            rows=ctrl.registry()
            rows[0]['fqn']='models::stale'
            path.write_text(json.dumps(dict(schema_version=1,proofs=rows)), encoding='utf-8')
            with self.assertRaises(ValueError):
                ctrl.registry(Path(tmp))

    def test_numerical_result_requires_fixed_layout_and_reader_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            child = dict(schema='native-glimmer-training-v1',mode='numerical',source=self.source,
                         manifest='a'*64,details={'native':'d'*64})
            (out/'receipt.json').write_text(json.dumps(child), encoding='utf-8')
            (out/'native.f32le').write_bytes(b'wrong')
            with patch.object(ctrl.artifact,'checked_result') as check:
                with self.assertRaises(ValueError):
                    ctrl.child_result(dict(request=self.request),out,dict(manifest=child['manifest']),out,'d'*64)
                check.assert_not_called()
            layout = ctrl.artifact.spec.layout()
            self.assertEqual((len(layout),ctrl.artifact.WIDTH),(143,18_113_912))
            for name in ('sft','grpo'):
                for key in ('gradient','m','v','updated'):
                    self.assertEqual(sum(n.startswith(name+'.'+key+'.') for n in layout),16)

    def test_matrix_diagnostic_is_bounded_and_cannot_admit_a_failed_result(self):
        a = ctrl.artifact
        # Metadata-sized numeric buffers only. Exercise per-row comparison,
        # scalar exclusion and the small update relative to its initial value.
        import struct
        def pack(*values):
            return struct.pack('<' + 'f'*len(values), *values)
        def layout():
            return {'sft.logits':dict(offset=0,shape=[2,5]), 'sft.loss':dict(offset=10,shape=[1]),
                    'sft.updated.test':dict(offset=11,shape=[5])}
        primary = pack(*([1]*10), 1, *([1024.125]*5))
        observed = pack(*([1]*5), *([2]*5), 1, *([1024.126]*5))
        with tempfile.TemporaryDirectory() as tmp, patch.object(a, 'WIDTH',len(primary)), \
                patch.object(a.spec, 'layout', layout), patch.object(a.spec, 'VOCAB',5), \
                patch.object(a.spec, 'initial_values',return_value={'test':pack(*([1024]*5))}):
            out = Path(tmp)
            ref = out/'reference'
            ref.mkdir()
            for role in a.spec.ROLES:
                (ref/(role+'.f32le')).write_bytes(primary)
            manifest = ref/'manifest.json'
            manifest.write_text(json.dumps(dict(sha256={r:a.sha(primary) for r in a.spec.ROLES})), encoding='utf-8')
            (ref/'receipt.json').write_text(json.dumps(dict(manifest_sha256=ctrl.digest(manifest))), encoding='utf-8')
            expected = ctrl.digest(ref/'receipt.json')
            stats = dict(matrix_rows=3, failed_rows=[[0,1],[2,0]])
            self.assertEqual(ctrl.matrix_failures(ref, expected, observed),stats)
            summary = ctrl.matrix_failures(ref, expected, observed, include_ratios=True)
            ratios = summary.pop('ratios')
            self.assertEqual(summary, stats)
            self.assertEqual([row[:2] for row in ratios], [[0,0],[0,1],[2,0]])
            self.assertEqual(ratios[0][2:], [0.,0.,0.])
            self.assertGreater(ratios[1][2], 1.)
            (out/'native.f32le').write_bytes(observed)
            packet = dict(schema='native-glimmer-training-v1',mode='numerical',source=self.source,
                          manifest=ctrl.digest(manifest), details={'native':a.sha(observed)})
            (out/'receipt.json').write_text(json.dumps(packet), encoding='utf-8')
            def reject(error):
                with patch.object(a,'checked_result',side_effect=error), \
                        patch.object(ctrl.sys,'stderr',new_callable=io.StringIO) as log:
                    with self.assertRaises(ValueError) as caught:
                        ctrl.child_result(dict(request=self.request),out,dict(manifest=packet['manifest']),ref,expected)
                    self.assertIs(caught.exception,error)
                    self.assertFalse((out/'comparison.json').exists())
                    return log.getvalue()
            self.assertEqual(json.loads(reject(ValueError('sft.logits: max abs, RMSE, cosine distance private'))),
                             dict(first_failed_field=0,**stats))
            self.assertEqual(reject(ValueError('private child error')),'')
            with patch.object(a, 'checked_result', side_effect=[ValueError('private child error'), {}]), \
                    patch.object(ctrl.misses, 'training_rows', return_value=['miss']) as table:
                with self.assertRaises(ValueError) as caught:
                    ctrl.child_result(dict(request=self.request),out,dict(manifest=packet['manifest']),ref,expected)
                self.assertEqual(caught.exception.limit_misses, ['miss'])
                table.assert_called_once_with(ref, observed, None)
            with patch.object(ctrl, 'report_rejection', side_effect=BrokenPipeError('private diagnostic')) as report:
                primary = ValueError('sft.loss: scalar error private')
                self.assertEqual(reject(primary), '')
                report.assert_called_once_with(primary, ref, expected, observed)
            (ref/'bf16.f32le').write_bytes(observed)
            self.assertEqual(json.loads(reject(ValueError('sft.loss: scalar error private'))),
                             dict(first_failed_field=1,unavailable=True))

    def test_rms_diagnostic_pins_reference_policy_and_real_sources(self):
        rms = ctrl.rms
        source = ctrl.bridge.git(ctrl.ROOT, 'rev-parse', 'HEAD')
        request = dict(self.request, mode=rms.MODE, training_reference=rms.REFERENCE, source_sha=source)
        self.assertEqual(ctrl.exact_request(request, source), ctrl.POLICIES['gpu1'])
        # Unit tests can run in a shallow checkout. Use the current tree
        # as the producer only while exercising the plan metadata.
        with patch.object(ctrl.native, 'repository_identity', return_value=dict(revision=source)), \
             patch.object(rms, 'REFERENCE', dict(rms.REFERENCE, source_sha=source)):
            doc = ctrl.plan(dict(request, training_reference=rms.REFERENCE), source)
        self.assertEqual(doc['policy'], ctrl.POLICIES['gpu1'])
        self.assertIsNone(doc['draw'])
        self.assertTrue(set(rms.SOURCES['candle-cuda']) <= doc['native_files'].keys())
        self.assertEqual(doc['proof']['fqn'], ctrl.PROOFS['candle-cuda'][1]+'::native_glimmer_training')
        for change in (dict(policy='gpu0'), dict(backend='mlx', policy='mlx-nax'),
                       dict(training_reference=dict(rms.REFERENCE, run_attempt=2)),
                       dict(training_reference=dict(rms.REFERENCE, artifact_sha256='0'*64)),
                       dict(devworks_sha=source), dict(mode='diagnostic')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctrl.exact_request(request | change, source)

    def test_mlx_rms_only_accepts_bounded_cv_policy_and_original_oracle(self):
        rms = ctrl.rms
        policy = 'mlx-nax-cv-validation-bf16-512-v1'
        source = ctrl.bridge.git(ctrl.ROOT, 'rev-parse', 'HEAD')
        request = dict(self.request, backend='mlx', mode=rms.MODE, policy=policy,
                       training_reference=rms.REFERENCE, source_sha=source)
        self.assertEqual(ctrl.exact_request(request, source), ctrl.POLICIES[policy])
        for other in ctrl.POLICIES.keys() - {policy}:
            with self.subTest(other=other), self.assertRaises(ValueError):
                ctrl.exact_request(dict(request, policy=other), source)
        for change in (dict(training_reference=self.ref), dict(backend='candle-cuda'),
                       dict(training_reference=dict(rms.REFERENCE, artifact_id=1)),
                       dict(devworks_sha=source, runtime_sha=source)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctrl.exact_request(request | change, source)
        with patch.object(ctrl.native, 'repository_identity', return_value=dict(revision=source)), \
             patch.object(rms, 'REFERENCE', dict(rms.REFERENCE, source_sha=source)):
            doc = ctrl.plan(dict(request, training_reference=rms.REFERENCE), source)
            normal = ctrl.plan(dict(request, mode='numerical', training_reference=rms.REFERENCE), source)
        for key in ('proof', 'runner', 'policy', 'reference_files', 'staged_model', 'draw'):
            self.assertEqual(doc[key], normal[key])
        self.assertIn('cv-validation', doc['runner'])
        self.assertEqual(doc['policy']['childFootprintCapBytes'], 56 << 30)
        self.assertEqual(doc['policy']['hostFreeReserveBytes'], 8 << 30)
        self.assertTrue(set(rms.SOURCES['mlx']) <= doc['native_files'].keys())
        self.assertNotIn(rms.SCRIPT, normal['native_files'])
        self.assertNotIn('mlx_rms_estimate', normal)
        estimate = doc['mlx_512_estimate']
        self.assertEqual(estimate, normal['mlx_512_estimate'])
        cost = doc['mlx_rms_estimate']
        self.assertEqual(cost['activation_bytes'], 2_617_245_696)
        self.assertEqual(cost['workspace_bytes'], 3 << 30)
        peak = estimate['training_bytes'] + estimate['post_drop_allowance_bytes'] + (3 << 30)
        self.assertEqual(cost['estimated_peak_bytes'], peak)
        self.assertLessEqual(peak, doc['policy']['childFootprintCapBytes'])
        with self.assertRaises(ValueError):
            rms.mlx_estimate(estimate, dict(doc['policy'], childFootprintCapBytes=peak-1))
        with self.assertRaises(ValueError):
            rms.mlx_estimate(dict(estimate, max_seq_len=1024), doc['policy'])
        self.assertFalse(set(rms.SOURCES['candle-cuda'][1:]) & doc['native_files'].keys())

    def test_mlx_rms_requires_exact_hidden_head_and_both_tail_geometries(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (out/'vector').mkdir()
        def verify(*arms):
            (out/'controls.json').write_text(json.dumps(arms), encoding='utf-8')
            return ctrl.rms.controls(out, 'mlx')
        def counts(rows, backward):
            return dict(rows=rows, outputs_changed=4, backward_rows=backward, cotangents_changed=0)
        arm = dict(saved=False, hidden32=counts(69198,68224), head32=counts(579904,579904),
                   hidden64=counts(15,15), hidden512=counts(1,1))
        self.assertEqual(list(verify(arm)), ['vector'])
        with self.assertRaises(ValueError):
            ctrl.rms.controls(out, 'candle-cuda')
        # A single 6656-wide input row can have several changed elements.
        arm['hidden512']['cotangents_changed'] = 7
        with self.assertRaises(ValueError):
            verify(arm)
        (out/'saved').mkdir()
        second = deepcopy(dict(arm, saved=True))
        second['head32']['cotangents_changed'] = 15
        self.assertEqual(list(verify(arm, second)), ['vector', 'saved'])
        for key in ('hidden32', 'head32', 'hidden64', 'hidden512'):
            with self.subTest(site=key), self.assertRaises(ValueError):
                verify({k:v for k,v in arm.items() if k != key}, second)
            for bad in (dict(rows=0), dict(scales_changed=0), dict(backward_rows=True),
                        dict(outputs_changed=5), dict(cotangents_changed=-1)):
                with self.subTest(site=key, bad=bad), self.assertRaises(ValueError):
                    verify(arm, second | {key: second[key] | bad})
        for key, limit in (('hidden512', 6656), ('hidden64', 15*6656), ('head32', 579904*128)):
            for field in ('outputs_changed','cotangents_changed'):
                with self.assertRaises(ValueError):
                    verify(arm | {key: arm[key] | {field: limit + 1}}, second)
        arm['hidden512']['cotangents_changed'] = 0
        with self.assertRaises(ValueError):
            verify(arm, second)

    def test_rms_arms_must_use_matching_inputs_and_respond_to_real_vjp_differences(self):
        rms = ctrl.rms
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            row = dict(rows=1000, scales_changed=77, outputs_changed=2, backward_rows=128, cotangents_changed=0)
            arm = dict(saved=False, head=row.copy(), hidden=row.copy())
            def check(*items):
                (out/'controls.json').write_text(json.dumps(items), encoding='utf-8')
                return rms.controls(out, 'candle-cuda')
            (out/'vector').mkdir()
            self.assertEqual(list(check(arm)), ['vector'])
            arm['head']['cotangents_changed'] = 11
            with self.assertRaises(ValueError):
                check(arm)
            (out/'saved').mkdir()
            second = dict(arm, saved=True)
            self.assertEqual(list(check(arm, second)), ['vector', 'saved'])
            for change in (dict(saved=False), dict(extra=1), dict(head=dict(row, rows=0)),
                           dict(hidden=dict(row, scales_changed=78)), dict(head=dict(row, cotangents_changed=True)),
                           dict(head=dict(row, cotangents_changed=129))):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    check(arm, second | change)
            arm['head']['cotangents_changed'] = 0
            with self.assertRaises(ValueError):
                check(arm, second)

    def test_rms_never_qualifies_and_rejects_changed_forward_or_unsanitized_metrics(self):
        rms, a = ctrl.rms, ctrl.artifact
        ref = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = ref/'child'
        out.mkdir()
        (ref/'manifest.json').write_bytes(b'{}')
        context = dict(source=self.source, manifest=ctrl.digest(ref/'manifest.json'), rms_diagnostic=True)
        def prepare(name, data):
            directory = out/name
            directory.mkdir(exist_ok=True)
            (directory/'native.f32le').write_bytes(data)
            packet = dict(schema='native-glimmer-training-v1', mode='numerical', source=self.source,
                          manifest=context['manifest'], details={'native':a.sha(data)})
            (directory/'receipt.json').write_text(json.dumps(packet), encoding='utf-8')
        prepare('vector', b'abcd')
        prepare('saved', b'abcd')
        def compare(_r, _s, _i, _a, _g, native):
            return dict(receipt_sha256=rms.RECEIPT, native_sha256=a.sha(native))
        def project(*args, **kwargs):
            self.assertEqual(kwargs, dict(include_ratios=True))
            return dict(matrix_rows=145, ratios=[[0,0,1,1,1]]*145, failed_rows=[])
        def replay(backend='candle-cuda'):
            request = dict(mode=rms.MODE, backend=backend)
            with patch.object(ctrl, 'matrix_failures', project):
                return ctrl.child_result(dict(request=request), out, context, ref, rms.RECEIPT)
        with patch.object(a,'WIDTH',4), patch.object(a,'verify_directory',return_value=rms.RECEIPT), \
             patch.object(a,'checked_result',side_effect=compare) as checked, \
             patch.object(rms,'controls',return_value=dict(vector={},saved={})), \
             patch.object(a,'decode',side_effect=lambda b: dict.fromkeys(
                 ('sft.logits','grpo.base','grpo.logits'),memoryview(b))):
            for backend in ('candle-cuda', 'mlx'):
                self.assertIs(replay(backend)['accepted'], False)
            self.assertEqual(checked.call_count, 4)
            prepare('saved', b'bcde')
            with self.assertRaisesRegex(ValueError, 'forward logits'):
                replay()
            checked.side_effect = ValueError('bad optimizer')
            with self.assertRaisesRegex(ValueError, 'bad optimizer'):
                replay()
        with self.assertRaises(ValueError):
            rms.rejected_metrics(ValueError('sft.logits: max abs, RMSE, cosine distance secrets'), 'sft.logits')
        for limit in (0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                rms.ratios(dict(observed=(1.,2.,3.), limits=(limit,1.,1.)))

    def test_supervised_commit_and_resumption_must_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/'manifest.json').write_bytes(b'{}')
            context = dict(manifest=ctrl.digest(out/'manifest.json'))
            details=dict(frozen='b'*64, step1='sha256:'+'1'*64,step2='sha256:'+'2'*64,
                         control='sha256:'+'2'*64, optimizer='3'*64,adapter='sha256:'+'4'*64,draws=2)
            request=dict(self.request,mode='supervised')
            def result(details):
                packet=dict(schema='native-glimmer-training-v1',mode='supervised',source=self.source,
                            manifest=context['manifest'],details=details)
                (out/'receipt.json').write_text(json.dumps(packet), encoding='utf-8')
                return ctrl.child_result(dict(request=request),out,context,out,'e'*64)
            with patch.object(ctrl.artifact,'checked_result',return_value=dict(receipt_sha256='e'*64)) as check:
                self.assertEqual(result(details)['updates'],2)
                self.assertEqual(check.call_count,1)
                for update in (dict(draws=1),dict(control=details['step1']),dict(adapter='fake'),dict(raw='forbidden')):
                    with self.assertRaises(ValueError):
                        result(dict(details,**update))
                check.return_value = dict(receipt_sha256='0'*64)
                with self.assertRaises(ValueError):
                    result(details)

    def test_flat_groups_advance_cursor_but_only_accepted_policy_can_resume(self):
        def digest(n):
            return 'sha256:'+str(n)*64
        steps=[dict(frozen='1'*64,adapter=digest(4),checkpoint=digest(6),flat=1,draws=2,bundles=[digest(1),digest(2)]),
               dict(frozen='1'*64,adapter=digest(5),checkpoint=digest(7),flat=1,draws=3,bundles=[digest(3)])]
        device=dict(backend='mlx',device='metal',compute_capability=None,observations=2,source='mlx-selected-stream')
        doc=dict(draw=dict(runtime_sha=self.source,target_backend='mlx-llama'))
        with tempfile.TemporaryDirectory() as temp, patch.object(ctrl.bridge,'validate_job_and_scope'):
            root=Path(temp)
            for i in range(1,4):
                path=root/f'g-job-{i}-000000000000000{i}'
                path.mkdir()
                policy=dict(policy_version='base' if i<3 else 'base-step-1',adapter_digest=None if i<3 else digest(4))
                trace=dict(prompt_token_ids=[1],sampled_token_ids=[2],processed_logprobs=[-1.],
                           action_mask=[0,1],policy_identity=policy)
                receipt=dict(trainable_tokens=2,flat_reward=i==1,bundle_digest=digest(i),mode='draw',run_id='job',
                             job_digest=digest(7),permission_digest=digest(8),dataset_manifest_digest=digest(9),
                             backend='mlx-llama',device=device,runtime_commit=self.source,policy=policy)
                witness=dict(scope={},samplers=[dict(trace=trace)]*2,device=device)
                for name,data in (('receipt',receipt),('witnesses',witness),('job',{}),
                                  ('rollout',dict(episodes=[dict(group_id=path.name)]*2))):
                    (path/(name+'.json')).write_text(json.dumps(data,separators=(',',':')), encoding='utf-8')
            status=ctrl.audit_groups(doc,root,'job',steps)
            self.assertEqual((status['updates'],status['draws'],status['flat_groups']),(2,3,1))
            self.assertEqual(status['grant']['permission_digest'],digest(8))
            self.assertEqual(status['commits'][1]['policy_adapter'],status['commits'][0]['adapter'])
            self.assertEqual(status['commits'][1]['bundles'],[digest(3)])
            (path/'receipt.json').write_text(json.dumps(dict(receipt,job_digest=digest(8))), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'permission scope'):
                ctrl.audit_groups(doc,root,'job',steps)
            (path/'receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
            for change in (dict(adapter=digest(4)),dict(draws=2),dict(bundles=[]),dict(bundles=[digest(1)]),dict(flat=0)):
                with self.assertRaises(ValueError):
                    ctrl.audit_groups(doc,root,'job',[steps[0],dict(steps[1],**change)])
            receipt['policy']['adapter_digest']=None
            (path/'receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
            with self.assertRaises(ValueError):
                ctrl.audit_groups(doc,root,'job',steps)

            # Replay the same flat/retry/committed structure through the explicit
            # staged mode. Each sampler and each training phase has a live check.
            doc['draw'].update(route='glimmer-bridge-mlx', load_policy=ctrl.bridge.capture_load_policy('glimmer-bridge-mlx'))
            doc['staged_grpo'] = ctrl.staged_grpo_estimate(ctrl.snapshots.staged_model('bf16'),
                                                           ctrl.POLICIES['mlx-nax-grpo-staged-v1'])
            for step in steps:
                step['preflight'] = []
            for i in range(1,4):
                path=root/f'g-job-{i}-{i:016x}'
                packet=json.loads((path/'receipt.json').read_text(encoding='utf-8'))
                packet['policy']['adapter_digest'] = None if i < 3 else digest(4)
                packet['mode']=ctrl.STAGED_DRAW
                packet.update(load_policy=doc['draw']['load_policy'], settled_prefix_cache_bytes=1 << 30,
                    stream_observation=dict(passes=4, layers_per_pass=52, layers_materialized=208,
                                            view_drains=208, vision_encoder_loaded=False))
                observed=json.loads((path/'witnesses.json').read_text(encoding='utf-8'))
                observed.update({k:packet[k] for k in ('load_policy','settled_prefix_cache_bytes','stream_observation')})
                (path/'receipt.json').write_text(json.dumps(packet), encoding='utf-8')
                (path/'witnesses.json').write_text(json.dumps(observed,separators=(',',':')), encoding='utf-8')
                row=dict(group=path.name, phase='sampler', baseline_bytes=1<<30, parent_bytes=2<<30,
                         active_bytes=0, host_available_bytes=72<<30)
                ledger=steps[int(i==3)]['preflight']
                ledger.append(row)
                if i>1:
                    ledger.append(dict(row,phase='training'))
            self.assertEqual(ctrl.audit_groups(doc,root,'job',steps),status)
            for change in (dict(mode='draw'), dict(stream_observation=None), dict(settled_prefix_cache_bytes=2<<30)):
                (path/'receipt.json').write_text(json.dumps(dict(packet,**change)), encoding='utf-8')
                with self.assertRaises(ValueError):
                    ctrl.audit_groups(doc,root,'job',steps)
            (path/'receipt.json').write_text(json.dumps(packet), encoding='utf-8')
            steps[0]['preflight'].pop(0)
            with self.assertRaisesRegex(ValueError, 'missing measured'):
                ctrl.audit_groups(doc,root,'job',steps)


if __name__ == '__main__':
    unittest.main()
