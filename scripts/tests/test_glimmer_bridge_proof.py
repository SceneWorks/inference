"""Metadata-only dispatch, source and evidence contract tests. No learned code runs."""
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.ci import glimmer_bridge_proof as bridge
from scripts.check_model_inference_policy import workflow_errors
from scripts.media_campaign_supervisor import RunResult, load_policy
from scripts.ci.wddm_process_memory import COUNTER


class BridgePlanTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix='glimmer-bridge-plan-')
        self.addCleanup(self.scratch.cleanup)
        self.inference = Path(self.scratch.name).resolve() / 'inference'
        self.consumer = Path(self.scratch.name).resolve() / 'devworks'
        for repo in (self.inference, self.consumer):
            repo.mkdir()
            self.git(repo, 'init', '-q')
            self.git(repo, 'config', 'user.name', 'Metadata controller fixture')
            self.git(repo, 'config', 'user.email', 'metadata@example.invalid')
        original = json.loads((bridge.ROOT / bridge.MANIFEST).read_bytes())
        # This fixture models the pinned runtime before Q8 publication, even
        # when the current workflow manifest has already acquired Q8 rows.
        original['builds'] = [row for row in original['builds'] if row['build'] not in bridge.Q8_MANIFEST_DESTINATIONS]
        self.file(self.inference, bridge.MANIFEST, json.dumps(original))
        self.file(self.inference, bridge.CANDIDATE_JOB, (bridge.ROOT / bridge.CANDIDATE_JOB).read_text(encoding='utf-8'))
        mlx_pin = f'[[package]]\nname = "pmetal-mlx-rs"\nsource = "git+https://github.com/SceneWorks/mlx-rs?rev={bridge.REVIEWED_MLX_REVISION}#{bridge.REVIEWED_MLX_REVISION}"\n'
        self.file(self.inference, 'Cargo.lock', mlx_pin)
        runtime = self.commit(self.inference)
        self.file(self.inference, 'scripts/ci/glimmer_bridge_proof.py', '# proof route')
        source = self.commit(self.inference)
        dependencies = ['candle-core', 'candle-nn', 'candle-kernels', 'runtime-macos', 'runtime-cuda', 'core-llm']
        declaration = lambda name: f'{name} = {{ git = "{bridge.INFERENCE_URL}", rev = "{runtime}" }}\n'
        self.file(self.consumer, 'Cargo.toml', '[workspace]\n[patch.crates-io]\n' + ''.join(map(declaration, dependencies[:3])))
        self.file(self.consumer, 'crates/devworks-engine/Cargo.toml', '[package]\nname = "devworks-engine"\n[features]\nglimmer-proof = ["local-inference"]\n[dependencies]\n' + declaration('core-llm'))
        self.file(self.consumer, 'crates/devworks-adapters/Cargo.toml', '[dependencies]\n' + ''.join(map(declaration, dependencies[3:5])))
        self.file(self.consumer, 'Cargo.lock', '\n'.join(f'[[package]]\nname = "{name}"\nsource = "git+{bridge.INFERENCE_URL}?rev={runtime}#{runtime}"' for name in dependencies)+'\n'+mlx_pin)
        self.file(self.consumer, 'rust-toolchain.toml', f'[toolchain]\nchannel = "{bridge.TOOLCHAIN}"\n')
        self.file(self.consumer, 'crates/devworks-adapters/src/local_inference/catalog.rs', f'pub const RUNTIME_COMMIT: &str = "{runtime}";\n')
        self.file(self.consumer, 'crates/devworks-engine/examples/glimmer_bridge.rs', '// metadata fixture; never executable')
        self.file(self.consumer, 'crates/devworks-engine/examples/glimmer_bridge/capture.rs', '// metadata fixture; never executable')
        self.file(self.consumer, 'crates/devworks-engine/examples/glimmer_bridge/evidence.rs', '// metadata fixture; never executable')
        self.file(self.consumer, 'tools/training-pilot/configs/glimmer-reference.json', json.dumps({'toolchain': {'backend_revision': runtime}}))
        devworks = self.commit(self.consumer)
        self.git(self.consumer, 'remote', 'add', 'origin', bridge.DEVWORKS_URL)
        self.git(self.consumer, 'update-ref', bridge.DEVWORKS_BRANCH, devworks)
        self.request = dict(source_sha=source, runtime_sha=runtime, devworks_sha=devworks,
                            model_manifest_sha256=bridge.digest(self.inference / bridge.MANIFEST), policy=bridge.POLICY_ID)

    def git(self, repo, *argv):
        return subprocess.check_output(['git', *argv], cwd=repo, text=True).strip()

    def file(self, repo, relative, content):
        file = repo / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding='utf-8')

    def commit(self, repo):
        self.git(repo, 'add', '.')
        self.git(repo, '-c', 'core.hooksPath=/dev/null', 'commit', '-qm', 'metadata fixture')
        return self.git(repo, 'rev-parse', 'HEAD')

    def plan(self, profile='glimmer-bridge-mlx', **changes):
        request = dict(self.request, **changes)
        return bridge.plan(profile, request, self.git(self.inference, 'rev-parse', 'HEAD'), self.consumer, self.inference)

    def test_both_routes_plan_with_exact_candidate_and_replayed_hash(self):
        for profile in bridge.ROUTES:
            with self.subTest(profile=profile):
                document = self.plan(profile)
                self.assertEqual(document['source']['revision'], self.request['source_sha'])
                self.assertEqual(document['devworks']['revision'], self.request['devworks_sha'])
                self.assertEqual(bridge.snapshots.bf16_inventory(document), document['staged_model'])
                self.assertEqual(document['model']['repo'], 'meta-models/Muse-Glimmer-1.5-30B')
                self.assertEqual(document['runtime_sha'], self.request['runtime_sha'])
                self.assertEqual(document['cli'], bridge.CUDA_CAPTURE_ARGS if profile.endswith('cuda') else bridge.CLI)
                self.assertEqual(document['verify_cli'], bridge.CUDA_VERIFY_ARGS if profile.endswith('cuda') else bridge.VERIFY_CLI)
                self.assertIsNone(document['verify_policy'].get('cudaDeviceUuid'))
                self.assertEqual(document['load_policy'], bridge.capture_load_policy(profile))
                if profile == 'glimmer-bridge-mlx':
                    self.assertEqual(document['mlx_memory']['cli'], bridge.MEMORY_CLI)
                    self.assertEqual(document['mlx_native']['revision'], bridge.REVIEWED_MLX_REVISION)
                    self.assertEqual(document['policy']['childFootprintCapBytes'], 96*bridge.GIB)
                    self.assertEqual(document['policy']['hostFreeReserveBytes'], 8*bridge.GIB)
                else:
                    self.assertIsNone(document['mlx_memory'])
                    self.assertIsNone(document['mlx_native'])
                    self.assertEqual(document['cuda_build']['cli'], bridge.CUDA_BUILD_CLI)
                    self.assertEqual(document['cuda_build']['policy']['backend'], 'windows-cpu')
                    self.assertEqual(document['policy']['childGpuCapBytes'], 80*bridge.GIB)
                self.assertEqual(bridge.sha(document), bridge.sha(self.plan(profile)))

    def test_hosted_metadata_plan_replays_from_isolated_run_source_and_consumer(self):
        workspace = Path(self.scratch.name).resolve().resolve() / 'runner-workspace'
        fresh = workspace / 'glimmer-bridge-src-12345-2'
        consumer = fresh / 'bridge-devworks'
        workspace.mkdir()
        shutil.copytree(self.inference, fresh)
        shutil.copytree(self.consumer, consumer)
        environment = dict(GITHUB_ACTIONS='true', GITHUB_EVENT_NAME='workflow_dispatch',
                           GITHUB_RUN_ID='12345', GITHUB_RUN_ATTEMPT='2', GITHUB_WORKSPACE=str(workspace),
                           GLIMMER_BRIDGE_CWD=fresh.name)
        previous = Path.cwd()
        try:
            os.chdir(fresh)
            bridge.require_run_checkout(fresh, consumer, environment)
            for profile in bridge.ROUTES:
                with self.subTest(profile=profile):
                    planned = self.plan(profile)
                    replayed = bridge.plan(profile, self.request, self.request['source_sha'], consumer, fresh)
                    self.assertEqual(planned, replayed)
                    self.assertEqual(bridge.sha(planned), bridge.sha(replayed))
            # Different run attempts, a stale checkout, or working from the old
            # default workspace must fail before executing any native command.
            old = workspace / 'glimmer-bridge-src-12345-1'
            stale_consumer = old / 'bridge-devworks'
            stale_consumer.mkdir(parents=True)
            for stale_source, candidate, env in ((old, consumer, environment),
                                                 (fresh, stale_consumer, environment),
                                                 (fresh, consumer, dict(environment, GITHUB_RUN_ATTEMPT='1')),
                                                 (fresh, consumer, dict(environment, GLIMMER_BRIDGE_CWD='.'))):
                with self.subTest(stale_source=stale_source, candidate=candidate, env=env), self.assertRaises(ValueError):
                    bridge.require_run_checkout(stale_source, candidate, env)
            os.chdir(old)
            with self.assertRaises(ValueError):
                bridge.require_run_checkout(fresh, consumer, environment)
        finally:
            os.chdir(previous)

    def test_requests_fail_closed_before_any_native_compute(self):
        for changes in ({'source_sha': '0'*40}, {'devworks_sha': '1'*40}, {'runtime_sha': '2'*40},
                        {'model_manifest_sha256': '3'*64}, {'policy': 'unbounded'}, {'repo': 'attacker/project'},
                        {'devworks_sha': 'feature/dw-f28'}, {'runtime_sha': self.request['source_sha']}):
            with self.subTest(changes=changes), self.assertRaises((ValueError, subprocess.CalledProcessError)):
                self.plan(**changes)
        for profile in ('all', '', 'glimmer-bridge-mlx-extra'):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                self.plan(profile)

    def test_reviewed_proof_and_q8_preparation_preserve_the_locked_runtime_pin(self):
        # These are the reviewed fresh-checkout route tests, cfg(test)
        # CUDA replay proof and SW-7611 pack-prep files, with no directory wildcard.
        for path in ('.github/workflows/real-weights.yml', '.github/workflows/model-inference-proofs.yml',
                     'scripts/tests/test_ci_workflow_policy.py', 'scripts/tests/test_model_workflow_routes.py',
                     'scripts/ci/glimmer_reference_test.py',
                     'crates/llm/candle-llm/src/provider/glimmer/tests.rs',
                     'crates/llm/candle-llm/examples/prepare_glimmer_candle_q8.rs',
                     'crates/llm/mlx-llm/examples/prepare_glimmer_mlx_q8.rs',
                     'crates/llm/test-support/glimmer_q8.rs',
                     'scripts/ci/real-weights/glimmer-q8/dev-host-slot.sh',
                     'scripts/ci/real-weights/glimmer-q8/prepare.sh',
                     'scripts/release/glimmer_q8.py', 'scripts/tests/test_glimmer_q8.py'):
            self.file(self.inference, path, '// metadata fixture only')
        changed = self.commit(self.inference)
        for profile in bridge.ROUTES:
            with self.subTest(profile=profile):
                document = self.plan(profile, source_sha=changed)
                self.assertEqual(document['source']['revision'], changed)
                self.assertEqual(document['runtime_sha'], self.request['runtime_sha'])
                self.assertEqual(document['devworks']['revision'], self.request['devworks_sha'])

    def test_non_proof_runtime_or_unreviewed_preparation_change_requires_a_new_consumer_pin(self):
        source = self.request['source_sha']
        for path in ('crates/native/src/lib.rs',
                     'crates/llm/candle-llm/src/provider/glimmer.rs',
                     'crates/llm/candle-llm/src/provider/glimmer/other_test.rs',
                     'crates/llm/mlx-llm/src/provider/glimmer.rs',
                     'crates/llm/mlx-llm/Cargo.toml', 'crates/llm/candle-llm/Cargo.toml', 'Cargo.lock',
                     'crates/contracts/core-llm/src/glimmer/config.json',
                     'crates/llm/mlx-llm/examples/prepare_glimmer_mlx_q8_extra.rs',
                     'crates/llm/test-support/glimmer_q8_extra.rs',
                     'scripts/ci/real-weights/glimmer-q8/unreviewed.sh',
                     'scripts/release/glimmer_q8_extra.py'):
            with self.subTest(path=path):
                self.git(self.inference, 'reset', '--hard', source)
                self.file(self.inference, path, '// outside reviewed proof-only paths')
                changed = self.commit(self.inference)
                with self.assertRaisesRegex(ValueError, 'non-bridge runtime files'):
                    self.plan(source_sha=changed, model_manifest_sha256=bridge.digest(self.inference / bridge.MANIFEST))

    def q8_row(self, backend):
        suffix = 'candle-q8-v4' if backend == 'candle' else 'mlx-q8-v3'
        return {'build': backend+'_q8', 'repository': f'SceneWorks/muse-glimmer-1.5-30b-{suffix}',
                'revision': 'd'*40, 'files': [{'path': name, 'size': 123, 'sha256': 'e'*64}
                 for name in ('config.json', 'model.safetensors.index.json', 'PRECISION.json',
                              'SOURCE_REVISION.json', 'model-00001-of-00001.safetensors')]}

    def manifest_revision(self, manifest):
        self.file(self.inference, bridge.MANIFEST, json.dumps(manifest))
        source = self.commit(self.inference)
        return source, bridge.digest(self.inference / bridge.MANIFEST)

    def test_q8_manifest_publication_can_change_full_workflow_hash_without_changing_bf16_pin(self):
        original = json.loads((self.inference / bridge.MANIFEST).read_bytes())
        before = self.plan()
        manifest = copy.deepcopy(original)
        manifest['builds'].extend([self.q8_row('mlx'), self.q8_row('candle')])
        source, digest = self.manifest_revision(manifest)
        for profile in bridge.ROUTES:
            with self.subTest(profile=profile):
                document = self.plan(profile, source_sha=source, model_manifest_sha256=digest)
                binding = document['model_manifest_binding']
                self.assertEqual(document['runtime_sha'], before['runtime_sha'])
                self.assertEqual(document['model'], before['model'])
                self.assertEqual(document['model_manifest_sha256'], digest)
                self.assertEqual(binding['workflow_manifest_sha256'], digest)
                self.assertEqual(binding['runtime_manifest_sha256'], self.request['model_manifest_sha256'])
                self.assertEqual(binding['bf16_manifest_row_sha256'], before['model_manifest_binding']['bf16_manifest_row_sha256'])
                self.assertEqual(binding['q8_builds_added'], ['mlx_q8', 'candle_q8'])
        with self.assertRaisesRegex(ValueError, 'manifest hash differs'):
            self.plan(source_sha=source)

    def test_manifest_must_preserve_every_original_row_and_accept_only_reviewed_q8_publications(self):
        source = self.request['source_sha']
        original = json.loads((self.inference / bridge.MANIFEST).read_bytes())
        changes = [lambda m: m['builds'][0].update(repository='foreign/bf16'),
                   lambda m: m['builds'][0].update(revision='a'*40),
                   lambda m: m['builds'][0]['files'][0].update(sha256='b'*64),
                   lambda m: m['builds'][0].update(reference_adapter_digest='c'*64),
                   lambda m: m['builds'][1].update(revision='a'*40),
                   lambda m: m.update(schema_version=99),
                   lambda m: m['builds'].append(dict(self.q8_row('mlx'), repository='foreign/q8')),
                   lambda m: m['builds'].append(dict(self.q8_row('mlx'), revision='main')),
                   lambda m: m['builds'].append(dict(self.q8_row('mlx'), files=[])),
                   lambda m: m['builds'].append(dict(self.q8_row('mlx'), build='unknown', repository=None)),
                   lambda m: m['builds'].append(copy.deepcopy(m['builds'][0]))]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                self.git(self.inference, 'reset', '--hard', source)
                manifest = copy.deepcopy(original)
                change(manifest)
                changed, digest = self.manifest_revision(manifest)
                with self.assertRaises(ValueError):
                    self.plan(source_sha=changed, model_manifest_sha256=digest)

    def test_cargo_lock_pin_mismatch_and_unreachable_consumer_ref(self):
        self.git(self.consumer, 'update-ref', '-d', bridge.DEVWORKS_BRANCH)
        with self.assertRaises(ValueError):
            self.plan()
        lock = self.consumer / 'Cargo.lock'
        text = lock.read_text(encoding='utf-8')
        lock.write_text(text.replace(self.request['runtime_sha'], 'b'*40, 2), encoding='utf-8')
        changed = self.commit(self.consumer)
        self.git(self.consumer, 'update-ref', bridge.DEVWORKS_BRANCH, changed)
        with self.assertRaisesRegex(ValueError, 'Cargo.lock inference pin differs'):
            self.plan(devworks_sha=changed)

    def test_exact_model_manifest_pins(self):
        manifest = json.loads((self.inference / bridge.MANIFEST).read_bytes())
        manifest['builds'][0]['revision'] = 'a'*40
        with self.assertRaises(ValueError):
            bridge.pinned_build(manifest)


class BridgeDispatchContractTests(unittest.TestCase):
    def test_only_two_explicit_dispatches_can_run_the_native_controller(self):
        workflow = yaml.safe_load((bridge.ROOT / '.github/workflows/real-weights.yml').read_text(encoding='utf-8'))
        events = workflow[True]
        self.assertEqual(set(events), {'workflow_dispatch'})
        self.assertLessEqual(len(events['workflow_dispatch']['inputs']), 25)
        self.assertIn('glimmer_bridge_request', events['workflow_dispatch']['inputs'])
        jobs = workflow['jobs']
        for profile, labels in [('glimmer-bridge-mlx', ['self-hosted', 'macOS', 'ARM64', 'rw-llm']),
                                ('glimmer-bridge-cuda', ['self-hosted', 'windows', 'cuda', 'real-weights'])]:
            job = jobs[profile]
            self.assertIn(profile, events['workflow_dispatch']['inputs']['profile']['options'])
            self.assertEqual(job['if'], f"github.event_name == 'workflow_dispatch' && inputs.profile == '{profile}'")
            self.assertEqual(job['needs'], 'glimmer-bridge-plan')
            self.assertEqual(job['runs-on'], labels)
            checkout = next(step for step in job['steps'] if step.get('with', {}).get('repository') == 'SceneWorks/DevWorks')
            self.assertEqual(checkout['with']['ref'], '${{ needs.glimmer-bridge-plan.outputs.devworks_sha }}')
            self.assertIs(checkout['with']['persist-credentials'], False)
            self.assertEqual(job['steps'][-1]['with']['if-no-files-found'], 'error')
        self.assertEqual(workflow_errors(workflow, 'real-weights.yml'), [])

    def test_self_hosted_checkouts_and_every_repository_step_share_run_attempt_root(self):
        workflow = yaml.safe_load((bridge.ROOT / '.github/workflows/real-weights.yml').read_text(encoding='utf-8'))
        cwd = '${{ env.GLIMMER_BRIDGE_CWD }}'
        checkout_group = '${{ format(\'glimmer-bridge-src-{0}-{1}\', github.run_id, github.run_attempt) }}'
        for profile in bridge.ROUTES:
            with self.subTest(profile=profile):
                job = workflow['jobs'][profile]
                self.assertEqual(job['env']['GLIMMER_BRIDGE_CWD'], checkout_group)
                source, consumer = job['steps'][:2]
                self.assertEqual(source['id'], 'bridge_source')
                self.assertEqual(source['with']['path'], cwd)
                self.assertEqual(source['with']['ref'], '${{ github.sha }}')
                self.assertEqual(consumer['id'], 'bridge_consumer')
                self.assertEqual(consumer['with']['path'], "${{ format('{0}/bridge-devworks', env.GLIMMER_BRIDGE_CWD) }}")
                self.assertEqual(consumer['with']['ref'], '${{ needs.glimmer-bridge-plan.outputs.devworks_sha }}')
                for checkout in (source, consumer):
                    self.assertEqual(checkout['with']['fetch-depth'], 0)
                    self.assertIs(checkout['with']['persist-credentials'], False)
                for step in job['steps'][2:]:
                    if 'run' in step:
                        self.assertEqual(step['working-directory'], cwd)
                        self.assertNotIn('if', step, 'repository commands must stop when checkout fails')
                diagnostic = next(step for step in job['steps'] if step.get('name', '').startswith('Upload sanitized bridge diagnostics'))
                self.assertEqual(diagnostic['if'], "always() && steps.bridge_source.outcome == 'success' && steps.bridge_consumer.outcome == 'success'")
                self.assertNotIn('if', job['steps'][-1])
                self.assertEqual(diagnostic['with']['if-no-files-found'], 'warn')
                slot = next(step for step in job['steps'] if step.get('name') == 'Use the dev-host build slot')
                self.assertNotIn('GITHUB_WORKSPACE', slot['run'])
                if profile == 'glimmer-bridge-cuda':
                    self.assertIn('Join-Path $PWD.Path "bridge-devworks"', slot['run'])
        helper = (bridge.ROOT / 'scripts/ci/real-weights/glimmer-bridge-mlx/dev-host-slot.sh').read_text(encoding='utf-8')
        self.assertIn('--worktree "$PWD/bridge-devworks"', helper)
        self.assertNotIn('GITHUB_WORKSPACE/bridge-devworks', helper)

    def test_no_reconstructed_sampling_fields(self):
        policy = {'policy_version': 'base'}
        trace = {'prompt_token_ids': [200000], 'sampled_token_ids': [42, 17], 'processed_logprobs': [-0.1, -0.8],
                 'action_mask': [0, 1, 1], 'policy_identity': policy}
        self.assertEqual(bridge.validate_trace(trace, policy), 2)
        for mutation in ({'sampled_token_ids': []}, {'processed_logprobs': [-0.1]}, {'processed_logprobs': [0.1, -0.8]},
                         {'action_mask': [1, 1, 1]}, {'policy_identity': {'policy_version': 'fake'}}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                bridge.validate_trace(dict(copy.deepcopy(trace), **mutation), policy)


class BridgeAcceptanceTests(unittest.TestCase):
    """Exercise the controller only, with intentionally synthetic JSON metadata."""

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix='glimmer-bridge-acceptance-')
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name).resolve()
        self.output = self.root / 'capture'
        self.output.mkdir()
        self.diagnostic = self.root / 'diagnostic'
        self.diagnostic.mkdir()
        self.run_id = 'glimmer-bridge-cuda-123-1'
        self.document = {'runtime_sha': 'a'*40, 'devworks': {'revision': 'b'*40},
                         'consumer_files': {'crates/devworks-engine/examples/glimmer_bridge/capture.rs': 'c'*64},
                         'verify_policy': bridge.verification_policy(bridge.POLICIES['glimmer-bridge-cuda'])}
        frozen = json.loads((bridge.ROOT / bridge.CANDIDATE_JOB).read_bytes())
        producer = 'sha256:' + 'c'*64
        scope = {'runtime': self.document['runtime_sha'], 'split': 'training',
                 'destination': 'local_native_training', 'template': frozen['template'],
                 'rights': ['resolved_prompts', 'sampled_tokens', 'tool_results', 'rewards', 'derived_artifacts'],
                 'effort': 'low', 'inference_only': ['lookup:7=42', 'gray_image_112', 'gray_video_112x2']}
        self.witnesses = {'scope': scope, 'task': {'scope': 'embedded string'}, 'samplers': []}
        self.put('witnesses.json', self.witnesses)
        scope_digest = bridge.witness_scope_digest(self.output / 'witnesses.json')
        permissions = 'sha256:' + hashlib.sha256(f'dw-688/disposable/v1/{scope_digest}'.encode()).hexdigest()
        self.job = dict(frozen, job_id=f'glimmer-{self.run_id}', dataset_digest=scope_digest,
                        producer_revision=producer, max_seq_len=4096)
        self.job['lora']['alpha_pattern'] = {r'mlp\.gate_proj': 3.0}
        self.rollout = {'schema_version': 'devworks.rollout_interchange.v1', 'producer_repo': 'SceneWorks/DevWorks',
                        'producer_revision': producer, 'split': 'training', 'dataset_manifest_digest': scope_digest,
                        'fixture_digest': 'sha256:'+'d'*64,
                        'permissions': {'permission_digest': permissions, 'training_authorized': True,
                                        'derived_data_authorized': True, 'denied_or_quarantined': False,
                                        'destination': 'local_native_training', 'external_use_approved': False}}
        self.receipt = {'policy': {'template': frozen['template']}, 'dataset_manifest_digest': scope_digest,
                        'witness_digest': 'sha256:'+bridge.digest(self.output / 'witnesses.json'),
                        'permission_digest': permissions, 'job_digest': 'sha256:'+'e'*64,
                        'bundle_digest': 'sha256:'+'f'*64}
        self.put('job.json', self.job)
        self.put('rollout.json', self.rollout)
        self.put('receipt.json', self.receipt)

    def put(self, name, value):
        (self.output / name).write_text(json.dumps(value, separators=(',', ':'), ensure_ascii=False), encoding='utf-8')

    def check_job_and_scope(self):
        return bridge.validate_job_and_scope(self.job, self.receipt, self.rollout, self.witnesses,
            self.document, self.run_id, bridge.witness_scope_digest(self.output / 'witnesses.json'),
            'sha256:' + bridge.digest(self.output / 'witnesses.json'))

    def test_scope_uses_raw_rust_serialization_and_refuses_duplicate_members(self):
        path = self.output / 'witnesses.json'
        raw_scope = '{"z":0.95,"x":"é"}'
        path.write_bytes(('{"task":{"scope":"decoy"},"scope":'+raw_scope+'}').encode())
        self.assertEqual(bridge.witness_scope_digest(path), 'sha256:'+hashlib.sha256(raw_scope.encode()).hexdigest())
        path.write_bytes(b'{"scope":{},"scope":{}}')
        with self.assertRaises(ValueError):
            bridge.witness_scope_digest(path)

    def test_persisted_job_seed_step_and_memory_mutations_fail(self):
        self.check_job_and_scope()
        original = self.job.copy()
        for field in ('seed', 'max_steps', 'memory_budget_bytes', 'max_seq_len'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'complete persisted job'):
                self.job = dict(original, **{field: original[field] + 1})
                self.check_job_and_scope()

    def test_integer_override_cannot_replace_serialized_f64(self):
        self.check_job_and_scope()
        self.job['lora']['alpha_pattern'] = {r'mlp\.gate_proj': 3}
        with self.assertRaisesRegex(ValueError, 'complete persisted job'):
            self.check_job_and_scope()

    def test_mutated_dataset_scope_or_witness_bytes_fail(self):
        self.check_job_and_scope()
        self.witnesses['scope']['inference_only'].append('other-data')
        self.put('witnesses.json', self.witnesses)
        # Even resealing the witness bytes does not authorize a new manifest.
        self.receipt['witness_digest'] = 'sha256:' + bridge.digest(self.output / 'witnesses.json')
        with self.assertRaisesRegex(ValueError, 'dataset scope differs'):
            self.check_job_and_scope()

    def verdict(self, files):
        return dict(schema_version=bridge.VERIFIED_SCHEMA, accepted=True, runtime_commit=self.document['runtime_sha'],
                    run_id=self.run_id, receipt_digest='sha256:'+files['receipt.json']['sha256'],
                    **{field: self.receipt[field] for field in bridge.IDENTITY_DIGESTS})

    def test_exact_native_verifier_must_join_all_identity_digests(self):
        files = bridge.capture_inventory(self.output)
        verdict = self.verdict(files)
        bridge.validate_verification(verdict, self.receipt, files, self.document, self.run_id)
        for field in (*bridge.IDENTITY_DIGESTS, 'receipt_digest', 'runtime_commit', 'run_id'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'persisted capture verifier'):
                bridge.validate_verification(dict(verdict, **{field: 'sha256:'+'9'*64}), self.receipt,
                                             files, self.document, self.run_id)
        self.receipt['job_digest'] = 'sha256:' + '1'*64
        self.put('receipt.json', self.receipt)
        files = bridge.capture_inventory(self.output)
        verdict['receipt_digest'] = 'sha256:' + files['receipt.json']['sha256']
        with self.assertRaisesRegex(ValueError, 'persisted capture verifier'):
            bridge.validate_verification(verdict, self.receipt, files, self.document, self.run_id)

    def test_controller_invokes_persisted_verifier_and_rejects_output_modification(self):
        files = bridge.capture_inventory(self.output)
        expected = self.verdict(files)
        def run_guarded(command, *, env, policy, stdout_path, require_gpu_sample, **kwargs):
            self.assertEqual(command, ['cargo', *bridge.VERIFY_CLI, str(self.output), self.run_id])
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(policy.backend, 'windows-cpu')
            self.assertFalse(require_gpu_sample)
            stdout_path.write_text(json.dumps(expected), encoding='utf-8')
            return RunResult(pid=1, returncode=0, peak_host_bytes=1, peak_gpu_bytes=None,
                             host_free_at_launch=1, gpu_free_at_launch=None, elapsed_seconds=1,
                             samples=(), admission={})
        with patch.object(bridge, 'identity', return_value=self.document['devworks']),                 patch.object(bridge, 'validate_admission'), patch.object(bridge, 'run_guarded', side_effect=run_guarded):
            result = bridge.verify_persisted_capture(self.output, files, self.document, self.run_id,
                                                     'cargo', self.root, {}, self.diagnostic)
            self.assertEqual(result['verdict'], expected)
        self.put('job.json', dict(self.job, seed=self.job['seed']+1))
        with self.assertRaisesRegex(ValueError, 'changed before metadata verification'),                 patch.object(bridge, 'identity', return_value=self.document['devworks']),                 patch.object(bridge, 'run_guarded') as guarded:
            bridge.verify_persisted_capture(self.output, files, self.document, self.run_id,
                                           'cargo', self.root, {}, self.diagnostic)
        guarded.assert_not_called()

    def test_in_draw_device_evidence_and_owned_cuda_samples_are_required(self):
        for route, device in [('glimmer-bridge-mlx', dict(backend='mlx', device='metal', compute_capability=None,
                                                         source='mlx-selected-stream', observations=6)),
                              ('glimmer-bridge-cuda', dict(backend='candle-cuda', device='cuda:0', compute_capability=[12,0],
                                                          source='cuda-current-context', observations=6))]:
            bridge.validate_device_receipt(device, route)
            for mutation in ({'observations': 0}, {'observations': 5}, {'source': 'capability-report'}, {'device': 'cpu'}):
                with self.subTest(route=route, mutation=mutation), self.assertRaises(ValueError):
                    bridge.validate_device_receipt(dict(device, **mutation), route)
        policy_path = self.root / 'policy.json'
        policy_path.write_text(json.dumps(bridge.POLICIES['glimmer-bridge-cuda']), encoding='utf-8')
        policy = load_policy(policy_path)
        completed = dict(scope='supervisor-owned-windows-job', root_pid=123, root_returncode=0,
                         waited_returncode=0, job_member_pids=[], owned_pids=[])
        process = dict(pid=123, returncode=0, admission={'cudaDeviceUuid': bridge.GPU0},
                       owned_completion=completed, peak_gpu_bytes=42)
        claim = dict(post_execution_verified=True, device_uuid=bridge.GPU0, physical_index=0,
                     lease_released=True, owned_execution_completion=completed)
        adapter = dict(cuda_uuid=bridge.GPU0, luid='luid_0x11111111_0x22222222', node_mask=1,
                       physical_node=0, counter=COUNTER)
        wddm = dict(accepted=True, basis=bridge.WDDM_BASIS, root_pid=123, adapter=adapter,
                    created_filetime=123456, positive_samples=2, sample_count=2, missing_active_polls=0,
                    dedicated_peak_bytes=50, phase_closed=True, reason=None)
        with patch.object(bridge, 'validate_admission'):
            bridge.validate_capture_supervision(process, claim, 'candle-cuda', policy, wddm=wddm)
            # An independent positive, root-bound WDDM result supplies attribution
            # when NVIDIA reports N/A. The supervisor's peak remains unknown.
            bridge.validate_capture_supervision(dict(process, peak_gpu_bytes=None), claim, 'candle-cuda', policy, wddm=wddm)
            for mutation in ({'peak_gpu_bytes': 0}, {'pid': 456}, {'admission': {'cudaDeviceUuid': 'other'}}):
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    bridge.validate_capture_supervision(dict(process, **mutation), claim, 'candle-cuda', policy, wddm=wddm)
            with self.assertRaises(ValueError):
                bridge.validate_capture_supervision(process, dict(claim, physical_index=1), 'candle-cuda', policy, wddm=wddm)
            with self.assertRaises(ValueError):
                bridge.validate_capture_supervision(process, claim, 'candle-cuda', policy)
            for mutation in ({'positive_samples':1}, {'dedicated_peak_bytes':0}, {'root_pid':456},
                             {'created_filetime':0}, {'sample_count':1}, {'missing_active_polls':1},
                             {'adapter':dict(adapter, physical_node=1)}, {'phase_closed':False},
                             {'accepted':False}, {'reason':'missing-active-dedicated-samples'}):
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    bridge.validate_capture_supervision(process, claim, 'candle-cuda', policy, wddm=dict(wddm, **mutation))

    def test_only_standalone_windows_compilation_reaps_completed_cargo_helpers(self):
        document = dict(self.document, cuda_build=bridge.cuda_build_plan())
        with patch.object(bridge, 'run_guarded', side_effect=RuntimeError('unverified Job')) as run:
            with self.assertRaisesRegex(RuntimeError, 'unverified Job'):
                bridge.build_cuda_capture(document, 'cargo', self.root, {}, self.diagnostic)
        args, kwargs = run.call_args
        self.assertEqual(args[0], ['cargo', *bridge.CUDA_BUILD_CLI])
        self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(kwargs['policy'].backend, 'windows-cpu')
        self.assertIs(kwargs['require_gpu_sample'], False)
        self.assertIs(kwargs['reap_metadata_descendants'], True)
        self.assertFalse((self.diagnostic / 'cuda-build.json').exists())

    def test_standalone_cuda_example_identity_rejects_wrong_artifact_and_changed_binary(self):
        target = self.root / 'target'
        executable = target / 'release' / 'examples' / 'glimmer_bridge.exe'
        executable.parent.mkdir(parents=True)
        # Minimal synthetic PE metadata, never executed.
        pe = bytearray(128)
        pe[:2] = b'MZ'
        pe[60:64] = (64).to_bytes(4, 'little')
        pe[64:68] = b'PE\0\0'
        pe[68:70] = (0x8664).to_bytes(2, 'little')
        pe[88:90] = (0x20b).to_bytes(2, 'little')
        executable.write_bytes(pe)
        record = dict(reason='compiler-artifact', target={'name':'glimmer_bridge', 'kind':['example'],
                     'crate_types':['bin'], 'src_path':str(self.root / bridge.BRIDGE_EXAMPLE_SOURCE)},
                     package_id='path+file:///devworks/crates/devworks-engine#0.1.0',
                     features=['glimmer-proof'], profile={'test':False}, executable=str(executable))
        stdout = self.root / 'cargo.jsonl'
        stdout.write_text(json.dumps(record)+'\n', encoding='utf-8')
        binary = bridge.compiled_cuda_example(stdout, self.root, target)
        self.assertEqual(binary['sha256'], bridge.digest(executable))
        self.assertEqual(bridge.check_compiled_capture({'executable':binary}, {'CARGO_TARGET_DIR':str(target)}), str(executable))
        for mutation in ({'target':dict(record['target'], src_path=str(self.root/'other.rs'))},
                         {'target':dict(record['target'], kind=['bin'])}, {'profile':{'test':True}},
                         {'features':[]}, {'executable':str(self.root/'foreign.exe')}):
            stdout.write_text(json.dumps(dict(record, **mutation))+'\n', encoding='utf-8')
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                bridge.compiled_cuda_example(stdout, self.root, target)
        executable.write_bytes(pe+b'changed')
        with self.assertRaisesRegex(ValueError, 'changed since'):
            bridge.check_compiled_capture({'executable':binary}, {'CARGO_TARGET_DIR':str(target)})

    def test_raw_capture_and_logs_are_retained_only_on_the_receiver(self):
        document = dict(self.document, route='glimmer-bridge-mlx', source={'revision': '4'*40},
                        model=bridge.pinned_build(json.loads((bridge.ROOT / bridge.MANIFEST).read_bytes())),
                        staged_model=bridge.snapshots.staged_model('bf16'),
                        policy=bridge.POLICIES['glimmer-bridge-mlx'], toolchain=bridge.TOOLCHAIN,
                        load_policy=bridge.capture_load_policy('glimmer-bridge-mlx'), model_manifest_sha256='a'*64,
                        model_manifest_binding={'runtime_manifest_sha256':'b'*64,'workflow_manifest_sha256':'a'*64,
                                                'bf16_manifest_row_sha256':'c'*64,'q8_builds_added':[]})
        document['verify_policy'] = bridge.verification_policy(document['policy'])
        document['mlx_memory'] = bridge.mlx_memory_plan(json.loads((bridge.ROOT / bridge.MANIFEST).read_bytes()))
        header = self.header(document)
        estimate = bridge.mlx_allocation_estimate(header, document)
        device = dict(backend='mlx', device='metal', compute_capability=None,
                      source='mlx-selected-stream', observations=6)
        self.receipt.update(schema_version='devworks.glimmer_bridge.v1', backend='mlx-llama', device=device,
                            trainable_tokens=2, attempts=['a','b'], targets=list(range(8)), flat_reward=False,
                            load_policy=document['load_policy'], settled_prefix_cache_bytes=bridge.GIB,
                            stream_observation=dict(passes=2,layers_per_pass=52,layers_materialized=104,view_drains=104,vision_encoder_loaded=False))
        self.witnesses['samplers'] = [{'answer':'RAW_DISPOSABLE_ANSWER'}]
        self.put('receipt.json', self.receipt)
        self.put('witnesses.json', self.witnesses)
        target = self.root / 'dev-host' / 'build'
        target.mkdir(parents=True)
        temporary = self.root / 'runner-temp'
        temporary.mkdir()
        env = dict(GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_ACTIONS='true', MODEL_PROOF_RUNNER_ENVIRONMENT='self-hosted',
                   GITHUB_RUN_ID='987', GITHUB_RUN_ATTEMPT='1', RUNNER_TEMP=str(temporary),
                   DEV_HOST_ROOT=str(target.parent), CARGO_TARGET_DIR=str(target))
        captured = RunResult(pid=1, returncode=0, peak_host_bytes=1, peak_gpu_bytes=None,
                             host_free_at_launch=1, gpu_free_at_launch=None, elapsed_seconds=1,
                             samples=(), admission={})
        def fake_capture(command, *, stdout_path, stderr_path, **kwargs):
            self.assertEqual(kwargs['static_floor_host_bytes'], estimate['host_estimate_bytes'])
            self.assertEqual(kwargs['host_estimate_source'], estimate['estimate_source'])
            self.assertEqual(kwargs['policy'].child_footprint_cap_bytes, 96*bridge.GIB)
            self.assertEqual(kwargs['policy'].host_free_reserve_bytes, 8*bridge.GIB)
            output = Path(command[-2])
            shutil.copytree(self.output, output)
            stdout_path.write_text('RAW_DISPOSABLE_ANSWER', encoding='utf-8')
            stderr_path.write_text('RAW_DRIVER_LOG', encoding='utf-8')
            return captured
        def fake_verifier(output, files, document, run_id, *args):
            verdict = self.verdict(files)
            return dict(command=['cargo', 'verify'], verdict=verdict, verdict_sha256='9'*64,
                        policy_sha256='1'*64, supervision={'pid':1, 'returncode':0, 'elapsed_seconds':1,
                                                          'peak_host_bytes':1, 'peak_gpu_bytes':None})
        native_setup = {'prebuilt':'verified existing archive','binding':{'revision':bridge.REVIEWED_MLX_REVISION}}
        def fake_setup(document, devworks, env, diagnostic):
            return dict(env, PMETAL_MLX_PREBUILT_DIR='/verified/mlx', PMETAL_METALLIB_PATH='/verified/mlx/mlx.metallib'), native_setup
        with patch.dict(os.environ, env, clear=True),                 patch.object(bridge.platform, 'system', return_value='Darwin'),                 patch.object(bridge.platform, 'machine', return_value='arm64'),                 patch.object(bridge.shutil, 'disk_usage', return_value=type('Disk', (), {'free':100*bridge.GIB})()),                 patch.object(bridge, 'verified_toolchain', return_value={'binaries':{'cargo':'cargo'}}),                 patch.object(bridge.snapshots, 'verify_bf16_bytes') as verified, patch.object(bridge.snapshots, 'stage_bf16', return_value=self.root) as staged,                 patch.object(bridge, 'setup_mlx_native', side_effect=fake_setup), patch.object(bridge, 'probe_mlx_memory', return_value=estimate), \
                patch.object(bridge, 'execution_claim', return_value=nullcontext({'post_execution_verified':True})),                 patch.object(bridge, 'run_guarded', side_effect=fake_capture),                 patch.object(bridge, 'validate_capture_supervision'),                 patch.object(bridge, 'validate_capture', side_effect=lambda output, *args: bridge.capture_inventory(output)),                 patch.object(bridge, 'verify_persisted_capture', side_effect=fake_verifier):
            bridge.execute(document, self.root)
            staged.assert_called_once()
            verified.assert_called_once_with(document, self.root)
        run_id = 'glimmer-bridge-mlx-987-1'
        uploaded = temporary / run_id
        diagnostic_upload = temporary / f'{run_id}-diagnostic'
        self.assertEqual({p.name for p in uploaded.iterdir()}, {'verification.json'})
        self.assertEqual({p.name for p in diagnostic_upload.iterdir()}, {'diagnostic.json'})
        for path in (uploaded/'verification.json', diagnostic_upload/'diagnostic.json'):
            self.assertNotIn('RAW_DISPOSABLE_ANSWER', path.read_text(encoding='utf-8'))
            self.assertNotIn('RAW_DRIVER_LOG', path.read_text(encoding='utf-8'))
        public = json.loads((uploaded/'verification.json').read_text(encoding='utf-8'))
        retained = Path(public['retained_local_capture'])
        self.assertTrue(retained.is_relative_to(target.parent/'campaigns'))
        self.assertEqual(public['capture_files'], bridge.capture_inventory(retained))
        self.assertEqual(public['admission_estimate'], estimate)
        self.assertEqual(public['mlx_native_setup'], native_setup)
        self.assertIn('RAW_DISPOSABLE_ANSWER', (retained/'witnesses.json').read_text(encoding='utf-8'))
        self.assertIn('RAW_DRIVER_LOG', (retained.parent/'diagnostics'/'capture.stderr.log').read_text(encoding='utf-8'))


    def test_cuda_execute_uses_direct_built_root_and_same_binary_metadata_verify(self):
        profile = 'glimmer-bridge-cuda'
        document = dict(self.document, route=profile, source={'revision':'4'*40},
                        model=bridge.pinned_build(json.loads((bridge.ROOT / bridge.MANIFEST).read_bytes())),
                        staged_model=bridge.snapshots.staged_model('bf16'),
                        policy=bridge.POLICIES[profile], toolchain=bridge.TOOLCHAIN,
                        load_policy=bridge.capture_load_policy(profile), cuda_build=bridge.cuda_build_plan(),
                        model_manifest_sha256='a'*64, model_manifest_binding={})
        completed = dict(scope='supervisor-owned-windows-job', root_pid=123, root_returncode=0,
                         waited_returncode=0, job_member_pids=[], owned_pids=[])
        claim = dict(post_execution_verified=True, device_uuid=bridge.GPU0, physical_index=0,
                     lease_released=True, claim_deadline_monotonic=42.0)
        from scripts.media_campaign_supervisor import OwnedCudaRunResult
        result = OwnedCudaRunResult(pid=123, returncode=0, peak_host_bytes=1, peak_gpu_bytes=None,
                                    host_free_at_launch=1, gpu_free_at_launch=1, elapsed_seconds=1,
                                    samples=(), admission={'cudaDeviceUuid':bridge.GPU0}, owned_completion=completed)
        adapter = dict(cuda_uuid=bridge.GPU0, luid='luid_0x11111111_0x22222222', node_mask=1,
                       physical_node=0, counter=COUNTER)
        wddm = dict(accepted=True, basis=bridge.WDDM_BASIS, root_pid=123, adapter=adapter,
                    created_filetime=123456, positive_samples=2, sample_count=2, missing_active_polls=0,
                    dedicated_peak_bytes=50, phase_closed=True, reason=None)
        self.receipt.update(schema_version='devworks.glimmer_bridge.v1', backend='candle-llama',
                            device={'backend':'candle-cuda','device':'cuda:0','compute_capability':[12,0], 'source':'cuda-current-context','observations':6},
                            trainable_tokens=2, attempts=['a','b'], targets=list(range(8)), flat_reward=False,
                            load_policy=document['load_policy'], settled_prefix_cache_bytes=bridge.GIB, stream_observation=None)
        self.put('receipt.json', self.receipt)
        target = self.root / 'dev-host' / 'build'
        target.mkdir(parents=True)
        temporary = self.root / 'runner-temp'
        temporary.mkdir()
        env = dict(GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_ACTIONS='true', MODEL_PROOF_RUNNER_ENVIRONMENT='self-hosted',
                   GITHUB_RUN_ID='987', GITHUB_RUN_ATTEMPT='1', RUNNER_TEMP=str(temporary),
                   DEV_HOST_ROOT=str(target.parent), CARGO_TARGET_DIR=str(target))
        executable = str(target/'release/examples/glimmer_bridge.exe')
        compiled = dict(executable=dict(path=executable, sha256='d'*64, size=123, target='glimmer_bridge', machine='x86_64-pc-windows-msvc'),
                        process={'pid':1, 'returncode':0, 'elapsed_seconds':1, 'peak_host_bytes':1, 'peak_gpu_bytes':None}, policy_sha256='1'*64)
        from unittest.mock import Mock
        probe = Mock()
        probe.summary.return_value = wddm
        probe.dedicated.record = {'samples':[[1,20],[2,50]], 'raw':'LOCAL ONLY'}
        def fake_capture(command, *, stdout_path, stderr_path, **kwargs):
            self.assertEqual(command[:2], [executable,'capture'])
            self.assertIs(kwargs['probe'], probe)
            self.assertIs(kwargs['on_spawn'], probe.bind_root)
            self.assertTrue(kwargs['require_gpu_sample'])
            self.assertFalse(kwargs.get('reap_metadata_descendants', False))
            self.assertTrue(kwargs['retain_owned_completion'])
            self.assertEqual(kwargs['policy'].child_gpu_cap_bytes, 80*bridge.GIB)
            self.assertEqual(kwargs['policy'].gpu_free_reserve_bytes, 6*bridge.GIB)
            self.assertEqual(kwargs['policy'].host_free_reserve_bytes, 8*bridge.GIB)
            shutil.copytree(self.output, Path(command[-2]))
            return result
        def fake_verifier(output, files, document, run_id, cargo, devworks, env, diagnostic, built):
            self.assertEqual(built, compiled)
            return dict(command=[executable,'verify'], verdict=self.verdict(files), verdict_sha256='9'*64,
                        policy_sha256='1'*64, supervision={'pid':1, 'returncode':0, 'elapsed_seconds':1,
                                                          'peak_host_bytes':1, 'peak_gpu_bytes':None})
        with patch.dict(os.environ, env, clear=True), patch.object(bridge.platform, 'system', return_value='Windows'),                 patch.object(bridge.platform, 'machine', return_value='AMD64'),                 patch.object(bridge.shutil, 'disk_usage', return_value=type('Disk', (), {'free':100*bridge.GIB})()),                 patch.object(bridge, 'verified_toolchain', return_value={'binaries':{'cargo':'cargo'}}),                 patch.object(bridge.snapshots, 'verify_bf16_bytes') as verified, patch.object(bridge.snapshots, 'stage_bf16', return_value=self.root) as staged,                 patch.object(bridge, 'selected_adapter', return_value=adapter),                 patch.object(bridge, 'build_cuda_capture', return_value=compiled),                 patch.object(bridge, 'check_compiled_capture', return_value=executable),                 patch.object(bridge, 'BridgeCudaProbe', return_value=probe),                 patch.object(bridge, 'execution_claim', return_value=nullcontext(claim)),                 patch.object(bridge, 'run_guarded', side_effect=fake_capture),                 patch.object(bridge, 'validate_admission'),                 patch.object(bridge, 'validate_capture', side_effect=lambda output, *args: bridge.capture_inventory(output)),                 patch.object(bridge, 'verify_persisted_capture', side_effect=fake_verifier):
            bridge.execute(document,self.root)
            staged.assert_called_once()
            verified.assert_called_once_with(document, self.root)
        public = json.loads((temporary/'glimmer-bridge-cuda-987-1'/'verification.json').read_text(encoding='utf-8'))
        self.assertEqual(public['cuda_attribution'], wddm)
        self.assertIsNone(public['supervision']['peak_gpu_bytes'])
        self.assertEqual(public['standalone_cuda_build']['executable']['sha256'], 'd'*64)
        self.assertNotIn('path',public['standalone_cuda_build']['executable'])
        self.assertNotIn('LOCAL ONLY',json.dumps(public))
        self.assertNotIn('samples',public['cuda_attribution'])

    def mlx_document(self):
        profile = 'glimmer-bridge-mlx'
        return dict(self.document, route=profile, load_policy=bridge.capture_load_policy(profile),
                    policy=bridge.POLICIES[profile],
                    mlx_memory=bridge.mlx_memory_plan(json.loads((bridge.ROOT / bridge.MANIFEST).read_bytes())))

    def header(self, document):
        return dict(schema_version=bridge.MEMORY_SCHEMA, runtime_commit=document['runtime_sha'],
                    backend='mlx-llama', required_bytes=7_492_763_096, working_room_bytes=0,
                    load_policy=document['load_policy'])

    def test_staged_memory_recipe_uses_native_header_and_keeps_live_guard_cap_and_reserve(self):
        document = self.mlx_document()
        header = self.header(document)
        estimate = bridge.mlx_allocation_estimate(header, document)
        self.assertEqual(estimate['host_estimate_bytes'], 30_959_673_880)
        self.assertEqual(estimate['host_estimate_bytes'] + document['policy']['hostFreeReserveBytes'], 39_549_608_472)
        self.assertEqual(document['policy']['childFootprintCapBytes'], 96*bridge.GIB)
        self.assertEqual(document['policy']['hostFreeReserveBytes'], 8*bridge.GIB)
        self.assertEqual(document['mlx_memory']['metadata_policy']['childFootprintCapBytes'], 32*bridge.GIB)
        self.assertEqual(document['mlx_memory']['metadata_policy']['hostFreeReserveBytes'], 8*bridge.GIB)
        for update in ({'runtime_commit':'b'*40}, {'required_bytes':1}, {'required_bytes':96*bridge.GIB},
                       {'working_room_bytes':-1}, {'backend':'cpu'}, {'load_policy':bridge.capture_load_policy('glimmer-bridge-cuda')}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                bridge.mlx_allocation_estimate(dict(header, **update), document)

    def test_memory_probe_runs_header_only_cli_and_validates_actual_packet(self):
        document = self.mlx_document()
        header = self.header(document)
        def fake_metadata(command, *, policy, stdout_path, require_gpu_sample, **kwargs):
            self.assertEqual(command, ['cargo', *bridge.MEMORY_CLI, str(self.root)])
            self.assertFalse(require_gpu_sample)
            self.assertEqual(policy.child_footprint_cap_bytes, 32*bridge.GIB)
            self.assertEqual(policy.host_free_reserve_bytes, 8*bridge.GIB)
            stdout_path.write_text(json.dumps(header), encoding='utf-8')
            return RunResult(pid=1, returncode=0, peak_host_bytes=1, peak_gpu_bytes=None, host_free_at_launch=1,
                             gpu_free_at_launch=None, elapsed_seconds=1, samples=(), admission={})
        with patch.object(bridge, 'validate_admission'), patch.object(bridge, 'run_guarded', side_effect=fake_metadata):
            result = bridge.probe_mlx_memory(document, 'cargo', self.root, self.root, {}, self.diagnostic)
        self.assertEqual(result, bridge.mlx_allocation_estimate(header, document))
        self.assertTrue((self.diagnostic/'memory-estimate.json').exists())

    def test_capture_evidence_requires_staged_decoder_vision_and_settled_prefix_budget(self):
        document = self.mlx_document()
        stream = dict(passes=3, layers_materialized=156, layers_per_pass=52, view_drains=156, vision_encoder_loaded=False)
        receipt = dict(load_policy=document['load_policy'], settled_prefix_cache_bytes=bridge.GIB, stream_observation=stream)
        bridge.validate_load_observation(receipt, receipt, document)
        for change in ({'stream_observation':None}, {'stream_observation':dict(stream, passes=4)},
                       {'stream_observation':dict(stream, view_drains=155)}, {'stream_observation':dict(stream, vision_encoder_loaded=True)},
                       {'settled_prefix_cache_bytes':bridge.GIB+1}, {'load_policy':bridge.capture_load_policy('glimmer-bridge-cuda')}):
            changed = dict(receipt, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                bridge.validate_load_observation(changed, changed, document)
        cuda = dict(document, route='glimmer-bridge-cuda', load_policy=bridge.capture_load_policy('glimmer-bridge-cuda'))
        resident = dict(load_policy=cuda['load_policy'], settled_prefix_cache_bytes=bridge.GIB, stream_observation=None)
        bridge.validate_load_observation(resident, resident, cuda)
        with self.assertRaises(ValueError):
            bridge.validate_load_observation(dict(resident, stream_observation=stream), resident, cuda)

    def test_mlx_setup_reuses_exact_reviewed_archive_helper_and_env(self):
        from scripts.release import glimmer_q8
        document = self.mlx_document()
        binding = dict(revision=bridge.REVIEWED_MLX_REVISION, deployment_target='26.2', build_type='Release',
                       inference_lock_sha256='a'*64, devworks_lock_sha256='b'*64)
        document['mlx_native'] = binding
        def helper(env, out):
            (out/'mlx-native.json').write_text(json.dumps({'prebuilt':'verified existing archive',
                'deployment_target':'26.2','build_type':'Release','sha256':glimmer_q8.MLX_FILES}), encoding='utf-8')
            return dict(env, PMETAL_MLX_PREBUILT_DIR='/verified', PMETAL_METALLIB_PATH='/verified/mlx.metallib')
        with patch.object(bridge, 'mlx_native_binding', return_value=binding), patch.object(glimmer_q8, 'mlx_environment', side_effect=helper) as called:
            native, summary = bridge.setup_mlx_native(document, self.root, {}, self.diagnostic)
        called.assert_called_once()
        self.assertEqual(native['PMETAL_MLX_PREBUILT_DIR'], '/verified')
        self.assertEqual(summary['verified_archive_hashes'], glimmer_q8.MLX_FILES)
        with patch.object(bridge, 'mlx_native_binding', return_value=dict(binding, revision='z'*40)), patch.object(glimmer_q8, 'mlx_environment') as called:
            with self.assertRaises(ValueError):
                bridge.setup_mlx_native(document, self.root, {}, self.diagnostic)
        called.assert_not_called()


    def test_mlx_supervision_requires_the_same_admitted_estimate(self):
        document = self.mlx_document()
        estimate = bridge.mlx_allocation_estimate(self.header(document), document)
        path = self.root/'policy.json'
        path.write_text(json.dumps(document['policy']), encoding='utf-8')
        policy = load_policy(path)
        admission = dict(staticFloorHostBytes=estimate['host_estimate_bytes'], hostEstimateBytes=estimate['host_estimate_bytes'],
                         hostEstimateSource=estimate['estimate_source'])
        process = dict(returncode=0, admission=admission)
        claim = dict(post_execution_verified=True)
        with patch.object(bridge, 'validate_admission'):
            bridge.validate_capture_supervision(process, claim, 'mlx', policy, estimate)
            with self.assertRaises(ValueError):
                bridge.validate_capture_supervision(process, claim, 'mlx', policy)
            for key in admission:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    bridge.validate_capture_supervision(dict(process, admission=dict(admission, **{key:'other'})),
                                                        claim, 'mlx', policy, estimate)


if __name__ == '__main__':
    unittest.main()
