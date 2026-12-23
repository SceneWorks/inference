"""Metadata-only dispatch, source and evidence contract tests. No learned code runs."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import yaml

from scripts.ci import glimmer_bridge_proof as bridge
from scripts.check_model_inference_policy import workflow_errors


class BridgePlanTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix='glimmer-bridge-plan-')
        self.addCleanup(self.scratch.cleanup)
        self.inference = Path(self.scratch.name) / 'inference'
        self.consumer = Path(self.scratch.name) / 'devworks'
        for repo in (self.inference, self.consumer):
            repo.mkdir()
            self.git(repo, 'init', '-q')
            self.git(repo, 'config', 'user.name', 'Metadata controller fixture')
            self.git(repo, 'config', 'user.email', 'metadata@example.invalid')
        for relative in (bridge.MANIFEST, bridge.CANDIDATE_JOB):
            self.file(self.inference, relative, (bridge.ROOT / relative).read_text())
        runtime = self.commit(self.inference)
        self.file(self.inference, 'scripts/ci/glimmer_bridge_proof.py', '# proof route')
        source = self.commit(self.inference)
        dependencies = ['candle-core', 'candle-nn', 'candle-kernels', 'runtime-macos', 'runtime-cuda', 'core-llm']
        declaration = lambda name: f'{name} = {{ git = "{bridge.INFERENCE_URL}", rev = "{runtime}" }}\n'
        self.file(self.consumer, 'Cargo.toml', '[workspace]\n[patch.crates-io]\n' + ''.join(map(declaration, dependencies[:3])))
        self.file(self.consumer, 'crates/devworks-engine/Cargo.toml', '[package]\nname = "devworks-engine"\n[features]\nglimmer-proof = ["local-inference"]\n[dependencies]\n' + declaration('core-llm'))
        self.file(self.consumer, 'crates/devworks-adapters/Cargo.toml', '[dependencies]\n' + ''.join(map(declaration, dependencies[3:5])))
        self.file(self.consumer, 'Cargo.lock', '\n'.join(f'[[package]]\nname = "{name}"\nsource = "git+{bridge.INFERENCE_URL}?rev={runtime}#{runtime}"' for name in dependencies))
        self.file(self.consumer, 'rust-toolchain.toml', f'[toolchain]\nchannel = "{bridge.TOOLCHAIN}"\n')
        self.file(self.consumer, 'crates/devworks-adapters/src/local_inference/catalog.rs', f'pub const RUNTIME_COMMIT: &str = "{runtime}";\n')
        self.file(self.consumer, 'crates/devworks-engine/examples/glimmer_bridge.rs', '// metadata fixture; never executable')
        self.file(self.consumer, 'crates/devworks-engine/examples/glimmer_bridge/capture.rs', '// metadata fixture; never executable')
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
        file.write_text(content)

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
                self.assertEqual(document['model']['repo'], 'meta-models/Muse-Glimmer-1.5-30B')
                self.assertEqual(document['runtime_sha'], self.request['runtime_sha'])
                self.assertEqual(document['cli'], bridge.CLI)
                self.assertEqual(bridge.sha(document), bridge.sha(self.plan(profile)))

    def test_requests_fail_closed_before_any_native_compute(self):
        for changes in ({'source_sha': '0'*40}, {'devworks_sha': '1'*40}, {'runtime_sha': '2'*40},
                        {'model_manifest_sha256': '3'*64}, {'policy': 'unbounded'}, {'repo': 'attacker/project'},
                        {'devworks_sha': 'feature/dw-f28'}, {'runtime_sha': self.request['source_sha']}):
            with self.subTest(changes=changes), self.assertRaises((ValueError, subprocess.CalledProcessError)):
                self.plan(**changes)
        for profile in ('all', '', 'glimmer-bridge-mlx-extra'):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                self.plan(profile)

    def test_non_proof_runtime_change_requires_a_new_consumer_pin(self):
        self.file(self.inference, 'crates/native/src/lib.rs', '// native runtime changed')
        changed = self.commit(self.inference)
        with self.assertRaisesRegex(ValueError, 'non-bridge runtime files'):
            self.plan(source_sha=changed)

    def test_cargo_lock_pin_mismatch_and_unreachable_consumer_ref(self):
        self.git(self.consumer, 'update-ref', '-d', bridge.DEVWORKS_BRANCH)
        with self.assertRaises(ValueError):
            self.plan()
        lock = self.consumer / 'Cargo.lock'
        text = lock.read_text()
        lock.write_text(text.replace(self.request['runtime_sha'], 'b'*40, 2))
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
        workflow = yaml.safe_load((bridge.ROOT / '.github/workflows/real-weights.yml').read_text())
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

    def test_no_reconstructed_sampling_fields(self):
        policy = {'policy_version': 'base'}
        trace = {'prompt_token_ids': [200000], 'sampled_token_ids': [42, 17], 'processed_logprobs': [-0.1, -0.8],
                 'action_mask': [0, 1, 1], 'policy_identity': policy}
        self.assertEqual(bridge.validate_trace(trace, policy), 2)
        for mutation in ({'sampled_token_ids': []}, {'processed_logprobs': [-0.1]}, {'processed_logprobs': [0.1, -0.8]},
                         {'action_mask': [1, 1, 1]}, {'policy_identity': {'policy_version': 'fake'}}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                bridge.validate_trace(dict(copy.deepcopy(trace), **mutation), policy)


if __name__ == '__main__':
    unittest.main()
