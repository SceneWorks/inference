"""Plan and supervise one explicit DevWorks native Glimmer BF16 capture."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci.glimmer_bridge_wddm import BASIS as WDDM_BASIS, BridgeCudaProbe, selected_adapter
from scripts.ci.wddm_process_memory import validate_adapter
from scripts.ci import glimmer_model_snapshot as snapshots
from scripts.ci.glimmer_reference import MODEL_FILES, pinned_build
from scripts.ci.model_inference_proofs import owned_output, unlinked_path, verified_toolchain
from scripts.ci.model_proof_resources import (REGISTERED_CUDA_CARDS, execution_claim, metadata_policy_payload,
                                              shared_owned_completion)
from scripts.ci.sensenova_loop_assets import digest, offline_environment, write
from scripts.media_campaign_supervisor import (SupervisionError, canonical, load_policy, run_guarded,
                                               validate_admission, write_unaccepted_record)

DEVWORKS_URL = 'https://github.com/SceneWorks/DevWorks'
INFERENCE_URL = 'https://github.com/SceneWorks/inference'
DEVWORKS_BRANCH = 'refs/remotes/origin/feature/dw-f28'
MANIFEST = MODEL_FILES
CANDIDATE_JOB = 'crates/llm/testdata/glimmer/training/grpo_job.json'
TOOLCHAIN = '1.98.0'
REVIEWED_MLX_REVISION = '11d0ff7c81e628beaa548e1872db974c10529efe'
POLICY_ID = 'glimmer-bridge-bf16-v1'
ROUTES = {'glimmer-bridge-mlx': ('mlx', 'Darwin', 'arm64', 'mlx-llama'),
          'glimmer-bridge-cuda': ('candle-cuda', 'Windows', 'AMD64', 'candle-llama')}
ARTIFACTS = {'job.json', 'rollout.json', 'receipt.json', 'witnesses.json'}
EXAMPLE_CLI = ['run', '--release', '--locked', '-p', 'devworks-engine', '--features', 'glimmer-proof',
               '--example', 'glimmer_bridge', '--']
CLI = [*EXAMPLE_CLI, 'capture']
VERIFY_CLI = [*EXAMPLE_CLI, 'verify']
CUDA_BUILD_CLI = ['build', *EXAMPLE_CLI[1:-1], '--message-format=json']
CUDA_CAPTURE_ARGS = ['capture']
CUDA_VERIFY_ARGS = ['verify']
BRIDGE_EXAMPLE_SOURCE = 'crates/devworks-engine/examples/glimmer_bridge.rs'
MEMORY_CLI = [*EXAMPLE_CLI, 'memory']
MEMORY_SCHEMA = 'devworks.glimmer_bridge_memory.v1'
VERIFIED_SCHEMA = 'devworks.glimmer_bridge_verify.v1'
IDENTITY_DIGESTS = ('job_digest', 'bundle_digest', 'dataset_manifest_digest', 'permission_digest', 'witness_digest')
GIB = 1024**3
GPU0 = next(uuid for uuid, index in REGISTERED_CUDA_CARDS.items() if index == 0)
# The cap still covers the whole learned capture process tree. Resident CUDA keeps
# the same physical card and BF16 reference ceiling. Staged MLX prices admission
# from the pinned header and request bounds below after its separate metadata build.
BASE_POLICY = dict(schemaVersion=1, deadlineSeconds=10800, pollMillis=500, termGraceMillis=5000,
                   hostFreeReserveBytes=8*GIB, childFootprintCapBytes=96*GIB,
                   stdoutCapBytes=2**20, stderrCapBytes=8*2**20, eventCapBytes=32*2**20)
POLICIES = {'glimmer-bridge-mlx': dict(BASE_POLICY, backend='darwin-mlx'),
            'glimmer-bridge-cuda': dict(BASE_POLICY, backend='windows-cuda', cudaDeviceUuid=GPU0,
                                      gpuFreeReserveBytes=6*GIB, childGpuCapBytes=80*GIB)}


# The capture uses the exact official Glimmer BF16 inventory with one streamed
# decoder layer, a staged vision encoder and the bounded request policy below.
# The textual trunk is embedding + LM head + final norm, beside one decoder layer.
MLX_STAGED_TEXT_WEIGHT_FLOOR = 5_379_339_264 + 967_888_896
# Native provider header-only/geometry tests price 8,192 prompt *plus* 2,048
# decode positions using its larger normal 2,048-token prefill tile, even
# though capture enforces at most 8,192 total and sequential uses 512-token
# pieces. The request bound charges the staged tower and one bounded media
# pair separately; the header estimate already covers the active decoder layer.
MLX_REQUEST_TERMS = dict(text_request_bytes=2_900_098_944, staged_vision_weight_bytes=3_870_200_832,
                         vision_workspace_bytes=723_699_712, scoring_callback_allowance_bytes=51_724_288,
                         host_media_pair_allowance_bytes=2**20)
MLX_BRIDGE_PROCESS_ALLOWANCE = 4*GIB
MLX_ESTIMATE_SOURCE = 'official Glimmer BF16 staged header bound plus native bounded request and prefix/shard/process allowances'


def mlx_memory_plan(manifest):
    model, = [entry for entry in manifest['builds'] if entry['build'] == 'bf16']
    largest_shard = max(item['size'] for item in model['files'] if item['path'].endswith('.safetensors'))
    # A cold Rust build runs only in this metadata stage. It has its own guard;
    # the learned capture retains the original 96 GiB ceiling and live reserve.
    metadata = dict(metadata_policy_payload(POLICIES['glimmer-bridge-mlx']), deadlineSeconds=7200,
                    childFootprintCapBytes=32*GIB)
    return dict(cli=MEMORY_CLI, metadata_policy=metadata, staged_text_weight_floor=MLX_STAGED_TEXT_WEIGHT_FLOOR,
                request_workspace_terms=MLX_REQUEST_TERMS, request_workspace_bytes=sum(MLX_REQUEST_TERMS.values()),
                priced_geometry={'prompt_tokens': 8192, 'new_tokens': 2048, 'prefill_tile_tokens': 2048,
                                 'media_width': 112, 'media_height': 112, 'media_frames': 2},
                largest_pinned_shard_bytes=largest_shard, source_mapping_allowance_bytes=2*largest_shard,
                process_allowance_bytes=MLX_BRIDGE_PROCESS_ALLOWANCE, estimate_source=MLX_ESTIMATE_SOURCE)


def capture_load_policy(profile):
    residency = 'sequential' if profile == 'glimmer-bridge-mlx' else 'resident'
    return dict(layer_residency=residency, offload_policy=residency, prefix_cache_bytes=GIB,
                max_context_tokens=8192, max_new_tokens=2048, training_max_seq_len=4096)



def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def exact_sha(value, length=40):
    if not isinstance(value, str) or not re.fullmatch(rf'[0-9a-f]{{{length}}}', value):
        raise ValueError('bridge requires exact lowercase hexadecimal source and model digests')
    return value


def git(repo, *argv):
    return subprocess.run(['git', *argv], cwd=repo, check=True, capture_output=True,
                          text=True, encoding='utf-8', timeout=60).stdout.strip()


def identity(repo, expected):
    exact_sha(expected)
    if (Path(git(repo, 'rev-parse', '--show-toplevel')).resolve() != repo.resolve()
            or git(repo, 'rev-parse', 'HEAD') != expected
            or git(repo, 'status', '--porcelain', '--untracked-files=no')):
        raise ValueError('bridge checkout does not match exact clean source')
    return {'revision': expected, 'tree': git(repo, 'rev-parse', 'HEAD^{tree}')}


def require_ancestor(repo, parent, child):
    if subprocess.run(['git', 'merge-base', '--is-ancestor', parent, child], cwd=repo,
                      capture_output=True, timeout=60).returncode != 0:
        raise ValueError('source differs from the required feature ancestry')


def proof_path(path):
    # These are proof-only files allowed between the DevWorks runtime pin and the workflow SHA.
    return (path in {'.github/workflows/real-weights.yml', '.github/workflows/model-inference-proofs.yml',
                     'scripts/ci/glimmer_bridge_proof.py', 'scripts/tests/test_glimmer_bridge_proof.py',
                     'scripts/ci/glimmer_bridge_wddm.py', 'scripts/tests/test_glimmer_bridge_wddm.py',
                     'scripts/tests/test_ci_workflow_policy.py', 'scripts/tests/test_model_workflow_routes.py',
                     # SW-7596 replay proof is compiled only by provider/glimmer.rs's #[cfg(test)] mod tests.
                     'crates/llm/candle-llm/src/provider/glimmer/tests.rs',
                     # SW-7611 CPU-only Q8 packaging examples and their dedicated shared helper.
                     # No production provider, loader, contract or workspace/model manifest belongs here.
                     'crates/llm/candle-llm/examples/prepare_glimmer_candle_q8.rs',
                     'crates/llm/mlx-llm/examples/prepare_glimmer_mlx_q8.rs',
                     'crates/llm/test-support/glimmer_q8.rs',
                     'scripts/ci/real-weights/glimmer-q8/dev-host-slot.sh',
                     'scripts/ci/real-weights/glimmer-q8/prepare.sh',
                     'scripts/release/glimmer_q8.py', 'scripts/tests/test_glimmer_q8.py'}
            or path.startswith(('scripts/ci/real-weights/glimmer-bridge-',
                                'scripts/ci/glimmer_reference', 'scripts/tests/test_glimmer_reference')))


Q8_MANIFEST_DESTINATIONS = {
    'mlx_q8': 'SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v3',
    'candle_q8': 'SceneWorks/muse-glimmer-1.5-30b-candle-q8-v4',
}


def validate_q8_manifest_row(row):
    if (not isinstance(row, dict) or set(row) != {'build', 'repository', 'revision', 'files'}
            or not isinstance(row['build'], str) or row['build'] not in Q8_MANIFEST_DESTINATIONS
            or Q8_MANIFEST_DESTINATIONS[row['build']] != row['repository'] or not isinstance(row['files'], list)):
        raise ValueError('manifest extension must contain only reviewed SceneWorks Glimmer Q8 destinations')
    exact_sha(row['revision'])
    names = set()
    for file in row['files']:
        if (not isinstance(file, dict) or set(file) != {'path', 'size', 'sha256'} or type(file['size']) is not int or file['size'] <= 0
                or not isinstance(file['path'], str) or file['path'] in ('', '.', '..')
                or '/' in file['path'] or '\\' in file['path'] or file['path'] in names):
            raise ValueError('Glimmer Q8 publication lacks its exact immutable file inventory')
        names.add(file['path'])
        exact_sha(file['sha256'], 64)
    if (not {'config.json', 'model.safetensors.index.json', 'PRECISION.json', 'SOURCE_REVISION.json'} <= names
            or not any(name.endswith('.safetensors') for name in names)):
        raise ValueError('Glimmer Q8 publication lacks source, precision or safetensors inventory')


def manifest_binding(root, runtime):
    """Only Q8 publishing metadata may be added after the exact runtime pin.

    Preserve every existing publisher row (including the full BF16 row), not
    merely its repository label. The request still binds the entire current
    manifest SHA even when a reviewed Q8 row appears after the runtime pin.
    """
    original_bytes = subprocess.check_output(['git', 'show', f'{runtime}:{MANIFEST}'], cwd=root, timeout=60)
    current_bytes = (root / MANIFEST).read_bytes()
    original = json.loads(original_bytes, object_pairs_hook=unique_fields)
    current = json.loads(current_bytes, object_pairs_hook=unique_fields)
    original_rows = original['builds']
    current_rows = current['builds']
    original_names = [row['build'] for row in original_rows]
    current_names = [row['build'] for row in current_rows]
    if (len(set(original_names)) != len(original_names) or len(set(current_names)) != len(current_names)
            or {key: value for key, value in original.items() if key != 'builds'} !=
                {key: value for key, value in current.items() if key != 'builds'}
            or [row for row in current_rows if row['build'] in original_names] != original_rows):
        raise ValueError('runtime model manifest rows or schema changed; repin the consumer')
    additions = [row for row in current_rows if row['build'] not in original_names]
    for row in additions:
        validate_q8_manifest_row(row)
    bf16, = [row for row in current_rows if row['build'] == 'bf16']
    pinned_build(current)
    return {'runtime_manifest_sha256': hashlib.sha256(original_bytes).hexdigest(),
            'workflow_manifest_sha256': hashlib.sha256(current_bytes).hexdigest(),
            'bf16_manifest_row_sha256': sha(bf16), 'q8_builds_added': [row['build'] for row in additions]}


def validate_request(profile, request, expected, root=ROOT):
    if profile not in ROUTES or not isinstance(request, dict) or set(request) != {
            'source_sha', 'runtime_sha', 'devworks_sha', 'model_manifest_sha256', 'policy'}:
        raise ValueError('explicit Glimmer bridge request must bind the exact sources, model and policy')
    if request['policy'] != POLICY_ID or exact_sha(request['source_sha']) != exact_sha(expected):
        raise ValueError('bridge policy or workflow source differs')
    runtime = exact_sha(request['runtime_sha'])
    exact_sha(request['devworks_sha'])
    source = identity(root, expected)
    require_ancestor(root, runtime, expected)
    changed = git(root, 'diff', '--name-only', '--no-renames', runtime, expected).splitlines()
    if any(not proof_path(path) and path != MANIFEST for path in changed):
        raise ValueError('runtime pin differs from workflow source in non-bridge runtime files')
    if manifest_binding(root, runtime)['workflow_manifest_sha256'] != exact_sha(request['model_manifest_sha256'], 64):
        raise ValueError('Glimmer official model manifest hash differs')
    return source


def locked_runtime(devworks, runtime):
    """Check every inference dependency, including transitive lock sources, before Cargo runs."""
    expected_source = f'git+{INFERENCE_URL}?rev={runtime}#{runtime}'
    required = {'candle-core', 'candle-nn', 'candle-kernels', 'runtime-macos', 'runtime-cuda', 'core-llm'}
    manifests = {path: tomllib.loads((devworks / path).read_text(encoding='utf-8'))
                 for path in git(devworks, 'ls-files', '*Cargo.toml').splitlines()}
    dependencies = set()

    def visit(values):
        for key, value in values.items():
            if not isinstance(value, dict):
                continue
            url = value.get('git')
            if isinstance(url, str) and 'sceneworks/inference' in url.lower():
                if url != INFERENCE_URL or value.get('rev') != runtime or {'branch', 'tag'} & set(value):
                    raise ValueError('DevWorks manifest inference pin differs from the requested runtime')
                dependencies.add(value.get('package', key))
            visit(value)

    for manifest in manifests.values():
        visit(manifest)
    if not required <= dependencies:
        raise ValueError('DevWorks manifest is missing required inference dependencies')
    lock = tomllib.loads((devworks / 'Cargo.lock').read_text(encoding='utf-8'))
    packages = [p for p in lock['package'] if 'sceneworks/inference' in p.get('source', '').lower()]
    if not required <= {p['name'] for p in packages} or any(p['source'] != expected_source for p in packages):
        raise ValueError('DevWorks Cargo.lock inference pin differs from requested runtime')
    engine = manifests['crates/devworks-engine/Cargo.toml']
    example = 'crates/devworks-engine/examples/glimmer_bridge.rs'
    catalog = 'crates/devworks-adapters/src/local_inference/catalog.rs'
    capture = 'crates/devworks-engine/examples/glimmer_bridge/capture.rs'
    verifier = 'crates/devworks-engine/examples/glimmer_bridge/evidence.rs'
    consumer_config = 'tools/training-pilot/configs/glimmer-reference.json'
    if ('glimmer-proof' not in engine['features'] or engine['package']['name'] != 'devworks-engine'
            or example not in git(devworks, 'ls-files', example).splitlines()
            or tomllib.loads((devworks / 'rust-toolchain.toml').read_text(encoding='utf-8'))['toolchain']['channel'] != TOOLCHAIN):
        raise ValueError('DevWorks bridge CLI or reviewed native toolchain differs')
    declared = re.findall(r'pub const RUNTIME_COMMIT: &str = "([0-9a-f]{40})";', (devworks / catalog).read_text(encoding='utf-8'))
    config = json.loads((devworks / consumer_config).read_bytes())
    if declared != [runtime] or config['toolchain']['backend_revision'] != runtime:
        raise ValueError('DevWorks engine runtime identity or bridge config differs from Cargo pin')
    paths = sorted({*manifests, 'Cargo.lock', 'rust-toolchain.toml', catalog, example, capture, verifier, consumer_config})
    # Cargo.lock is text without a forced LF checkout in DevWorks; hash committed
    # bytes so metadata replay is independent of the Windows Git line ending setting.
    identities = {path: hashlib.sha256(subprocess.check_output(
        ['git', 'show', f'HEAD:{path}'], cwd=devworks, timeout=60)).hexdigest() for path in paths}
    if digest(devworks / capture) != identities[capture]:
        raise ValueError('DevWorks capture source bytes differ from the committed producer')
    return identities


def mlx_native_binding(root, devworks):
    # The prebuilt helper resolves the inference lock's mlx-rs revision. The
    # consumer must compile the exact same packages from that reviewed pin.
    pins = []
    for checkout in (root, devworks):
        lock = tomllib.loads((checkout / 'Cargo.lock').read_text(encoding='utf-8'))
        rows = [pkg for pkg in lock['package'] if 'sceneworks/mlx-rs' in pkg.get('source', '').lower()]
        expected = f'git+https://github.com/SceneWorks/mlx-rs?rev={REVIEWED_MLX_REVISION}#{REVIEWED_MLX_REVISION}'
        if ('pmetal-mlx-rs' not in {pkg['name'] for pkg in rows}
                or any(pkg['source'] != expected for pkg in rows)):
            raise ValueError('Glimmer MLX native archive does not match both reviewed runtime and DevWorks Cargo pins')
        pins.append(hashlib.sha256(subprocess.check_output(['git', 'show', 'HEAD:Cargo.lock'], cwd=checkout, timeout=60)).hexdigest())
    return dict(revision=REVIEWED_MLX_REVISION, deployment_target='26.2', build_type='Release',
                inference_lock_sha256=pins[0], devworks_lock_sha256=pins[1])


def plan(profile, request, expected, devworks, root=ROOT):
    source = validate_request(profile, request, expected, root)
    require_ancestor(devworks, request['devworks_sha'], DEVWORKS_BRANCH)
    return consumer_plan(profile, request, source, devworks, root)


def consumer_plan(profile, request, source, devworks, root):
    """Reconstruct compiler inputs from exact, independently authenticated Git objects.

    Live dispatch also requires both active branches above. Historical release
    replay resolves the original commit itself, even after feature retirement.
    """
    dev_source = identity(devworks, request['devworks_sha'])
    origin = git(devworks, 'remote', 'get-url', 'origin')
    if origin.removesuffix('.git').lower() != DEVWORKS_URL.lower():
        raise ValueError('bridge consumer must be the public SceneWorks/DevWorks repository')
    files = locked_runtime(devworks, request['runtime_sha'])
    manifest = json.loads((root / MANIFEST).read_bytes())
    model = pinned_build(manifest)
    return dict(schema='inference.glimmer_bridge_plan.v1', route=profile, source=source,
                devworks=dev_source, runtime_sha=request['runtime_sha'], request=request,
                consumer_files=files, model=model, staged_model=snapshots.staged_model('bf16'),
                model_manifest_sha256=digest(root / MANIFEST),
                model_manifest_binding=manifest_binding(root, request['runtime_sha']),
                candidate_job_sha256=digest(root / CANDIDATE_JOB),
                cli=CUDA_CAPTURE_ARGS if profile == 'glimmer-bridge-cuda' else CLI, policy=POLICIES[profile],
                load_policy=capture_load_policy(profile),
                mlx_memory=mlx_memory_plan(manifest) if profile == 'glimmer-bridge-mlx' else None,
                mlx_native=mlx_native_binding(root, devworks) if profile == 'glimmer-bridge-mlx' else None,
                cuda_build=cuda_build_plan() if profile == 'glimmer-bridge-cuda' else None,
                verify_cli=CUDA_VERIFY_ARGS if profile == 'glimmer-bridge-cuda' else VERIFY_CLI,
                verify_policy=verification_policy(POLICIES[profile]),
                toolchain=TOOLCHAIN, target_backend=ROUTES[profile][3])


def validate_trace(trace, policy):
    prompt, sample, probabilities = (trace[key] for key in ('prompt_token_ids', 'sampled_token_ids', 'processed_logprobs'))
    if (not prompt or not sample or len(probabilities) != len(sample)
            or any(type(token) is not int or not 0 <= token < 202048 for token in prompt + sample)
            or any(type(p) not in (float, int) or not math.isfinite(p) or p > 0 for p in probabilities)
            or trace['action_mask'] != [0] * len(prompt) + [1] * len(sample)
            or trace['policy_identity'] != policy):
        raise ValueError('bridge did not retain complete native token IDs, masks and processed log probabilities')
    return len(sample)


def verification_policy(capture_policy):
    # Verification reads the four bounded JSON artifacts. Keep it under its own
    # host-only supervisor budget; it has no model path or accelerator claim.
    return dict(metadata_policy_payload(capture_policy), deadlineSeconds=600,
                childFootprintCapBytes=16*GIB, stdoutCapBytes=2**20, stderrCapBytes=8*2**20)


def cuda_build_plan():
    # A cold standalone build may consume substantial linker RAM, but does
    # not execute the model. Keep a separate bounded host-only Job policy.
    build = dict(metadata_policy_payload(POLICIES['glimmer-bridge-cuda']), deadlineSeconds=7200,
                 childFootprintCapBytes=48*GIB, stdoutCapBytes=64*2**20, stderrCapBytes=16*2**20)
    return dict(cli=CUDA_BUILD_CLI, policy=build, target='glimmer_bridge', source=BRIDGE_EXAMPLE_SOURCE,
                machine='x86_64-pc-windows-msvc', attribution=WDDM_BASIS)


def unique_fields(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('duplicate field in bridge artifact')
        value[key] = item
    return value


def load_artifact(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def witness_scope_digest(path):
    """Hash the raw compact scope value emitted by the Rust producer.

    serde_json serializes this same scope to bytes when constructing the
    dataset manifest. Hash its original bytes, avoiding Python's equivalent
    but potentially different floating point or key-order formatting.
    """
    text = path.read_bytes().decode('utf-8')
    decoder = json.JSONDecoder(object_pairs_hook=unique_fields)
    # First validate the complete JSON document and unique fields. Then visit
    # only top-level members, not occurrences of the name in nested strings.
    if not isinstance(decoder.decode(text), dict):
        raise ValueError('bridge witnesses must be a JSON object')
    index = 1
    while index < len(text):
        key, end = decoder.raw_decode(text, index)
        if text[end] != ':':
            raise ValueError('bridge witnesses must retain compact producer serialization')
        value, after = decoder.raw_decode(text, end + 1)
        if key == 'scope':
            if not isinstance(value, dict):
                raise ValueError('bridge witness scope must be an object')
            return 'sha256:' + hashlib.sha256(text[end+1:after].encode('utf-8')).hexdigest()
        if text[after] == '}':
            break
        if text[after] != ',':
            raise ValueError('bridge witnesses must retain compact producer serialization')
        index = after + 1
    raise ValueError('bridge witnesses lack the exact serialized dataset scope')


def capture_inventory(output):
    if output.is_symlink() or not output.is_dir() or {p.name for p in output.iterdir()} != ARTIFACTS:
        raise ValueError('capture lacks the exact four artifacts')
    for path in output.iterdir():
        unlinked_path(path, output)
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= 8*2**20:
            raise ValueError('capture file exceeds the owned regular JSON evidence boundary')
    return {name: {'sha256': digest(output / name), 'size': (output / name).stat().st_size}
            for name in sorted(ARTIFACTS)}


def validate_device_receipt(device, route):
    cuda = route == 'glimmer-bridge-cuda'
    expected = {'backend': 'candle-cuda' if cuda else 'mlx', 'device': 'cuda:0' if cuda else 'metal',
                'compute_capability': [12, 0] if cuda else None,
                'source': 'cuda-current-context' if cuda else 'mlx-selected-stream',
                'observations': 6}
    if (not isinstance(device, dict) or device != expected
            or type(device['observations']) is not int):
        raise ValueError('bridge lacks six in-draw observations of its actual native device')


def validate_load_observation(receipt, witnesses, document):
    cuda = document['route'] == 'glimmer-bridge-cuda'
    expected = document['load_policy']
    settled = receipt['settled_prefix_cache_bytes']
    streamed = receipt['stream_observation']
    if (receipt['load_policy'] != expected or witnesses['load_policy'] != expected
            or witnesses['settled_prefix_cache_bytes'] != settled
            or witnesses['stream_observation'] != streamed
            or type(settled) is not int or not 0 <= settled <= expected['prefix_cache_bytes']):
        raise ValueError('capture residency, request geometry or prefix budget differs from its planned mode')
    if cuda:
        if streamed is not None:
            raise ValueError('resident CUDA bridge must not invent streaming observations')
        return
    if (not isinstance(streamed, dict) or set(streamed) != {
            'passes', 'layers_materialized', 'layers_per_pass', 'view_drains', 'vision_encoder_loaded'}
            or any(type(streamed[key]) is not int or streamed[key] <= 0 for key in (
                'passes', 'layers_materialized', 'layers_per_pass', 'view_drains'))
            or streamed['layers_per_pass'] != 52
            or streamed['layers_materialized'] != streamed['passes'] * streamed['layers_per_pass']
            or streamed['view_drains'] != streamed['layers_materialized']
            or streamed['vision_encoder_loaded'] is not False):
        raise ValueError('MLX bridge lacks actual sequential layer materialization/drains and staged vision readback')


def draw_job(frozen, run_id, scope_digest, producer):
    # DevWorks persists NativeTrainingJobSpec with f64 LoRA overrides. The
    # frozen input uses integer literals, which hash differently in JSON.
    lora = frozen['lora']
    typed = dict(lora, alpha_pattern={key: float(value) for key, value in lora['alpha_pattern'].items()})
    return dict(frozen, lora=typed, job_id=f'glimmer-{run_id}', dataset_digest=scope_digest,
                producer_revision=producer, max_seq_len=4096)


def validate_job_and_scope(job, receipt, rollout, witnesses, document, run_id, scope_digest, witness_digest):
    frozen = json.loads((ROOT / CANDIDATE_JOB).read_bytes())
    producer = 'sha256:' + document['consumer_files']['crates/devworks-engine/examples/glimmer_bridge/capture.rs']
    policy = receipt['policy']
    scope = witnesses['scope']
    if (scope['runtime'] != document['runtime_sha'] or scope['split'] != 'training'
            or scope['destination'] != 'local_native_training' or scope['template'] != policy['template']
            or scope['rights'] != ['resolved_prompts', 'sampled_tokens', 'tool_results', 'rewards', 'derived_artifacts']
            or scope['effort'] != 'low'
            or scope['inference_only'] != ['lookup:7=42', 'gray_image_112', 'gray_video_112x2']
            or receipt['dataset_manifest_digest'] != scope_digest
            or receipt['witness_digest'] != witness_digest
            or rollout['producer_revision'] != producer):
        raise ValueError('capture provenance or dataset scope differs from this exact authorized disposable producer')
    expected_job = draw_job(frozen, run_id, scope_digest, producer)
    if (canonical(job) != canonical(expected_job) or job['template'] != policy['template']
            or rollout['schema_version'] != 'devworks.rollout_interchange.v1'
            or rollout['dataset_manifest_digest'] != scope_digest):
        raise ValueError('complete persisted job and rollout do not bind the frozen BF16/GRPO contract')
    if (receipt['permission_digest'] != rollout['permissions']['permission_digest']
            or not rollout['permissions']['training_authorized'] or not rollout['permissions']['derived_data_authorized']
            or rollout['permissions']['denied_or_quarantined']
            or rollout['permissions']['destination'] != 'local_native_training'
            or rollout['permissions']['external_use_approved'] is not False
            or rollout['producer_repo'] != 'SceneWorks/DevWorks' or rollout['split'] != 'training'):
        raise ValueError('rollout and receipt digest or permission binding differs')
    if receipt['permission_digest'] != 'sha256:' + hashlib.sha256(
            f"dw-688/disposable/v1/{scope_digest}".encode()).hexdigest():
        raise ValueError('capture does not carry the built-in disposable permission binding')
    exact_sha(rollout['fixture_digest'].removeprefix('sha256:'), 64)
    for field in IDENTITY_DIGESTS:
        exact_sha(receipt[field].removeprefix('sha256:'), 64)
        if not receipt[field].startswith('sha256:'):
            raise ValueError('receipt digest must carry its canonical sha256 prefix')
    return frozen


def validate_capture(output, document, run_id):
    files = capture_inventory(output)
    job, rollout, receipt, witnesses = (load_artifact(output / name) for name in
                                         ('job.json', 'rollout.json', 'receipt.json', 'witnesses.json'))
    model = document['model']
    policy = receipt['policy']
    validate_device_receipt(receipt['device'], document['route'])
    validate_load_observation(receipt, witnesses, document)
    if witnesses['device'] != receipt['device']:
        raise ValueError('native device witness differs from the persisted capture receipt')
    if ((receipt['schema_version'], receipt['mode'], receipt['backend'], receipt['runtime_commit'], receipt['run_id']) !=
            ('devworks.glimmer_bridge.v1', 'capture', document['target_backend'], document['runtime_sha'], run_id)
            or (policy['base_family'], policy['base_model_repo'], policy['base_model_revision'],
                policy['base_config_sha256'], policy['policy_version']) != (
                    'glimmer', model['repo'], model['revision'], model['sha256']['config.json'], 'base')
            or policy.get('adapter_digest') is not None):
        raise ValueError('capture receipt runtime, observed native device or policy identity differs')
    frozen = validate_job_and_scope(job, receipt, rollout, witnesses, document, run_id,
                                    witness_scope_digest(output / 'witnesses.json'),
                                    'sha256:' + files['witnesses.json']['sha256'])
    scope = witnesses['scope']
    episodes = rollout['episodes']
    if len(episodes) != 2 or len(witnesses['samplers']) != 2 or len(witnesses['rewards']) != 2:
        raise ValueError('two independent native sampled and graded episodes are required')
    total = 0
    attempts = []
    scores = []
    for index, (episode, observation, reward) in enumerate(zip(episodes, witnesses['samplers'], witnesses['rewards'], strict=True)):
        sampler = observation['trace']
        if (observation['path'] not in ('reference', 'step_model')
                or not (observation['sampler'] == 'device' or observation['sampler'].startswith('host:'))
                or type(observation['seed']) is not int
                or observation['seed'] != int(hashlib.sha256(f'{run_id}-draw-{index}'.encode()).hexdigest()[:16], 16)):
            raise ValueError('native decode or sampler path was not observed')
        if (episode['policy'] != policy or len(episode['turns']) != 1 or episode['attempt_id'] != f'{run_id}-attempt-{index}'
                or episode['group_id'] != run_id or episode['episode_id'] != f'{run_id}-episode-{index}'
                or episode['retry_index'] != index or episode['task'] != scope['task']):
            raise ValueError('bridge episode policy or turn count differs')
        turn = episode['turns'][0]
        total += validate_trace(sampler, policy)
        if (len(sampler['prompt_token_ids']) + document['load_policy']['max_new_tokens']
                > document['load_policy']['training_max_seq_len']
                or len(sampler['sampled_token_ids']) > document['load_policy']['max_new_tokens']):
            raise ValueError('scored draw exceeds its planned training context or continuation budget')
        fields = ('prompt_token_ids', 'sampled_token_ids', 'processed_logprobs', 'sampling_support', 'action_mask', 'finish_reason')
        support = sampler['sampling_support']
        if (support['support_kind'] != 'top_k_top_p_filtered' or support['temperature'] != 1.0
                or abs(support['top_p'] - 0.95) > 1e-7 or support['top_k'] != 64):
            raise ValueError('native capture sampling distribution differs from the planned stochastic policy')
        if (any(turn[field] != sampler[field] for field in fields)
                or sampler['trace_context']['attempt_id'] != turn['attempt_id']
                or turn['attempt_id'] != f'{run_id}-draw-{index}'
                or turn['finish_reason'] != 'stop' or not episode['reward']['reproducible']):
            raise ValueError('rollout observations differ from the actual recorded native sampler')
        attempts.append(turn['attempt_id'])
        if (reward['schema_version'] != 'devworks.qualified_task_reward_witness.v1' or not reward['checks']
                or any(reward[key] != episode['reward'][key] for key in ('score', 'passed', 'grader_digest', 'evidence_digest', 'reproducible', 'outcome_kind'))
                or any(reward[key] != episode['task'][key] for key in ('task_id', 'case_identity', 'fixture_digest', 'repo_state_digest'))
                or any(witnesses['task'][key] != episode['task'][key] for key in ('task_id', 'case_identity'))):
            raise ValueError('rollout reward differs from the independently graded throwaway witness')
        scores.append(reward['score'])
    if len(set(entry['seed'] for entry in witnesses['samplers'])) != 2:
        raise ValueError('independent sampled attempts require distinct observed seed bindings')
    target_names = []
    for entry in receipt['targets']:
        projection, layer = entry['projection'], entry['layer']
        name = f'model.language_model.layers.{layer}.{projection}'
        rank = 2 if projection == 'self_attn.gate_proj' else 1
        alpha = 3.0 if projection == 'mlp.gate_proj' else 2.0
        dims = {'self_attn.q_proj': (6656, 4096), 'self_attn.k_proj': (6656, 256),
                'self_attn.gate_proj': (6656, 4096), 'self_attn.v_proj': (6656, 256),
                'self_attn.o_proj': (4096, 6656), 'mlp.gate_proj': (6656, 19968),
                'mlp.up_proj': (6656, 19968), 'mlp.down_proj': (19968, 6656)}
        if ((entry['in_features'], entry['out_features']) != dims.get(projection)
                or entry['rank'] != rank or entry['alpha'] != alpha
                or not math.isclose(entry['scale'], alpha/math.sqrt(rank), rel_tol=1e-12)
                or entry['lora_a_key'] != f'base_model.model.{name}.lora_A.weight'
                or entry['lora_b_key'] != f'base_model.model.{name}.lora_B.weight'):
            raise ValueError('native resolved LoRA target differs from frozen Glimmer contract')
        target_names.append(name)
    if target_names != frozen['lora']['target_modules']:
        raise ValueError('native resolved LoRA targets differ from frozen Glimmer modules')
    if (len(set(attempts)) != 2 or receipt['attempts'] != attempts or receipt['trainable_tokens'] != total
            or type(receipt['flat_reward']) is not bool or receipt['flat_reward'] != (abs(scores[0]-scores[1])/2 <= job['grpo']['reward_std_eps'])
            or len(receipt['targets']) != 8
            or sorted(entry['kind'] for entry in witnesses['continuations']) != ['image', 'tool', 'tool_result', 'video']):
        raise ValueError('bridge attempts, targets or continuation evidence is incomplete')
    for entry in witnesses['continuations']:
        trace = entry['trace']
        validate_trace(trace, policy)
        if (len(trace['prompt_token_ids']) + document['load_policy']['max_new_tokens'] > document['load_policy']['max_context_tokens']
                or len(trace['sampled_token_ids']) > document['load_policy']['max_new_tokens']):
            raise ValueError('continuation exceeds its planned serving context or token budget')
        if (trace['trace_context']['attempt_id'] != f"{run_id}-{entry['kind'].replace('_', '-')}"
                or trace['finish_reason'] != 'stop'):
            raise ValueError('missing continuation trace for this capture run')
    if files != capture_inventory(output):
        raise ValueError('capture bytes changed during validation')
    return files


def validate_verification(verdict, receipt, files, document, run_id):
    expected = dict(schema_version=VERIFIED_SCHEMA, accepted=True, runtime_commit=document['runtime_sha'],
                    run_id=run_id, receipt_digest='sha256:' + files['receipt.json']['sha256'],
                    **{field: receipt[field] for field in IDENTITY_DIGESTS})
    if not isinstance(verdict, dict) or verdict != expected or verdict['accepted'] is not True:
        raise ValueError('native persisted capture verifier did not attest the exact receipt and identities')


def native_executable_identity(executable, target):
    path = Path(executable)
    target = target.resolve()
    unlinked_path(path, target)
    if not path.is_absolute() or path.resolve() != path or not path.is_file() or path.name != 'glimmer_bridge.exe':
        raise ValueError('compiled bridge executable is outside the exact native build slot')
    # Inspect only the PE headers. Do not run the executable to identify it.
    with path.open('rb') as stream:
        dos = stream.read(64)
        if len(dos) != 64 or dos[:2] != b'MZ':
            raise ValueError('compiled bridge is not a Windows PE executable')
        offset, = struct.unpack_from('<I', dos, 0x3c)
        if offset < 64 or offset > path.stat().st_size - 26:
            raise ValueError('invalid bridge PE header location')
        stream.seek(offset)
        pe = stream.read(26)
        if pe[:4] != b'PE\0\0' or struct.unpack_from('<H', pe, 4)[0] != 0x8664 or struct.unpack_from('<H', pe, 24)[0] != 0x20b:
            raise ValueError('compiled bridge is not a native x86_64 Windows executable')
    return dict(path=str(path), sha256=digest(path), size=path.stat().st_size,
                target='glimmer_bridge', machine='x86_64-pc-windows-msvc')


def compiled_cuda_example(stdout, devworks, target):
    candidates = []
    with stdout.open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            if record.get('reason') != 'compiler-artifact' or record.get('target', {}).get('name') != 'glimmer_bridge':
                continue
            candidates.append(record)
    if len(candidates) != 1:
        raise ValueError('standalone CUDA build must report exactly one bridge example executable')
    artifact, = candidates
    info = artifact['target']
    if (info['kind'] != ['example'] or info['crate_types'] != ['bin']
            or Path(info['src_path']).resolve() != (devworks / BRIDGE_EXAMPLE_SOURCE).resolve()
            or not artifact['package_id'].startswith('path+file://')
            or 'glimmer-proof' not in artifact['features'] or artifact['profile']['test'] is not False
            or not isinstance(artifact['executable'], str)):
        raise ValueError('standalone CUDA build produced different package/example/source metadata')
    return native_executable_identity(artifact['executable'], target)


def build_cuda_capture(document, cargo, devworks, env, diagnostic):
    plan = document['cuda_build']
    policy_path = diagnostic / 'cuda-build-policy.json'
    write(policy_path, plan['policy'])
    metadata = load_policy(policy_path)
    command = [cargo, *CUDA_BUILD_CLI]
    stdout = diagnostic / 'cuda-build.stdout.jsonl'
    result = run_guarded(command, cwd=devworks, env=dict(env, CUDA_VISIBLE_DEVICES=''), policy=metadata,
                         stdout_path=stdout, stderr_path=diagnostic / 'cuda-build.stderr.log',
                         event_path=diagnostic / 'cuda-build.events.jsonl', require_gpu_sample=False,
                         reap_metadata_descendants=True)
    if result.returncode != 0:
        raise ValueError('standalone CUDA bridge build failed')
    process = asdict(result)
    validate_admission(process['admission'], policy_sha256=metadata.sha256)
    executable = compiled_cuda_example(stdout, devworks, Path(env['CARGO_TARGET_DIR']))
    if identity(devworks, document['devworks']['revision']) != document['devworks']:
        raise ValueError('DevWorks source changed during standalone build')
    record = dict(executable=executable, command=command, process=process, policy_sha256=metadata.sha256)
    write(diagnostic / 'cuda-build.json', record)
    return record


def check_compiled_capture(compiled, env):
    executable = compiled['executable']
    if native_executable_identity(executable['path'], Path(env['CARGO_TARGET_DIR'])) != executable:
        raise ValueError('standalone bridge executable changed since its verified build')
    return executable['path']


def verify_persisted_capture(output, files, document, run_id, cargo, devworks, env, diagnostic, compiled=None):
    # Revalidate source before asking the same locked consumer/example to verify
    # the four persisted files. The verifier independently reconstructs the
    # source-authorized task and job and recomputes typed Rust identity digests.
    if identity(devworks, document['devworks']['revision']) != document['devworks']:
        raise ValueError('DevWorks source changed before metadata verification')
    if files != capture_inventory(output):
        raise ValueError('capture files changed before metadata verification')
    receipt = load_artifact(output / 'receipt.json')
    policy_path = diagnostic / 'verify-policy.json'
    write(policy_path, document['verify_policy'])
    metadata = load_policy(policy_path)
    verify_env = dict(env, CUDA_VISIBLE_DEVICES='')
    verify_env.pop('SCENEWORKS_METAL_EXECUTION_LOCK_FD', None)
    command = ([check_compiled_capture(compiled, env), *CUDA_VERIFY_ARGS] if compiled is not None else [cargo, *VERIFY_CLI]) + [str(output), run_id]
    stdout = diagnostic / 'verify.stdout.log'
    result = run_guarded(command, cwd=devworks, env=verify_env, policy=metadata,
                         stdout_path=stdout, stderr_path=diagnostic / 'verify.stderr.log',
                         event_path=diagnostic / 'verify.events.jsonl', require_gpu_sample=False)
    if result.returncode != 0:
        raise ValueError('native persisted bridge verifier failed')
    process = asdict(result)
    validate_admission(process['admission'], policy_sha256=metadata.sha256)
    if compiled is not None:
        check_compiled_capture(compiled, env)
    verdict = load_artifact(stdout)
    validate_verification(verdict, receipt, files, document, run_id)
    if (files != capture_inventory(output)
            or identity(devworks, document['devworks']['revision']) != document['devworks']):
        raise ValueError('native verifier changed the persisted capture or verified source')
    return dict(command=command, verdict=verdict, verdict_sha256=digest(stdout),
                policy_sha256=metadata.sha256, supervision=process)


def mlx_allocation_estimate(header, document):
    plan = document['mlx_memory']
    if (document['route'] != 'glimmer-bridge-mlx' or not isinstance(header, dict)
            or set(header) != {'schema_version', 'runtime_commit', 'backend', 'required_bytes',
                               'working_room_bytes', 'load_policy'}
            or header['schema_version'] != MEMORY_SCHEMA or header['runtime_commit'] != document['runtime_sha']
            or header['backend'] != 'mlx-llama' or header['load_policy'] != document['load_policy']
            or type(header['required_bytes']) is not int or header['required_bytes'] < plan['staged_text_weight_floor']
            or type(header['working_room_bytes']) is not int or header['working_room_bytes'] < 0
            or plan['request_workspace_bytes'] <= 0):
        raise ValueError('native MLX metadata estimate does not bind the staged BF16 load and request policy')
    # Sum conservative load / request charges, retaining prefix, two pinned
    # source-shard mappings for a straddling layer and non-model process room.
    # These are source-derived allowances, never a measured peak.
    floor = (header['required_bytes'] + header['working_room_bytes'] + plan['request_workspace_bytes']
             + document['load_policy']['prefix_cache_bytes'] + plan['source_mapping_allowance_bytes']
             + plan['process_allowance_bytes'])
    if not 0 < floor <= document['policy']['childFootprintCapBytes']:
        raise ValueError('staged Glimmer estimate exceeds its unchanged external footprint ceiling')
    return dict(header=header, recipe=plan, host_estimate_bytes=floor, estimate_source=plan['estimate_source'])


def setup_mlx_native(document, devworks, env, diagnostic):
    from scripts.release.glimmer_q8 import MLX_FILES, mlx_environment
    if document['mlx_native'] != mlx_native_binding(ROOT, devworks):
        raise ValueError('planned MLX native library binding differs from the exact checked-out locks')
    # Reuse the reviewed Glimmer Release archive helper (including all four
    # pinned file hashes and the Metal compiler check on source fallback).
    native = mlx_environment(env, diagnostic)
    result = load_artifact(diagnostic / 'mlx-native.json')
    if (result['deployment_target'] != document['mlx_native']['deployment_target']
            or result['build_type'] != document['mlx_native']['build_type']
            or result['prebuilt'] not in ('verified existing archive', 'source fallback')
            or (result['prebuilt'] == 'verified existing archive' and result.get('sha256') != MLX_FILES)):
        raise ValueError('native MLX release setup differs from the reviewed archive binding')
    summary = dict(binding=document['mlx_native'], prebuilt=result['prebuilt'],
                   verified_archive_hashes=result.get('sha256'))
    return native, summary


def probe_mlx_memory(document, cargo, devworks, snapshot, env, diagnostic):
    policy_path = diagnostic / 'memory-policy.json'
    write(policy_path, document['mlx_memory']['metadata_policy'])
    metadata = load_policy(policy_path)
    command = [cargo, *MEMORY_CLI, str(snapshot)]
    stdout = diagnostic / 'memory.stdout.log'
    result = run_guarded(command, cwd=devworks, env=env, policy=metadata,
                         stdout_path=stdout, stderr_path=diagnostic / 'memory.stderr.log',
                         event_path=diagnostic / 'memory.events.jsonl', require_gpu_sample=False)
    if result.returncode != 0:
        raise ValueError('native header-only MLX bridge memory query failed')
    process = asdict(result)
    validate_admission(process['admission'], policy_sha256=metadata.sha256)
    allocation = mlx_allocation_estimate(load_artifact(stdout), document)
    write(diagnostic / 'memory-estimate.json', dict(command=command, estimate=allocation,
                                                   metadata_process=process, policy_sha256=metadata.sha256))
    return allocation


def validate_capture_supervision(process, claim, backend, policy, allocation=None, wddm=None):
    validate_admission(process['admission'], policy_sha256=policy.sha256)
    if process['returncode'] != 0 or claim['post_execution_verified'] is not True:
        raise ValueError('capture lacks completed physical-device supervision')
    if backend != 'candle-cuda':
        if (allocation is None or process['admission']['staticFloorHostBytes'] != allocation['host_estimate_bytes']
                or process['admission']['hostEstimateBytes'] != allocation['host_estimate_bytes']
                or process['admission']['hostEstimateSource'] != allocation['estimate_source']):
            raise ValueError('MLX capture does not bind the staged source-derived host admission estimate')
        return
    if (claim['device_uuid'] != GPU0 or claim['physical_index'] != 0
            or process['admission']['cudaDeviceUuid'] != GPU0
            or not shared_owned_completion(claim) or claim['lease_released'] is not True
            or process['owned_completion'] != claim['owned_execution_completion']
            or process['owned_completion'].get('scope') != 'supervisor-owned-windows-job'
            or process['owned_completion']['root_pid'] != process['pid']
            or process['owned_completion']['root_returncode'] != 0
            or (process['peak_gpu_bytes'] is not None and (type(process['peak_gpu_bytes']) is not int
                                                        or not 0 < process['peak_gpu_bytes'] <= policy.child_gpu_cap_bytes))):
        raise ValueError('capture lacks completed CUDA ownership on the leased physical GPU0')
    if (not isinstance(wddm, dict) or wddm.get('accepted') is not True or wddm.get('basis') != WDDM_BASIS
            or wddm.get('root_pid') != process['pid'] or wddm.get('adapter', {}).get('cuda_uuid') != GPU0
            or type(wddm.get('created_filetime')) is not int or wddm['created_filetime'] <= 0
            or type(wddm.get('positive_samples')) is not int or wddm['positive_samples'] < 2
            or type(wddm.get('sample_count')) is not int or wddm['sample_count'] < wddm['positive_samples']
            or type(wddm.get('missing_active_polls')) is not int or wddm['missing_active_polls'] != 0
            or type(wddm.get('dedicated_peak_bytes')) is not int
            or not 0 < wddm['dedicated_peak_bytes'] <= policy.child_gpu_cap_bytes
            or wddm.get('phase_closed') is not True or wddm.get('reason') is not None):
        raise ValueError('capture lacks independent attributable WDDM dedicated memory on the leased physical GPU0')
    validate_adapter(wddm['adapter'], GPU0)


def supervision_summary(process, policy_sha256):
    # The complete process, allocator and driver diagnostics stay on the host.
    return dict(policy_sha256=policy_sha256, root_pid=process['pid'], returncode=process['returncode'],
                elapsed_seconds=process['elapsed_seconds'], peak_host_bytes=process['peak_host_bytes'],
                peak_gpu_bytes=process['peak_gpu_bytes'])


def published_verification(document, run_id, run, attempt, host, machine, runner, retained,
                           files, receipt, process, claim, policy, verification, allocation=None, compiled=None, wddm=None, mlx_native=None):
    """Construct an allow-listed receipt for the public Actions evidence boundary.

    The exact native grant is local_native_training with external use forbidden.
    The token-bearing job/rollout/witnesses and raw logs must stay on this runner.
    """
    return dict(schema='inference.glimmer_bridge_capture.v1', accepted=True, plan_sha256=sha(document),
                route=document['route'], source=document['source'], devworks=document['devworks'],
                runtime_sha=document['runtime_sha'], model=document['model'], model_manifest_binding=document['model_manifest_binding'],
                model_manifest_sha256=document['model_manifest_sha256'], run_id=run, run_attempt=attempt,
                capture_id=run_id, runner=runner, host=host, machine=machine, toolchain=document['toolchain'],
                retained_local_capture=str(retained), capture_files=files, admission_estimate=allocation,
                mlx_native_setup=mlx_native, cuda_attribution=wddm, standalone_cuda_build=(dict(
                    executable={key: value for key, value in compiled['executable'].items() if key != 'path'},
                    supervision=supervision_summary(compiled['process'], compiled['policy_sha256'])) if compiled else None),
                receipt=dict(schema_version=receipt['schema_version'], backend=receipt['backend'],
                             device=receipt['device'], policy=receipt['policy'], load_policy=receipt['load_policy'],
                             settled_prefix_cache_bytes=receipt['settled_prefix_cache_bytes'],
                             stream_observation=receipt['stream_observation'],
                             trainable_tokens=receipt['trainable_tokens'], attempts=len(receipt['attempts']),
                             targets=len(receipt['targets']), continuation_observations=4,
                             flat_reward=receipt['flat_reward'], **{field: receipt[field] for field in IDENTITY_DIGESTS}),
                supervision=dict(**supervision_summary(process, policy.sha256),
                                 physical_device_uuid=claim.get('device_uuid'), physical_index=claim.get('physical_index'),
                                 lease_released=claim.get('lease_released'), post_execution_verified=claim['post_execution_verified']),
                persisted_verification=dict(verdict=verification['verdict'], verdict_sha256=verification['verdict_sha256'],
                                            supervision=supervision_summary(verification['supervision'], verification['policy_sha256'])))


def execute(document, devworks):
    profile = document['route']
    backend, host, machine, _ = ROUTES[profile]
    if (os.environ.get('GITHUB_EVENT_NAME') != 'workflow_dispatch' or os.environ.get('GITHUB_ACTIONS') != 'true'
            or os.environ.get('MODEL_PROOF_RUNNER_ENVIRONMENT') != 'self-hosted'
            or platform.system() != host or platform.machine().lower() != machine.lower()):
        raise ValueError('bridge execution requires an explicit native registered accelerator runner')
    run, attempt = os.environ['GITHUB_RUN_ID'], os.environ['GITHUB_RUN_ATTEMPT']
    if not (re.fullmatch(r'[1-9][0-9]*', run) and re.fullmatch(r'[1-9][0-9]*', attempt)):
        raise ValueError('invalid Actions run coordinate')
    run_id = f'{profile}-{run}-{attempt}'
    temporary = Path(os.environ['RUNNER_TEMP'])
    diagnostic_upload = owned_output(temporary / f'{run_id}-diagnostic', temporary)
    accepted_upload = temporary / run_id
    unlinked_path(accepted_upload, temporary)
    if accepted_upload.exists():
        raise ValueError('accepted bridge evidence upload must be fresh')
    env = offline_environment()
    env.pop('CANDLE_LLM_DEVICE', None)
    env.pop('PYTHONPATH', None)
    env['RUSTC_WRAPPER'] = ''
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if backend == 'candle-cuda':
        env['CUDA_VISIBLE_DEVICES'] = GPU0
    target = Path(env['CARGO_TARGET_DIR'])
    root = Path(env['DEV_HOST_ROOT'])
    if not target.resolve().is_relative_to(root.resolve()) or not target.is_dir():
        raise ValueError('DevWorks build must use its dev-host build slot')
    # Task-owned, receiver-controlled local evidence. Never put raw capture or
    # subprocess logs inside either public artifact-upload path.
    campaign = owned_output(root / 'campaigns' / 'inference' / 'sw-f411' / 'dw-688' / run_id, root)
    if os.name != 'nt':
        campaign.chmod(0o700)
    diagnostic = owned_output(campaign / 'diagnostics', campaign)
    output = campaign / 'unverified-capture'
    retained = campaign / 'verified-capture'
    diagnostic_coordinate = dict(schema='inference.glimmer_bridge_diagnostic.v1', capture_id=run_id,
                                 source=document['source'], devworks=document['devworks'], runtime_sha=document['runtime_sha'],
                                 retained_local_diagnostics=str(diagnostic))
    phase = 'metadata'
    cuda_probe = None
    cuda_evidence = None
    compiled = None
    mlx_native = None
    try:
        write(diagnostic / 'plan.json', document)
        write(diagnostic / 'policy.json', document['policy'])
        policy = load_policy(diagnostic / 'policy.json')
        if shutil.disk_usage(target).free < 20*GIB:
            raise ValueError('less than 20 GiB available at the DevWorks build slot')
        toolchain = verified_toolchain(env, root=devworks)
        write(diagnostic / 'toolchain.json', toolchain)
        if backend == 'mlx':
            phase = 'mlx-native-setup'
            env, mlx_native = setup_mlx_native(document, devworks, env, diagnostic)
        phase = 'model-staging'
        snapshot = snapshots.stage_bf16(document, diagnostic / 'model-disk.json')
        write(diagnostic / 'model.json', {'snapshot': str(snapshot), **document['staged_model']})
        cargo = toolchain['binaries']['cargo']
        allocation = None
        if backend == 'candle-cuda':
            phase = 'cuda-dedicated-memory-preflight'
            adapter = selected_adapter(GPU0)
            write(diagnostic / 'cuda-adapter.json', adapter)
            phase = 'standalone-cuda-build'
            compiled = build_cuda_capture(document, cargo, devworks, env, diagnostic)
            if selected_adapter(GPU0) != adapter:
                raise ValueError('selected CUDA UUID/LUID/node changed during standalone compile')
        if backend == 'mlx':
            phase = 'native-header-memory-estimate'
            allocation = probe_mlx_memory(document, cargo, devworks, snapshot, env, diagnostic)
        command = ([check_compiled_capture(compiled, env), *CUDA_CAPTURE_ARGS] if compiled is not None else [cargo, *CLI]) + [str(snapshot), str(output), run_id]
        phase = 'native-capture'
        deadline = time.monotonic() + policy.deadline_seconds
        options = {'require_owned_completion': True, 'original_deadline_monotonic': deadline,
                   'constraints': {'required_cuda_device_uuid': GPU0, 'required_cuda_physical_index': 0}} if backend == 'candle-cuda' else {}
        with execution_claim(backend, policy, diagnostic, env, **options) as claim:
            kwargs = {'retain_owned_completion': True, 'claim_deadline_monotonic': claim['claim_deadline_monotonic']} if backend == 'candle-cuda' else {}
            if backend == 'candle-cuda':
                cuda_probe = BridgeCudaProbe(policy, adapter, output)
                kwargs.update(probe=cuda_probe, on_spawn=cuda_probe.bind_root)
            if allocation is not None:
                kwargs.update(static_floor_host_bytes=allocation['host_estimate_bytes'],
                              host_estimate_source=allocation['estimate_source'])
            if 'SCENEWORKS_METAL_EXECUTION_LOCK_FD' in env:
                kwargs['pass_fds'] = (int(env['SCENEWORKS_METAL_EXECUTION_LOCK_FD']),)
            result = None
            try:
                result = run_guarded(command, cwd=devworks, env=env, policy=policy,
                                     stdout_path=diagnostic/'capture.stdout.log', stderr_path=diagnostic/'capture.stderr.log',
                                     event_path=diagnostic/'capture.events.jsonl',
                                     require_gpu_sample=(backend == 'candle-cuda'), **kwargs)
                if backend == 'candle-cuda':
                    claim['owned_execution_completion'] = result.owned_completion
            except Exception as error:
                if backend == 'candle-cuda':
                    claim['owned_execution_completion'] = getattr(error, 'owned_completion', None)
                raise
            finally:
                if cuda_probe is not None:
                    cuda_evidence = cuda_probe.summary(result.pid if result is not None else None,
                                                       result.owned_completion if result is not None else None)
                    write(diagnostic / 'cuda-dedicated-samples.json', cuda_probe.dedicated.record)
            if result.returncode != 0:
                raise ValueError(f'DevWorks bridge capture exited {result.returncode}')
        process = asdict(result)
        write(diagnostic / 'capture-supervision.json', {'command': command, 'process': process, 'device_claim': claim})
        validate_capture_supervision(process, claim, backend, policy, allocation, cuda_evidence)
        phase = 'model-verification'
        snapshots.verify_bf16_bytes(document, snapshot)
        phase = 'persisted-verification'
        files = validate_capture(output, document, run_id)
        verification = (verify_persisted_capture(output, files, document, run_id, cargo, devworks, env, diagnostic, compiled)
                        if compiled is not None else verify_persisted_capture(output, files, document, run_id, cargo, devworks, env, diagnostic))
        write(diagnostic / 'verifier-supervision.json', verification)
        receipt = load_artifact(output / 'receipt.json')
        if files != capture_inventory(output):
            raise ValueError('verified capture changed before local retention')
        output.rename(retained)
        summary = published_verification(document, run_id, run, attempt, host, machine, os.environ.get('RUNNER_NAME'),
                                         retained, files, receipt, process, claim, policy, verification, allocation, compiled, cuda_evidence, mlx_native)
        write(campaign / 'verification.json', summary)
        # Publish only the allow-listed verdict, hashes, counts and device facts.
        phase = 'sanitized-publication'
        uploaded = owned_output(accepted_upload, temporary)
        write(uploaded / 'verification.json', summary)
        write(diagnostic_upload / 'diagnostic.json', dict(diagnostic_coordinate, accepted=True))
    except Exception as error:
        if isinstance(error, SupervisionError):
            write_unaccepted_record(diagnostic / 'unaccepted.json', kind='glimmer-bridge', error=error,
                                    coordinate=f"{document['source']['revision']}/{run}/{attempt}")
        else:
            write(diagnostic / 'failure.json', {'accepted': False, 'error': type(error).__name__,
                                               'message': str(error)[:4096]})
        write(diagnostic_upload / 'diagnostic.json', dict(diagnostic_coordinate, accepted=False, phase=phase,
                                                          failure=type(error).__name__,
                                                          setup_reason='pinned-prebuilt-or-toolchain-preflight-failed' if phase == 'mlx-native-setup' else None,
                                                          guard_reason=error.reason if isinstance(error, SupervisionError) else None,
                                                          guard_spawned=error.pid is not None if isinstance(error, SupervisionError) else None,
                                                          mlx_native_setup=mlx_native, cuda_attribution=cuda_evidence))
        # Avoid echoing raw subprocess/verifier failure messages into the Actions log.
        raise RuntimeError(f'bridge failed during {phase}; see local diagnostics at {diagnostic}') from None
    finally:
        # A failed partial bundle has no accepted permission to leave the local
        # work directory. Keep the verified capture and local diagnostics only.
        if output.is_symlink() or output.is_file():
            output.unlink()
        elif output.exists():
            shutil.rmtree(output)


def require_run_checkout(root, consumer, environment):
    """Bind self-hosted verification/execution to the fresh run-attempt checkouts."""
    expected_run = environment['GITHUB_RUN_ID']
    expected_attempt = environment['GITHUB_RUN_ATTEMPT']
    if (environment.get('GITHUB_EVENT_NAME') != 'workflow_dispatch'
            or environment.get('GITHUB_ACTIONS') != 'true'
            or not re.fullmatch(r'[1-9][0-9]*', expected_run)
            or not re.fullmatch(r'[1-9][0-9]*', expected_attempt)):
        raise ValueError('bridge checkout requires an actual explicit Actions run coordinate')
    name = f'glimmer-bridge-src-{expected_run}-{expected_attempt}'
    workspace = Path(environment['GITHUB_WORKSPACE']).resolve()
    expected_root = workspace / name
    expected_consumer = expected_root / 'bridge-devworks'
    unlinked_path(expected_root, workspace)
    unlinked_path(expected_consumer, expected_root)
    if (environment.get('GLIMMER_BRIDGE_CWD') != name or root.resolve() != expected_root
            or consumer.resolve() != expected_consumer or Path.cwd().resolve() != expected_root):
        raise ValueError('bridge source and consumer must be the isolated checkout for this run attempt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('request', 'plan', 'verify', 'execute'))
    parser.add_argument('--devworks', type=Path, default=ROOT / 'bridge-devworks')
    args = parser.parse_args()
    profile = os.environ['GLIMMER_BRIDGE_PROFILE']
    request = json.loads(os.environ['GLIMMER_BRIDGE_REQUEST'])
    expected = os.environ['GITHUB_SHA']
    if args.phase == 'request':
        validate_request(profile, request, expected)
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as stream:
            stream.write(f"devworks_sha={request['devworks_sha']}\n")
        return
    if args.phase in ('verify', 'execute'):
        require_run_checkout(ROOT, args.devworks, os.environ)
    document = plan(profile, request, expected, args.devworks)
    calculated = sha(document)
    if args.phase == 'plan':
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as stream:
            stream.write(f'plan_sha256={calculated}\n')
        print(json.dumps(document, indent=2), flush=True)
        return
    if calculated != os.environ['GLIMMER_BRIDGE_PLAN_SHA256']:
        raise ValueError('runner plan differs from the hosted metadata plan')
    if args.phase == 'execute':
        execute(document, args.devworks)


if __name__ == '__main__':
    main()
