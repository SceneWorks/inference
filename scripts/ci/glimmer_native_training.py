"""Manual native Glimmer training only. Receivers keep all raw draws, state and logs."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import glimmer_bridge_proof as bridge, glimmer_quant_native as guard
from scripts.ci import glimmer_adapter_reference_formats as peft, glimmer_model_snapshot as snapshots
from scripts.ci import glimmer_reference as bf16, glimmer_training_artifact as artifact
from scripts.ci import glimmer_reference_history as history, glimmer_training_rms as rms
from scripts.ci import glimmer_training_forward as forward, glimmer_training_fp32 as fp32
from scripts.ci import glimmer_training_reference as oracle, model_inference_proofs as native
from scripts.ci import glimmer_app_build as app_build, glimmer_native_misses as misses, glimmer_variants_artifact as variants
from scripts.ci import glimmer_pass_rules_build as build, glimmer_pass_rules_native as pass_rules
from scripts.ci.glimmer_quant_reference import mapping_block
from scripts.ci.model_proof_inputs import assess_inputs, validate_contract
from scripts.ci.model_proof_resources import metadata_policy_payload
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, run_guarded

NAME = 'glimmer-native-training'
FIELD = 'glimmer_qualification_request'
REGISTRY = 'scripts/ci/glimmer-native-training-proofs.json'
WORKFLOW = '.github/workflows/glimmer-native-training.yml'
CONSUMER = ROOT / 'bridge-devworks'
CAPTURE = 'crates/devworks-engine/examples/glimmer_bridge/capture.rs'
PROOFS = {
    'mlx': ('mlx-llm', 'models::qwen35::training::glimmer::qualification::proof', 'campaign', 'mlx-metal'),
    'candle-cuda': ('candle-llm', 'models::llama::glimmer_training::proof', 'cuda', 'candle-cuda'),
}
# Both fixed 512-token probes run inside the training process. Live GRPO
# also owns a separate sampler and keeps its original full policy.
BOUNDED_MLX = {
    'mlx-nax-bf16-512-v1': 'mlx-nax',
    'mlx-nax-cv-validation-bf16-512-v1': 'mlx-nax-cv-validation',
}
STAGED_GRPO = {
    'mlx-nax-grpo-staged-v1': 'mlx-nax',
    'mlx-nax-cv-validation-grpo-staged-v1': 'mlx-nax-cv-validation',
}
STAGED_DRAW = 'draw-staged-mlx'
POLICIES = {
    'gpu0': bridge.POLICIES['glimmer-bridge-cuda'],
    'gpu1': dict(bridge.POLICIES['glimmer-bridge-cuda'], cudaDeviceUuid=guard.oracle.GPU1),
    'mlx-nax': bridge.POLICIES['glimmer-bridge-mlx'],
    'mlx-nax-cv-validation': bridge.POLICIES['glimmer-bridge-mlx'],
    **{name: dict(bridge.POLICIES['glimmer-bridge-mlx'], childFootprintCapBytes=56 << 30)
       for name in BOUNDED_MLX},
    **{name: dict(bridge.POLICIES['glimmer-bridge-mlx'], childFootprintCapBytes=64 << 30)
       for name in STAGED_GRPO},
}
# The initial DW-688 proof revision predates serving adapted Glimmer policies.
UNADAPTED = 'f70a1b67b52e2147c4de82368aa14e2b99130374'


def registry(root=ROOT):
    doc = artifact.document((root / REGISTRY).read_bytes())
    rows = doc['proofs']
    if (set(doc) != {'proofs', 'schema_version'} or doc['schema_version'] != 1 or len(rows) != 2
            or {r['backend'] for r in rows} != set(PROOFS)):
        raise ValueError('expected two dedicated training proof declarations')
    for row in rows:
        package, module, feature, device = PROOFS[row['backend']]
        fqn = module + '::native_glimmer_training'
        source = 'crates/llm/' + package + '/src/' + module.replace('::', '/') + '.rs'
        target = package.replace('-', '_')
        expected = dict(backend=row['backend'], package=package, target=target, target_kind='lib',
                        execution_role='direct', source=source, fqn=fqn, expected_devices=[device],
                        cargo_profile='release', cargo_features=[feature, 'model-inference-proof'],
                        cargo_target_metadata=dict(name=target, kind=['lib'], crate_types=['lib']))
        if row['backend'] == 'mlx':
            expected['deployment_target'] = '26.2'
        contract = validate_contract(row, required=True)
        if (row != dict(expected, input_contract=contract) or contract['source_identity'] != source + '::' + fqn
                or [r['slot'] for r in contract['requirements']] != [
                    'sealed-model-shards', 'model-tokenizer', 'model-config', 'training-reference']):
            raise ValueError('native training registration differs from the exact proof body')
    return rows


def exact_request(request, source):
    keys = {'selection', 'source_sha', 'policy', 'backend', 'mode', 'training_reference', 'download_missing'}
    if (not isinstance(request, dict) or request.get('selection') != NAME or request.get('download_missing') is not True
            or request.get('source_sha') != bridge.exact_sha(source)
            or request.get('mode') not in ('numerical', 'supervised', 'grpo', rms.MODE, forward.MODE, fp32.MODE)
            or set(request) - {variants.FIELD, pass_rules.FIELD} != (keys | {'devworks_sha', 'runtime_sha'} if request['mode'] == 'grpo' else keys)):
        raise ValueError('expected a single exact native training selection and source')
    variants.requested(request, None if request['mode'] == 'numerical' else request['mode'])
    policy = request['policy']
    if policy not in POLICIES or request['backend'] != ('mlx' if policy.startswith('mlx-') else 'candle-cuda'):
        raise ValueError('wrong native device policy')
    pass_rules.requested(request, None if request['mode'] == 'numerical' else request['mode'])
    if policy in BOUNDED_MLX and request['mode'] not in ('numerical', 'supervised', rms.MODE, fp32.MODE):
        raise ValueError('bounded MLX training requires the fixed numerical or supervised case')
    if policy in STAGED_GRPO and request['mode'] != 'grpo':
        raise ValueError('staged GRPO requires live MLX draws')
    if request['mode'] == 'grpo':
        bridge.exact_sha(request['devworks_sha'])
        if request['runtime_sha'] != source or source == UNADAPTED or policy == 'gpu1':
            raise ValueError('live GRPO requires exact current adapted runtime and the registered draw device')
    ref = request['training_reference']
    if (not isinstance(ref, dict) or set(ref) != {'source_sha','run_id','run_attempt','artifact_id','artifact_sha256','gpu'}
            or type(ref['gpu']) is not int or ref['gpu'] not in (0, 1)
            or any(type(ref[k]) is not int or not 0 < ref[k] < 2**63 for k in ('run_id','run_attempt','artifact_id'))):
        raise ValueError('exact supervised reference artifact binding required')
    bridge.exact_sha(ref['source_sha'])
    bridge.exact_sha(ref['artifact_sha256'], 64)
    if request['mode'] == rms.MODE and (policy != rms.POLICIES[request['backend']] or ref != rms.REFERENCE):
        raise ValueError('RMS control requires the exact registered device policy and training oracle')
    if request['mode'] == forward.MODE and (policy != 'gpu1' or ref != rms.REFERENCE):
        raise ValueError('forward control requires original GPU1 and training oracle')
    if request['mode'] == fp32.MODE and (policy not in fp32.POLICIES[request['backend']] or ref != rms.REFERENCE):
        raise ValueError('FP32 control requires a registered device policy and the original training oracle')
    return POLICIES[policy]


def caller(text):
    profile = mapping_block(text, '      profile:')
    options, = [s.strip() for s in profile if s.strip().startswith('options: [')]
    field = mapping_block(text, f'      {FIELD}:')
    call = mapping_block(text, f'  {NAME}:')
    queue = mapping_block(text, 'concurrency:')
    select = f"github.event_name == 'workflow_dispatch' && inputs.profile == '{NAME}'"
    clause = '        ' + select + ' &&'
    if (options[10:-1].split(', ').count(NAME) != 1 or queue.count(clause) != 1
            or queue[queue.index(clause)+1] != "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"
            or '  cancel-in-progress: false' not in queue
            or not {'        type: string', '        required: false', "        default: '{}'"} <= set(field)
            or call != [f'  {NAME}:', '    needs: validate-selection', '    if: ' + select, '    permissions:',
                        '      contents: read', '      actions: read', '    uses: ./' + WORKFLOW,
                        '    with:', '      request: ${{ inputs.' + FIELD + ' }}']):
        raise ValueError('unregistered native training caller')
    return dict(field=field, call=call, queue=queue[queue.index(clause):queue.index(clause)+2])


def require_caller(env, request, source):
    ref = env['GITHUB_REF']
    event = artifact.document(Path(env['GITHUB_EVENT_PATH']).read_bytes())['inputs']
    if (env['GITHUB_ACTIONS'] != 'true' or env['GITHUB_EVENT_NAME'] != 'workflow_dispatch'
            or env['GITHUB_REPOSITORY'].lower() != 'sceneworks/inference'
            or not ref.startswith(('refs/heads/', 'refs/tags/')) or env['GITHUB_WORKFLOW_SHA'] != source
            or env['GITHUB_SHA'] != source or env['GITHUB_WORKFLOW_REF'] != f'SceneWorks/inference/{oracle.CALLER}@{ref}'
            or event['profile'] != NAME or canonical(artifact.document(event[FIELD])) != canonical(request)):
        raise ValueError('native training requires the exact registered public caller')


def mlx_512_estimate(staged, policy):
    # read_input checks both job files against the independent fixture seals.
    for name in ('supervised_job', 'grpo_job'):
        job = json.loads(oracle.spec.read_input(f'training/{name}.json'))
        if job['max_seq_len'] != 512 or len(job['lora']['target_modules']) != 8:
            raise ValueError('unexpected bounded MLX job geometry')
    largest = max(size for name, size in staged['file_sizes'].items() if name.endswith('.safetensors'))
    # glimmer_training_controller_budget_matches_the_exact_staged_jobs
    # prices activations, gradients, optimizer, one decoder layer and trunk.
    # Additionally cover both source mappings and non-model process overhead.
    training = 15_107_488_768 + 2 * largest + (4 << 30)
    # The supervised proof releases its trainer before the four-token serving
    # check. glimmer_proof bounds staged BF16 serving (including prefix, tower,
    # mappings and process) at 32 GiB. memory::check_profiles prices PEFT.
    # Charge the parent's full residual allowance even after release().
    post_drop = (4 << 30) + 16 * len(oracle.spec.factors()) * (16 << 10)
    serving = (32 << 30) + 1_677_283_328 + post_drop
    if max(training, serving) > policy['childFootprintCapBytes']:
        raise ValueError('staged MLX training or serving estimate exceeds policy')
    return dict(max_seq_len=512, largest_source_bytes=largest, training_bytes=training,
                post_drop_allowance_bytes=post_drop, staged_serving_bytes=serving,
                estimated_peak_bytes=max(training, serving))


def staged_grpo_estimate(staged, policy):
    # Same sealed targets and staged serving geometry as the short jobs.
    # The live job raises only the sequence bound. Its native regression
    # prices 4096 positions, including recomputation and optimizer state.
    short = mlx_512_estimate(staged, policy)
    post_drop = short['post_drop_allowance_bytes']
    training = 45_957_858_304 + 2 * short['largest_source_bytes'] + (4 << 30)
    sampler = short['staged_serving_bytes'] - post_drop
    # A draw is a synchronous child. Require a measured parent for each
    # spawn and again after child exit, before opening the next trainer.
    max_parent = (4 << 30) + post_drop
    peak = max(max_parent + sampler, training + post_drop)
    if peak > policy['childFootprintCapBytes']:
        raise ValueError('staged MLX live group exceeds policy')
    return dict(max_seq_len=4096, training_bytes=training, sampler_bytes=sampler,
                post_drop_allowance_bytes=post_drop, max_parent_bytes=max_parent,
                estimated_peak_bytes=peak)


def staged_grpo_admission():
    # The normal consumer uses only the previously replayed committed
    # inventory. Reject missing, foreign and stale qualification coordinates
    # before any staging. Release authentication stays in the candidate gate.
    from scripts.release import glimmer_qualification as gate
    doc, _, assistants, _ = gate.inventory(ROOT)
    rows, _ = gate._select_rows(doc, assistants, candidate=True)
    for adapter in (None, doc['adapters']['bf16']['digest']):
        row = rows.get(('mlx', 'bf16', gate.ORIGINAL, None, adapter))
        if not row:
            raise ValueError('missing qualified MLX BF16 base or standalone adapter')
        for kind in (('native', 'adapter') if adapter else ('native',)):
            gate.check_revision(row['proofs'][kind]['source_sha'])


def plan(request, source):
    return plan_for_source(request, native.repository_identity(source))


def plan_for_source(request, identity, *, replay_consumer=None):
    """Reconstruct a receipt using the exact producer tree, including its pre-training inventory."""
    source = identity['revision']
    policy = exact_request(request, source)
    proof, = [row for row in registry() if row['backend'] == request['backend']]
    old = request['training_reference']['source_sha']
    files, model = oracle.closure()
    ref = request['training_reference']
    files = history.checked_files('training', files, ref, ref, source)
    old_route = subprocess.check_output(['git','show',old + ':' + oracle.CALLER], cwd=ROOT).decode()
    route = (ROOT / oracle.CALLER).read_text(encoding='utf-8')
    if (oracle.caller_route(old_route) != oracle.caller_route(route)
            or bf16.pinned_build(json.loads(subprocess.check_output(['git','show',old+':'+bf16.MODEL_FILES], cwd=ROOT))) != model):
        raise ValueError('training reference caller or BF16 pin changed')
    draw = None
    if request['mode'] == 'grpo':
        route_name = 'glimmer-bridge-' + ('mlx' if request['backend'] == 'mlx' else 'cuda')
        binding = dict(source_sha=source, runtime_sha=source, devworks_sha=request['devworks_sha'],
                       model_manifest_sha256=digest(ROOT / bridge.MANIFEST), policy=bridge.POLICY_ID)
        if replay_consumer is None:
            native.unlinked_path(CONSUMER, ROOT)
            draw = bridge.plan(route_name, binding, source, CONSUMER)
        else:
            draw = bridge.consumer_plan(route_name, binding, identity, replay_consumer, ROOT)
    paths = [REGISTRY, WORKFLOW, proof['source'], 'scripts/ci/glimmer_native_training.py', history.PATH,
             'scripts/ci/glimmer_quant_native.py', 'scripts/ci/glimmer_bridge_proof.py',
             snapshots.SUPPLEMENT, 'scripts/ci/glimmer_model_snapshot.py', 'scripts/ci/glimmer_adapter_reference_formats.py',
             'scripts/ci/model-input-readers.json', 'scripts/ci/model_proof_inputs.py',
             'crates/llm/test-support/glimmer_training.rs', 'Cargo.lock', 'rust-toolchain.toml',
             *variants.plan_sources(request, source), *pass_rules.plan_sources(request, source)]
    if request['mode'] == rms.MODE:
        paths.extend(rms.SOURCES[request['backend']])
    if request['mode'] == forward.MODE:
        paths.extend(forward.SOURCES)
    # The v3 pass rules run the same binary with BF16 and then with FP32 activations.
    both = pass_rules.requested(request) is not None
    if request['mode'] == fp32.MODE or both:
        paths.extend(fp32.SOURCES[request['backend']])
    runner = guard.RUNNERS[request['backend']]
    if (BOUNDED_MLX | STAGED_GRPO).get(request['policy'], request['policy']) == 'mlx-nax-cv-validation':
        runner = [*native.NAX_ROUTES['nax-cv-validation']['labels'], 'rw-llm', 'real-weights']
    staged = snapshots.staged_model('bf16')
    extra = {}
    if request['policy'] in STAGED_GRPO:
        if replay_consumer is None:
            staged_grpo_admission()
        extra['staged_grpo'] = staged_grpo_estimate(staged, policy)
        paths.extend(('release/glimmer-evidence.json', 'scripts/release/glimmer_qualification.py'))
    if request['policy'] in BOUNDED_MLX:
        extra['mlx_512_estimate'] = mlx_512_estimate(staged, policy)
        if request['mode'] == rms.MODE:
            extra['mlx_rms_estimate'] = rms.mlx_estimate(extra['mlx_512_estimate'], policy)
    if request['mode'] == fp32.MODE or both:
        extra['fp32_estimate'] = fp32.estimate(request['backend'], staged, policy, extra.get('mlx_512_estimate'))
    if request['policy'] in BOUNDED_MLX or request['policy'] in STAGED_GRPO:
        paths.extend('crates/llm/mlx-llm/src/' + name for name in (
            'models/qwen35/training/glimmer.rs', 'load_memory.rs',
            'provider/glimmer_proof.rs', 'provider/glimmer_proof/memory.rs'))
    native_files = {path:digest(ROOT / path) for path in paths}
    evidence = 'release/glimmer-evidence.json'
    if replay_consumer is not None and evidence in native_files:
        native_files[evidence] = hashlib.sha256(subprocess.check_output(
            ['git', 'show', f'{source}:{evidence}'], cwd=ROOT)).hexdigest()
    return dict(schema='glimmer-native-training-plan-v1', request=request, source=identity, proof=proof,
                caller=caller(route), runner=runner, model=model, staged_model=staged,
                reference_files=files, policy=policy,
                native_files=native_files, draw=draw, **extra)


def metadata_policy(policy):
    return dict(metadata_policy_payload(policy), stdoutCapBytes=64 << 20, stderrCapBytes=16 << 20)


def metadata(argv, cwd, env, policy, work, label):
    # Compiler discovery only. Grant no accelerator claim to the metadata build.
    limit = metadata_policy(policy)
    path = work / f'{label}-policy.json'
    write(path, limit)
    stdout = work / f'{label}.stdout'
    process = run_guarded(argv, cwd=cwd, env=dict(env, CUDA_VISIBLE_DEVICES=''), policy=load_policy(path),
                          stdout_path=stdout, stderr_path=work / f'{label}.stderr', event_path=work / f'{label}.events',
                          require_gpu_sample=False, reap_metadata_descendants=os.name == 'nt')
    guard.verify_process(asdict(process), limit)
    write(work / f'{label}.json', dict(argv=argv, process=asdict(process)))
    return stdout


def compile_draw(doc, work):
    draw = doc['draw']
    env = offline_environment()
    env.update(RUSTUP_TOOLCHAIN=bridge.TOOLCHAIN, RUSTC_WRAPPER='', CARGO_BUILD_JOBS='4')
    if os.name == 'nt':
        root = Path(env.get('RUSTUP_HOME') or str(Path(env['USERPROFILE']) / '.rustup'))
        env['MODEL_PROOF_RUST_BIN'] = str(root / 'toolchains' / (bridge.TOOLCHAIN + '-x86_64-pc-windows-msvc') / 'bin')
    tools = native.verified_toolchain(env, root=CONSUMER)
    write(work / 'draw-rust.json', tools)
    cargo = tools['binaries']['cargo']
    if os.name == 'nt':
        built = bridge.build_cuda_capture(draw, cargo, CONSUMER, env, work)
        path = Path(bridge.check_compiled_capture(built, env))
    else:
        env, _ = bridge.setup_mlx_native(draw, CONSUMER, env, work)
        log = metadata([cargo, *bridge.CUDA_BUILD_CLI], CONSUMER, env, doc['policy'], work, 'draw-build')
        records = [artifact.document(line) for line in log.read_bytes().splitlines()]
        row, = [r for r in records if r.get('reason') == 'compiler-artifact' and r['target']['name'] == 'glimmer_bridge']
        path = Path(row['executable'])
        native.unlinked_path(path, Path(env['CARGO_TARGET_DIR']))
        if (not path.is_absolute() or path.name != 'glimmer_bridge' or row['target']['kind'] != ['example']
                or row['target']['crate_types'] != ['bin'] or row['profile']['test'] is not False
                or 'glimmer-proof' not in row['features'] or not row['package_id'].startswith('path+file://')
                or Path(row['target']['src_path']).resolve() != (CONSUMER / bridge.BRIDGE_EXAMPLE_SOURCE).resolve()
                or subprocess.check_output(['lipo','-archs',str(path)],text=True).strip() != 'arm64'):
            raise ValueError('expected one exact native DevWorks Metal draw executable')
    return dict(executable=str(path), executable_sha256=digest(path), producer=draw['consumer_files'][CAPTURE],
                runtime=draw['runtime_sha'], backend=draw['target_backend'],
                device='metal' if draw['target_backend'] == 'mlx-llama' else 'cuda:0')


def tagged(value):
    if not isinstance(value, str) or not re.fullmatch('sha256:[0-9a-f]{64}', value):
        raise ValueError('invalid sealed digest')
    return value


def audit_preflight(estimate, row, group, phase, baseline):
    fields = {'baseline_bytes', 'parent_bytes', 'host_available_bytes', 'active_bytes'}
    if (not isinstance(row, dict) or set(row) != fields | {'group', 'phase'}
            or row['group'] != group or row['phase'] != phase
            or any(type(row[k]) is not int or row[k] < 0 for k in fields)
            or not 0 < row['baseline_bytes'] <= 4 << 30
            or (baseline is not None and row['baseline_bytes'] != baseline)
            or not 0 < row['parent_bytes'] <= row['baseline_bytes'] + estimate['post_drop_allowance_bytes']
            or row['active_bytes'] > 128 << 20
            or row['host_available_bytes'] < estimate[phase+'_bytes'] + (8 << 30)):
        raise ValueError('missing release or insufficient live MLX memory')
    return row['baseline_bytes']


def audit_groups(doc, out, job_id, steps):
    if not isinstance(steps, list) or len(steps) != 2:
        raise ValueError('two committed current-policy updates required')
    previous, total, seen = None, 0, set()
    grant = None
    commits = []
    draw = doc['draw']
    staged = doc.get('staged_grpo')
    baseline = None
    keys = {'frozen','checkpoint','adapter','draws','flat','bundles'}
    if staged:
        keys.add('preflight')
    for index, step in enumerate(steps):
        if set(step) != keys:
            raise ValueError('incomplete committed policy')
        tagged(step['checkpoint'])
        tagged(step['adapter'])
        bridge.exact_sha(step['frozen'].removeprefix('sha256:'),64)
        if (previous == step['adapter'] or type(step['draws']) is not int or type(step['flat']) is not int
                or not isinstance(step['bundles'], list) or not 1 <= len(step['bundles']) <= 8):
            raise ValueError('stale policy or exhausted draw allowance')
        if staged and (not isinstance(step['preflight'], list) or len(step['preflight']) != len(step['bundles']) + 1):
            raise ValueError('missing measured live MLX draw or training preflight')
        for ordinal, digest_id in enumerate(step['bundles'],1):
            total += 1
            if tagged(digest_id) in seen:
                raise ValueError('reused rollout')
            seen.add(digest_id)
            directory, = [p for p in out.glob(f'g-{job_id}-{total}-*') if p.is_dir()]
            if not re.fullmatch(f'g-{re.escape(job_id)}-{total}-[0-9a-f]{{16}}',directory.name):
                raise ValueError('wrong draw cursor')
            files = bridge.capture_inventory(directory)
            job, receipt, rollout, witness = [bridge.load_artifact(directory / (key+'.json'))
                                              for key in ('job','receipt','rollout','witnesses')]
            bridge.validate_job_and_scope(job, receipt, rollout, witness, draw, job_id,
                                          bridge.witness_scope_digest(directory/'witnesses.json'),
                                          'sha256:' + files['witnesses.json']['sha256'])
            binding = {key: tagged(receipt[key]) for key in (
                'job_digest', 'permission_digest', 'dataset_manifest_digest')}
            binding['job_sha256'] = bridge.sha(job)
            if grant is not None and binding != grant:
                raise ValueError('fresh draw changed job or permission scope')
            grant = binding
            if staged:
                baseline = audit_preflight(staged, step['preflight'][ordinal-1], directory.name, 'sampler', baseline)
                bridge.validate_load_observation(receipt, witness, draw)
                if ordinal == len(step['bundles']):
                    audit_preflight(staged, step['preflight'][-1], directory.name, 'training', baseline)
            cuda = draw['target_backend'] == 'candle-llama'
            device = dict(backend='candle-cuda' if cuda else 'mlx', device='cuda:0' if cuda else 'metal',
                          compute_capability=[12,0] if cuda else None, observations=2,
                          source='cuda-current-context' if cuda else 'mlx-selected-stream')
            tokens = sum(bridge.validate_trace(row['trace'], receipt['policy']) for row in witness['samplers'])
            if (receipt['trainable_tokens'] != tokens or receipt['flat_reward'] is not (ordinal < len(step['bundles']))
                    or receipt['bundle_digest'] != digest_id or receipt['mode'] != (STAGED_DRAW if staged else 'draw') or receipt['run_id'] != job_id
                    or receipt['backend'] != draw['target_backend'] or receipt['device'] != device
                    or witness['device'] != device or receipt['runtime_commit'] != draw['runtime_sha']
                    or receipt['policy'].get('adapter_digest') != previous
                    or receipt['policy']['policy_version'] != ('base' if index == 0 else 'base-step-1')
                    or len(rollout['episodes']) != 2 or any(ep['group_id'] != directory.name for ep in rollout['episodes'])):
                raise ValueError('wrong draw process, group, receipt, device or policy')
        if step['draws'] != total or step['flat'] != total - index - 1:
            raise ValueError('incomplete draw progress')
        commits.append(dict(policy_version='base' if index == 0 else 'base-step-1', policy_adapter=previous,
                            adapter=step['adapter'], checkpoint=step['checkpoint'], bundles=step['bundles']))
        previous = step['adapter']
    return dict(updates=2, draws=total, flat_groups=total-2, adapter=previous, checkpoint=steps[-1]['checkpoint'],
                grant=grant, commits=commits)


def matrix_failures(reference, expected, data, *, include_ratios=False):
    """Count failed matrix rows after rejection. Never use diagnostics for acceptance."""
    def sealed(name, limit, sha):
        path = reference / name
        native.unlinked_path(path, reference)
        if not path.is_file() or path.stat().st_nlink != 1 or not 0 < path.stat().st_size <= limit:
            raise ValueError('unsafe diagnostic input')
        raw = path.read_bytes()
        if artifact.sha(raw) != sha:
            raise ValueError('diagnostic input changed')
        return raw

    receipt = artifact.document(sealed('receipt.json', artifact.MAX_BYTES, expected))
    manifest = artifact.document(sealed('manifest.json', artifact.MAX_BYTES, receipt['manifest_sha256']))
    spec = artifact.spec
    sources = [artifact.decode(sealed(role+'.f32le', artifact.WIDTH, manifest['sha256'][role]))
               for role in spec.ROLES]
    sources.append(artifact.decode(data))
    initial = spec.initial_values()
    failures, ratios = [], []
    count = 0
    for index, name in enumerate(spec.layout()):
        parts = [source[name] for source in sources]
        if len(parts[0]) <= spec.GROUP:
            continue  # The frozen verifier checks scalar fields separately.
        if '.updated.' in name:
            old = artifact.unpack(initial[name.split('.updated.')[1]])
            parts = [[v-start for v,start in zip(row, old, strict=True)] for row in parts]
        width = spec.VOCAB if name.endswith(('.logits','.base')) else len(parts[0])
        for offset in range(0, len(parts[0]), width):
            count += 1
            try:
                metrics = artifact.compare_rows(*(row[offset:offset+width] for row in parts), name)
            except ValueError as error:
                if not str(error).startswith(name + ': max abs, RMSE, cosine distance '):
                    raise
                failures.append([index, offset // width])
                if include_ratios:
                    metrics = rms.rejected_metrics(error, name)
            if include_ratios:
                ratios.append([index, offset // width, *rms.ratios(metrics)])
    summary = dict(matrix_rows=count, failed_rows=failures)
    if include_ratios:
        summary['ratios'] = ratios
    return summary


def report_rejection(error, reference, expected, data):
    # Only fixed-layout indices and counts may leave the receiver. Never
    # interpolate child output, exception text, paths or tensor values.
    for index, name in enumerate(artifact.spec.layout()):
        if str(error).startswith((name + ': max abs, RMSE, cosine distance ', name + ': scalar error ')):
            try:
                summary = matrix_failures(reference, expected, data)
            except Exception:
                summary = dict(unavailable=True)
            print(json.dumps(dict(first_failed_field=index, **summary)), file=sys.stderr, flush=True)
            break


def child_result(doc, out, context, reference, expected, limits=None):
    request = doc['request']
    variants.require_bound(request, limits)
    mode = request['mode']
    if mode == forward.MODE:
        return forward.stock(out, context, reference, expected, matrix_failures)
    if mode == rms.MODE:
        return rms.result(out, context, reference, expected, matrix_failures, request['backend'])
    if mode == fp32.MODE:
        return fp32.result(out, context, reference, expected, request['backend'])
    coordinate = request['training_reference']
    child = bridge.load_artifact(out / 'receipt.json')
    details = child['details']
    if child != dict(schema='native-glimmer-training-v1', source=request['source_sha'], mode=mode,
                     manifest=context['manifest'], details=details):
        raise ValueError('child completion lacks exact source, mode or reference')
    data = None
    if mode == 'numerical':
        binary = out / 'native.f32le'
        native.unlinked_path(binary, out)
        if not binary.is_file() or binary.stat().st_nlink != 1 or binary.stat().st_size != artifact.WIDTH:
            raise ValueError('native tensor file inventory mismatch')
        data = binary.read_bytes()
        if details != {'native':artifact.sha(data)}:
            raise ValueError('native tensor file digest mismatch')
        status = dict(comparison='verified', native_sha256=details['native'])
    elif mode == 'supervised':
        if (set(details) != {'frozen','step1','step2','control','optimizer','adapter','draws'}
                or type(details['draws']) is not int or details['draws'] != 2 or details['step1'] == details['step2']
                or details['step2'] != details['control']):
            raise ValueError('supervised resume/control checkpoint mismatch')
        bridge.exact_sha(details['optimizer'],64)
        bridge.exact_sha(details['frozen'].removeprefix('sha256:'),64)
        tagged(details['step1'])
        status = dict(updates=2, cancellation='verified', resumed='verified',
                      adapter=tagged(details['adapter']), checkpoint=tagged(details['step2']))
    else:
        status = audit_groups(doc, out, context['job_id'], details['steps'])
    try:
        report = artifact.checked_result(reference, coordinate['source_sha'], coordinate['run_id'],
                                         coordinate['run_attempt'], coordinate['gpu'],
                                         native=data if limits is None else None)
        if limits is not None:
            report.update(variants.native_training(limits, reference, data))
    except ValueError as error:
        if data is not None:
            def collect():
                # Only an intact reference may explain a rejection.
                artifact.checked_result(reference, *(coordinate[k] for k in ('source_sha', 'run_id', 'run_attempt', 'gpu')))
                return misses.training_rows(reference, data, limits)
            misses.explain(error, collect)
            try:
                report_rejection(error, reference, expected, data)
            except Exception:
                # Even a failed diagnostic write must preserve the verifier's rejection.
                pass
        raise
    if report['receipt_sha256'] != expected or digest(reference/'manifest.json') != context['manifest']:
        raise ValueError('reference changed during native execution')
    write(out / 'comparison.json', report)
    return dict(status, comparison_sha256=bridge.sha(report), child_sha256=bridge.sha(child))


def pass_rules_result(doc, work, children, manifest, reference, expected, bound, old):
    """Record or grade the two halves of one binary under the v3 pass rules (sections 4 and 10.1)."""
    request = doc['request']
    folder = pass_rules.assemble_training(work / 'pass-rules-rows', *children)
    child = pass_rules.check_training_rows(folder, request['source_sha'])
    coordinate = request['training_reference']
    report = artifact.checked_result(reference, *(coordinate[k] for k in ('source_sha', 'run_id', 'run_attempt', 'gpu')))
    if (child['manifest'] != manifest or report['receipt_sha256'] != expected or digest(reference/'manifest.json') != manifest):
        raise ValueError('reference changed during native execution')
    if pass_rules.mode(request) == 'record':
        raise pass_rules.Recorded()
    graded = dict(training=pass_rules.grade_training(bound['training'], folder, request['backend'], reference, old))
    pass_rules.recheck(bound)
    pass_rules.report(graded, doc)
    try:
        pass_rules.require_accepted(graded)
    except ValueError as error:
        error.pass_rules = graded
        misses.explain(error, lambda: misses.training_rows(reference, (folder / 'native.f32le').read_bytes(), old))
        raise
    write(work / 'comparison.json', graded)
    return dict(comparison=pass_rules.rules.SCHEMA, comparison_sha256=bridge.sha(graded), pass_rules=graded,
                native_sha256=digest(folder / 'native.f32le'), fp32_native_sha256=digest(folder / 'fp32.native.f32le'),
                child_sha256=digest(folder / 'receipt.json'), fp32_child_sha256=digest(folder / 'fp32.receipt.json'))


def verify_served_adapter(out, mode, expected, row):
    # Resume reads the first checkpoint directly. Only the final serving
    # reload goes through Weights::from_file in this proof process.
    directory = out / {'supervised': 'resumed', 'grpo': 'step-2'}[mode] / 'peft'
    native.unlinked_path(directory, out)
    if not directory.is_dir() or {file.name for file in directory.iterdir()} != set(peft.FILES):
        raise ValueError('incomplete or foreign serving adapter inventory')
    weights = str(directory / 'adapter_model.safetensors')
    packet = dict(display=weights, os_encoded_hex=weights.encode().hex())
    item, = row['items']
    if (row['role'] != 'model-weights' or item['absolute_lexical_path'] != packet or item['literal_path'] != packet
            or item['provenance'] != dict(kind='successful-reader-binding', content_integrity='not_attested')):
        raise ValueError('expected exact final serving adapter reader')
    # The reader attests only the path. The native reload checks the
    # committed adapter digest, and we separately rehash the owned pair.
    hashes = {}
    for name in peft.FILES:
        path = directory / name
        native.unlinked_path(path, out)
        # Use the training fixture's read bound for its fixed eight FP32 targets.
        if not path.is_file() or path.stat().st_nlink != 1 or not 0 < path.stat().st_size <= 8 << 20:
            raise ValueError('unsafe serving adapter file')
        hashes[name] = digest(path)
    if peft.adapter_digest(hashes) != expected:
        raise ValueError('serving adapter bytes differ from committed checkpoint')


def verify_readers(doc, inputs, snapshot, reference, manifest_sha256, out, result):
    # No build override. Preserve the exact shared BF16 snapshot check
    # after accounting for the one independent post-training reload.
    request = doc['request']
    reader = doc['proof']['package'] + '::primitives::Weights::from_file'
    rows = inputs['actual_inputs']
    serving = [row for row in rows if row['reader'] == reader]
    if request['mode'] in ('numerical', rms.MODE, forward.MODE, fp32.MODE):
        if serving:
            raise ValueError('unexpected adapter in numerical proof')
    else:
        row, = serving
        verify_served_adapter(out, request['mode'], result['adapter'], row)
    base = dict(actual_inputs=[row for row in rows if row['reader'] != reader])
    guard.verify_model_readers(request['backend'], 'bf16', doc['staged_model'], base, snapshot)
    manifest, = [item for row in inputs['actual_inputs'] if row['role'] == 'reference' for item in row['items']]
    packet = manifest['absolute_lexical_path']
    if (manifest['provenance']['kind'] != 'same-read-buffer' or manifest['provenance']['sha256'] != manifest_sha256
            or bytes.fromhex(packet['os_encoded_hex']).decode('utf-8') != packet['display']
            or Path(packet['display']) != reference / 'manifest.json'):
        raise ValueError('training inputs do not bind selected manifest')


def phase(name):
    # Fixed stage names only. Paths, child output and exception details stay local.
    print(f'native training phase={name}', file=sys.stderr, flush=True)


# The supervisor's private error can contain commands, paths, process trees,
# sampled trajectories and runner diagnostics. Never serialize the exception.
REFUSAL_REASONS = {
    'child-exit', 'child-footprint', 'cleanup-failure', 'deadline', 'device-memory', 'event-cap',
    'event-path', 'host-memory', 'invalid-admission', 'invalid-command', 'invalid-log', 'invalid-policy',
    'log-cap', 'preflight-memory', 'probe-failure', 'spawn-failure', 'unguarded-policy', 'unsupported-host',
}


def refusal(doc, stage, run, attempt, error):
    request, source = doc['request'], doc['source']['revision']
    policy = exact_request(request, source)
    if (not isinstance(error, SupervisionError) or type(error.reason) is not str
            or error.reason not in REFUSAL_REASONS or type(stage) is not str
            or stage not in ('draw-build', 'discovery', 'guarded-execution', 'teacher')
            or (stage == 'teacher' and request['mode'] != forward.MODE)
            or (stage == 'draw-build' and request['mode'] != 'grpo')
            or any(type(n) is not int or not 0 < n < 2**63 for n in (run, attempt))
            or canonical(policy) != canonical(doc['policy'])):
        raise ValueError('unknown training refusal')
    limit = policy
    if stage in ('draw-build', 'discovery'):
        limit = (bridge.cuda_build_plan()['policy'] if stage == 'draw-build' and request['backend'] == 'candle-cuda'
                 else metadata_policy(policy))
    policy_sha = bridge.sha(limit)
    if error.admission is not None and error.admission['policySha256'] != policy_sha:
        raise ValueError('refusal policy changed')

    def number(record, key):
        value = record.get(key) if record is not None else None
        if value is not None and (type(value) is not int or not 0 <= value < 2**53):
            raise ValueError('invalid guard measurement')
        return value

    device = error.watchdog_device_memory
    basis = None if device is None else device['gpuUsageBasis']
    if device is not None:
        if (type(basis) is not str or basis not in ('global-used-upper-bound', 'owned-process-attributed')
                or limit['backend'] != 'windows-cuda' or device['cudaDeviceUuid'] != limit['cudaDeviceUuid']
                or (basis == 'global-used-upper-bound' and device.get('ownedGpuBytes') is not None)
                or (basis == 'owned-process-attributed' and device.get('childGlobalUsedGrowthBytes') is not None)):
            raise ValueError('foreign device observation')
    # A missing watchdog measurement is unknown, never an observed zero.
    return dict(schema='glimmer-native-training-refusal-v1', accepted=False, source_sha=source,
                plan_sha256=bridge.sha(doc), policy_sha256=policy_sha, run_id=run, run_attempt=attempt,
                mode=request['mode'], backend=request['backend'], phase=stage, reason=error.reason,
                spawned=error.pid is not None,
                admission={k: number(error.admission, k) for k in ('hostAvailableBytes', 'gpuAvailableBytes')},
                limits={k: number(limit, k) for k in ('childFootprintCapBytes', 'hostFreeReserveBytes',
                                                    'childGpuCapBytes','gpuFreeReserveBytes','deadlineSeconds')},
                watchdog=dict(hostAvailableBytes=number(error.watchdog_host_memory, 'availableBytes'),
                              footprintBytes=number(error.watchdog_child_footprint, 'footprintBytes'),
                              elapsedMillis=number(error.watchdog_child_footprint, 'elapsedMillis'),
                              gpuUsageBasis=basis, gpuFreeBytes=number(device, 'gpuFreeBytes'),
                              ownedGpuBytes=number(device, 'ownedGpuBytes'),
                              childGlobalUsedGrowthBytes=number(device, 'childGlobalUsedGrowthBytes')))


@contextmanager
def guarded_stage(doc, run, attempt, github_output, stage, *, work=None):
    try:
        yield
    except SupervisionError as error:
        try:
            report = refusal(doc, stage, run, attempt, error)
            if report['plan_sha256'] != os.environ['GLIMMER_NATIVE_TRAINING_PLAN_SHA256']:
                raise ValueError('hosted plan changed')
            if (stage == 'guarded-execution' and report['backend'] == 'mlx' and report['mode'] == rms.MODE
                    and report['reason'] == 'child-exit' and report['spawned'] and work is not None):
                try:
                    log = rms.read(work / 'training.stdout.log', work, doc['policy']['stdoutCapBytes'])
                    progress = rms.mlx_progress(log, doc['policy']['childFootprintCapBytes'])
                    if progress is not None:
                        report['rms_progress'] = progress
                except Exception:
                    # Missing progress must not erase an authenticated guard refusal.
                    pass
            temp = Path(os.environ['RUNNER_TEMP'])
            output = native.owned_output(temp / f'{NAME}-refusal-{run}-{attempt}', temp)
            write(output / 'refusal.json', report)
            with open(github_output, 'a', encoding='utf-8') as stream:
                print('guard_refusal=true', file=stream)
        except Exception:
            # Failure to report must never replace the original guard failure.
            pass
        raise


def execute(doc):
    phase('receiver')
    request, proof, policy = doc['request'], doc['proof'], doc['policy']
    backend, source = request['backend'], request['source_sha']
    run, attempt = oracle.checkout(os.environ, ROOT, Path.cwd())
    native.require_host(backend, os.environ, route='nax' if backend == 'mlx' else 'hosted')
    if ((backend == 'candle-cuda') != (os.name == 'nt')
            or os.environ['GLIMMER_NATIVE_TRAINING_PLAN_SHA256'] != bridge.sha(doc)):
        raise ValueError('native plan or host differs from hosted binding')
    # Only the receiver can mark the upload ready, after writing the exact
    # projection. Keep the step output channel out of every guarded child.
    stage = partial(guarded_stage, doc, run, attempt, os.environ.pop('GITHUB_OUTPUT', None))
    name = f'{NAME}-{run}-{attempt}'
    root = Path(os.environ['DEV_HOST_ROOT']).resolve(strict=True)
    slot = Path(os.environ['CARGO_TARGET_DIR']).resolve(strict=True)
    if not slot.is_relative_to(root) or slot == root:
        raise ValueError('a managed dev-host build slot is required')
    work = native.owned_output(root / 'campaigns' / 'inference' / 'sw-f411' / name, root)
    if os.name != 'nt':
        work.chmod(0o700)
    child = native.owned_output(work / 'training', work)
    reference = work / 'reference'
    write(work / 'plan.json', doc)
    phase('reference')
    expected = artifact.fetch(request['training_reference'], reference, source)
    limits = None
    if variants.requested(request) is not None:
        limits = variants.fetch(request[variants.FIELD], work / 'limits', 'training', 'bf16', 'native-bf16kv',
                                dict(training=(request['training_reference'], reference, expected)), source)
    v3 = pass_rules.fetch_limits(request, work / 'pass-rules', source)
    old = None
    if v3 is not None:
        pass_rules.check_coverage('training', v3['training'], reference)
        old = pass_rules.old_training_limits(v3['training'], work / 'old-limits', request['training_reference'], reference,
                                             expected, source)
    phase('snapshot')
    snapshot = snapshots.stage_bf16(doc, work / 'disk.json')
    context = dict(source=source, manifest=digest(reference/'manifest.json'), job_id=f'train-{run}-{attempt}',
                   available_bytes=policy.get('childGpuCapBytes',policy['childFootprintCapBytes']))
    diagnostic = request['mode'] in (rms.MODE, forward.MODE, fp32.MODE)
    if request['mode'] == forward.MODE:
        forward.preflight(child)
        context['forward_diagnostic'] = True
    elif request['mode'] == fp32.MODE:
        context['fp32_diagnostic'] = True
    elif diagnostic:
        context['rms_diagnostic'] = True
    elif pass_rules.requested(request) is not None:
        context['pass_rules'] = pass_rules.training_context(request, v3)
    phase('build')
    if doc['draw']:
        with stage('draw-build'):
            context.update(compile_draw(doc, work))
        if 'staged_grpo' in doc:
            context['staged_grpo'] = doc['staged_grpo']
    env = offline_environment()
    for key in ('PYTHONPATH', 'MODEL_INFERENCE_CASE_FQN', 'SCENEWORKS_METAL_EXECUTION_LOCK_FD', 'CANDLE_LLM_DEVICE'):
        env.pop(key, None)
    env.update(RUSTC_WRAPPER='', CARGO_BUILD_JOBS='4', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0', CANDLE_LLM_CUDA_STREAM='own')
    build.prepare(request, env)
    tools = native.verified_toolchain(env, root=ROOT)
    preparation = native.prepare_build(proof, env)
    app_build.require_prepared(proof, preparation)
    write(work / 'toolchain.json', dict(tools=tools, preparation=preparation))
    with stage('discovery'):
        discovery = metadata(native.command(proof, True), ROOT, env, policy, work, 'discovery')
    compiled = native.verify_discovery(proof, discovery.read_text(encoding='utf-8'))
    binary = Path(compiled['executable'])
    native.unlinked_path(binary,slot)
    if (not set(proof['cargo_features']) <= set(compiled['features']) or not binary.is_absolute()
            or not binary.is_file() or not binary.resolve().is_relative_to(slot)):
        raise ValueError('unverified test compiler output')
    binary_sha = digest(binary)
    build_inputs = build.record(request, native.command(proof, True), tools, discovery.read_text(encoding='utf-8'), ROOT, env)
    env.update(MODEL_INFERENCE_CASE_FQN=proof['fqn'], GLIMMER_BF16_DIR=str(snapshot),
               GLIMMER_TRAINING_MODE='numerical' if diagnostic else request['mode'], GLIMMER_TRAINING_OUTPUT_DIR=str(child),
               GLIMMER_TRAINING_CONTEXT=json.dumps(context), GLIMMER_TRAINING_REFERENCE_DIR=str(reference))
    if request['mode'] == fp32.MODE:
        env.update(fp32.ENVIRONMENT[backend])
    write(work/'policy.json', policy)
    argv = [str(binary),proof['fqn'],'--exact','--ignored','--nocapture','--test-threads=1']
    scope = forward.disposable(root, child) if request['mode'] == forward.MODE else nullcontext(guarded)
    with scope as run_child:
        phase('guarded-execution')
        with stage('guarded-execution', work=work):
            supervision = run_child(argv, backend, load_policy(work/'policy.json'), work, env, label='training')
        phase('supervision')
        guard.verify_supervision(doc, supervision, argv)
        phase('execution')
        output = '\n'.join((work / ('training.' + file)).read_text(encoding='utf-8') for file in ('stdout.log','stderr.log'))
        executed = native.verify_execution(proof, output)
        if request['mode'] != fp32.MODE:  # That diagnosis turns MLX's reduced FP32 products off.
            app_build.verify(proof, preparation, output)
        phase('inputs')
        inputs = assess_inputs(proof, output)
        if 'pass_rules' in context:
            # The FP32 half of section 4.3: the same binary, model and inputs, with FP32 activations only.
            phase('guarded-execution')
            # Each claim and its logs keep their own directory.
            shadow = native.owned_output(work / 'training-fp32', work)
            audit = native.owned_output(work / 'fp32-audit', work)
            shadow_env = dict(env, **fp32.ENVIRONMENT[backend], GLIMMER_TRAINING_OUTPUT_DIR=str(shadow),
                              GLIMMER_TRAINING_CONTEXT=json.dumps(dict(context, fp32_diagnostic=True)))
            shadow_env.pop('SCENEWORKS_METAL_EXECUTION_LOCK_FD', None)
            with stage('guarded-execution', work=work):
                fp32_supervision = run_child(argv, backend, load_policy(work/'policy.json'), audit, shadow_env, label='training')
            phase('supervision')
            guard.verify_supervision(doc, fp32_supervision, argv)
            phase('execution')
            fp32_output = '\n'.join((audit / ('training.' + file)).read_text(encoding='utf-8') for file in ('stdout.log','stderr.log'))
            if native.verify_execution(proof, fp32_output) != executed:
                raise ValueError('the FP32 half ran on another device')
            phase('inputs')
            fp32_inputs = assess_inputs(proof, fp32_output)
        phase('source-replay')
        snapshots.verify_bf16_bytes(doc, snapshot)
        if (digest(binary) != binary_sha or plan(request, source) != doc or
                (doc['draw'] and digest(Path(context['executable'])) != context['executable_sha256'])):
            raise ValueError('source, native executable or draw producer changed')
        phase('result-replay')
        try:
            if 'pass_rules' in context:
                rows = work / 'pass-rules-rows'
                result = pass_rules_result(doc, work, (child, shadow), context['manifest'], reference, expected, v3, old)
            else:
                rows = child
                result = child_result(doc, child, context, reference, expected, limits)
        except ValueError as error:
            # Only the numerical case has a miss table. Its tensors come from the published
            # synthetic job, never from prompts, draws or served adapters.
            temp = Path(os.environ['RUNNER_TEMP'])
            misses.retain(error, temp / f'{NAME}-diagnostic-{run}-{attempt}', rows, doc, run, attempt, executable_sha256=binary_sha,
                          build_inputs=build_inputs)
            raise
        phase('reader-binding')
        verify_readers(doc, inputs, snapshot, reference, context['manifest'], child, result)
        if 'pass_rules' in context:
            verify_readers(doc, fp32_inputs, snapshot, reference, context['manifest'], shadow, result)
            write(work / 'evidence-fp32.json', dict(supervision=fp32_supervision, inputs=fp32_inputs))
            result.update(fp32_supervision_sha256=bridge.sha(fp32_supervision), fp32_inputs_sha256=bridge.sha(fp32_inputs))
        if request['mode'] == forward.MODE:
            phase('teacher')
            with stage('teacher'):
                forward.teacher(doc, work, snapshot, result, run_child)
            if (plan(request, source) != doc or artifact.verify_directory(
                    reference, rms.REFERENCE['source_sha'], rms.REFERENCE['run_id'],
                    rms.REFERENCE['run_attempt'], rms.REFERENCE['gpu']) != expected):
                raise ValueError('teacher source or original reference changed')
    phase('receipt')
    evidence = dict(supervision=supervision, inputs=inputs, execution=executed,
                    compiled=compiled, context=context, result=result)
    write(work/'evidence.json', evidence)
    # Never upload file names, command lines, draw grants, prompts, transcripts,
    # weights, generated tensors or child stdout/stderr. The one exception is a rejected
    # numerical case, whose synthetic rows misses.retain keeps. Publish only a constructed
    # digest/status projection of evidence validated in the receiver's directory.
    # Copy only the verified device claim and admission status. Never serialize
    # command arguments, paths, raw samples or a child-controlled metadata object.
    claim = supervision['device_claim']
    device = {'post_execution_verified':claim['post_execution_verified']}
    if backend == 'mlx':
        device.update(protocol=claim['protocol'], borrowed=claim['borrowed'])
    else:
        device.update(device_uuid=claim['device_uuid'], physical_index=claim['physical_index'],
                      lease_released=claim['lease_released'])
    receipt = dict(schema='glimmer-native-training-receipt-v2',accepted=True,run_id=run,run_attempt=attempt,
                   device_claim=device, admission_policy_sha256=supervision['process']['admission']['policySha256'],
                   source=doc['source'],plan_sha256=bridge.sha(doc),request=request,proof=proof['fqn'],
                   execution=executed,executable_sha256=binary_sha,draw_sha256=context.get('executable_sha256'),
                   reference_receipt_sha256=expected,evidence_sha256=digest(work/'evidence.json'),
                   supervision_sha256=bridge.sha(supervision),inputs_sha256=bridge.sha(inputs),
                   policy_sha256=bridge.sha(policy),result=result)
    if diagnostic:
        receipt.update(schema={m.MODE: m.SCHEMA for m in (rms, forward, fp32)}[request['mode']], accepted=False)
    temp = Path(os.environ['RUNNER_TEMP'])
    out = native.owned_output(temp / name, temp)
    file = out / ('diagnostic.json' if diagnostic else 'receipt.json')
    write(file, receipt)
    print(json.dumps(dict(accepted=receipt['accepted'], mode=request['mode'], backend=backend, receipt_sha256=digest(file))))


def main():
    phase, = sys.argv[1:]
    source = os.environ['GITHUB_SHA']
    request = artifact.document(os.environ['MODEL_PROOF_REQUEST'])
    exact_request(request, source)
    require_caller(os.environ, request, source)
    if phase == 'request':
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as output:
            print('devworks=' + request.get('devworks_sha',''),file=output)
        return
    doc = plan(request, source)
    if phase == 'plan':
        print(json.dumps(doc, allow_nan=False))
    elif phase == 'execute':
        try:
            execute(doc)
        except Exception as error:
            # Native diagnostics stay in the owned campaign even on failure.
            raise SystemExit(f'native training unaccepted ({type(error).__name__})') from None
    else:
        raise ValueError('unknown training phase')


if __name__ == '__main__':
    main()
