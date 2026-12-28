"""Explicit native Glimmer packed-provider proof. Hosted planning is metadata only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_local_int4 as local_int4
from scripts.ci import glimmer_model_snapshot as snapshots, glimmer_w4a8_components as components
from scripts.ci import glimmer_w4a16_components as w4a16_components
from scripts.ci import glimmer_w4a16_q4_components as w4a16_q4_components
from scripts.ci import glimmer_nvfp4_components as nvfp4_components
from scripts.ci import glimmer_w8a16_components as w8a16_components, glimmer_softmax_components as softmax
from scripts.ci import glimmer_mlx_components as mlx_components
from scripts.ci import glimmer_mlx_q8_components as mlx_q8_components, glimmer_mlx_q8_equations as mlx_q8_equations
from scripts.ci import glimmer_mlx_projection as mlx_projection, glimmer_mlx_vision_components as mlx_vision
from scripts.ci import glimmer_mlx_rms_components as mlx_rms_components
from scripts.ci import glimmer_mlx_rope_components as mlx_rope_components
from scripts.ci import glimmer_app_build as app_build, glimmer_mlx_w4a8_steps as mlx_steps
from scripts.ci import glimmer_quant_reference as oracle, glimmer_quant_reference_artifact as artifact
from scripts.ci import glimmer_quant_reference_formats as formats, glimmer_reference_artifact as bf16
from scripts.ci import glimmer_native_misses as misses
from scripts.ci import glimmer_variants_artifact as variants, model_inference_proofs as native
from scripts.ci.model_proof_inputs import assess_inputs, validate_contract
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS, metadata_policy_payload, shared_owned_completion, validate_shared_release_record
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, run_guarded, validate_admission, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = 'glimmer-quant-native'
WORKFLOW = '.github/workflows/glimmer-quant-native.yml'
CALLER = oracle.CALLER_WORKFLOW
INPUT = 'glimmer_quant_native_request'
REGISTRY = 'scripts/ci/glimmer-quant-native-proofs.json'
SCRIPT = 'scripts/ci/glimmer_quant_native.py'
FIELDS = {'selection', 'source_sha', 'backend', 'policy', 'build', 'mode', 'download_missing', 'quant_reference', 'bf16_reference', 'layer_residency', 'offload_policy'}
SCHEMA = 'glimmer-quant-native-plan-v1'
# Portable receipt verification must also work on Windows. Only the actual
# Metal guard imports the POSIX flock implementation.
METAL_PROTOCOL = 'sceneworks-host-metal-flock-v1'
MLX_POLICY = dict(schemaVersion=1, backend='darwin-mlx', deadlineSeconds=7200,
                  pollMillis=250, termGraceMillis=5000, hostFreeReserveBytes=8*1024**3, childFootprintCapBytes=96*1024**3,
                  stdoutCapBytes=64*1024**2, stderrCapBytes=64*1024**2, eventCapBytes=64*1024**2)
MLX_STAGED_POLICY = dict(MLX_POLICY, childFootprintCapBytes=32*1024**3, deadlineSeconds=18000)
# Published packed targets only. The MLX proof's header-only memory test
# prices the original assistant and exact PEFT fixture together.
MLX_PACKED_POLICY = dict(MLX_POLICY, childFootprintCapBytes=56*1024**3)
MLX_Q8_POLICY = dict(MLX_POLICY, childFootprintCapBytes=66*1024**3)
MLX_Q8_STAGED_POLICY = dict(MLX_STAGED_POLICY, childFootprintCapBytes=34*1024**3)
POLICIES = {
    'glimmer-quant-native-gpu0-v1': oracle.policy_for(oracle.POLICY_ID),
    'glimmer-quant-native-gpu1-v1': oracle.policy_for(oracle.GPU1_POLICY_ID),
    'glimmer-quant-native-mlx-nax-v1': MLX_POLICY,
    'glimmer-quant-native-mlx-nax-cv-validation-v1': MLX_POLICY,
    'glimmer-quant-native-mlx-nax-staged-v1': MLX_STAGED_POLICY,
    'glimmer-quant-native-mlx-nax-cv-validation-staged-v1': MLX_STAGED_POLICY,
    'glimmer-quant-native-mlx-nax-q8-staged-v3': MLX_Q8_STAGED_POLICY,
    'glimmer-quant-native-mlx-nax-cv-validation-q8-staged-v3': MLX_Q8_STAGED_POLICY,
    'glimmer-quant-native-mlx-nax-q8-resident-v3': MLX_Q8_POLICY,
    'glimmer-quant-native-mlx-nax-cv-validation-q8-resident-v3': MLX_Q8_POLICY,
    'glimmer-quant-native-mlx-nax-packed-resident-v1': MLX_PACKED_POLICY,
    'glimmer-quant-native-mlx-nax-cv-validation-packed-resident-v1': MLX_PACKED_POLICY,
}
RUNNERS = {'mlx': [*native.NAX_ROUTES['nax']['labels'], 'real-weights'], 'candle-cuda': native.RUNNERS['candle-cuda']}


# The step check on identical inputs replaces the whole-model limits of these modes only (SW-7687).
STEP_CHECKED = {(backend, 'int4', mode) for backend in ('candle-cuda', 'mlx') for mode in ('w4a8-bf16kv', 'w4a8-q4kv')}
STEP_CHECKED |= {('mlx', 'int4', mode) for mode in mlx_steps.w4a16.MODES}
MLX_STEP_POLICIES = (*mlx_steps.POLICIES, *mlx_steps.W4A16_POLICIES)
STEP_POLICIES = {*components.STEP_POLICIES, *MLX_STEP_POLICIES}
WHOLE_MODEL = dict(limits='v1', verdict='replaced', requires=components.step_check().SCHEMA)

Q8_CONTROLLERS = {c.POLICY: c for c in (mlx_q8_components, mlx_q8_equations)}


def runner_for(request):
    if request['policy'] in (*Q8_CONTROLLERS, *MLX_STEP_POLICIES, 'glimmer-quant-native-mlx-nax-cv-validation-v1',
                             'glimmer-quant-native-mlx-nax-cv-validation-staged-v1',
                             'glimmer-quant-native-mlx-nax-cv-validation-q8-resident-v3',
                             'glimmer-quant-native-mlx-nax-cv-validation-q8-staged-v3',
                             'glimmer-quant-native-mlx-nax-cv-validation-packed-resident-v1'):
        extra = mlx_steps.LABELS if request['policy'] in MLX_STEP_POLICIES else ()
        return [*native.NAX_ROUTES['nax-cv-validation']['labels'], 'rw-llm', 'real-weights', *extra]
    return RUNNERS[request['backend']]


def registry(root=ROOT):
    document = json.loads((root / REGISTRY).read_bytes())
    if document.get('schema_version') != 1 or set(document) != {'schema_version', 'proofs'}:
        raise ValueError('invalid native Glimmer registry schema')
    rows = document['proofs']
    expected_builds = {'mlx': ['mlx_q8', 'int4'], 'candle-cuda': ['candle_q8', 'int4', 'nvfp4']}
    expected_proofs = {'mlx': ('mlx-llm', 'provider::glimmer_proof::glimmer_packed_native_provider', ['model-inference-proof'], ['mlx-metal']),
                       'candle-cuda': ('candle-llm', 'provider::glimmer::tests::glimmer_packed_native_provider', ['cuda', 'model-inference-proof'], ['candle-cuda'])}
    if not isinstance(rows, list) or len(rows) != 2 or {row['backend'] for row in rows} != set(expected_builds):
        raise ValueError('expected exactly two separately registered backend proofs')
    for row in rows:
        pkg, fqn, features, devices = expected_proofs[row['backend']]
        if (row['package'], row['fqn'], row['cargo_features'], row['expected_devices']) != (pkg, fqn, features, devices) or (
                row['builds'] != expected_builds[row['backend']] or row['target_kind'] != 'lib'
                or row['target'] != pkg.replace('-', '_') or row['execution_role'] != 'direct'):
            raise ValueError('native Glimmer registry differs from exact backend proof')
        validate_contract(row, required=True)
    return rows


def check_placement(request, policy):
    placement = request['layer_residency'], request['offload_policy']
    if request['backend'] == 'candle-cuda' and placement == ('sequential', 'resident'):
        raise ValueError('Candle sequential layers stage vision; select sequential offload explicitly')
    if policy == MLX_STAGED_POLICY and (request['build'] == 'mlx_q8' or placement != ('sequential', 'sequential')):
        raise ValueError('the 32 GiB staged MLX policy excludes MLX Q8 and requires both decoder and vision staging')
    if policy == MLX_Q8_STAGED_POLICY and (request['build'] != 'mlx_q8' or placement != ('sequential', 'sequential')):
        raise ValueError('the 34 GiB MLX Q8 policy requires both decoder and vision staging')
    if policy == MLX_PACKED_POLICY and (request['build'] != 'int4' or placement != ('resident', 'resident')):
        raise ValueError('the 56 GiB MLX policy requires a resident INT4 decoder and vision tower')
    if policy == MLX_Q8_POLICY and (request['build'] != 'mlx_q8' or placement != ('resident', 'resident')):
        raise ValueError('the 66 GiB MLX policy requires a resident MLX Q8 decoder and vision tower')


def step_checked(request):
    return tuple(request.get(key) for key in ('backend', 'build', 'mode')) in STEP_CHECKED


def component_controller(request):
    if request['policy'] == w4a16_q4_components.POLICY:
        return w4a16_q4_components
    if request['policy'] == w4a16_components.POLICY:
        return w4a16_components
    if request['policy'] in Q8_CONTROLLERS:
        return Q8_CONTROLLERS[request['policy']]
    if request['policy'] == softmax.QUANT:
        return softmax
    if request['policy'] == mlx_vision.POLICY:
        return mlx_vision
    if request['policy'] == mlx_projection.POLICY:
        return mlx_projection
    if request['policy'] == mlx_rms_components.POLICY:
        return mlx_rms_components
    if request['policy'] == mlx_rope_components.POLICY:
        return mlx_rope_components
    if request['policy'] in MLX_STEP_POLICIES:
        return mlx_steps
    if request['policy'] == mlx_components.POLICY:
        return mlx_components
    if request['policy'] == w8a16_components.POLICY:
        return w8a16_components
    if components.selected(request):
        return components
    if nvfp4_components.selected(request):
        return nvfp4_components
    return None


def exact_request(request, source):
    policies = POLICIES | components.POLICIES | nvfp4_components.POLICIES | w8a16_components.POLICIES | w4a16_components.POLICIES | w4a16_q4_components.POLICIES | {
        softmax.QUANT: POLICIES['glimmer-quant-native-gpu1-v1'],
        mlx_components.POLICY: MLX_PACKED_POLICY, mlx_rope_components.POLICY: MLX_PACKED_POLICY,
        mlx_projection.POLICY: MLX_PACKED_POLICY, mlx_vision.POLICY: MLX_PACKED_POLICY,
        mlx_rms_components.POLICY: MLX_PACKED_POLICY, **dict.fromkeys(MLX_STEP_POLICIES, MLX_PACKED_POLICY),
        **dict.fromkeys(Q8_CONTROLLERS, MLX_Q8_POLICY)}
    projection = isinstance(request, dict) and request.get('policy') in (mlx_projection.POLICY, mlx_vision.POLICY)
    shapes = (FIELDS | {'materialization', 'prior_failure'},) if projection else (FIELDS, FIELDS | {'materialization'})
    if (not isinstance(request, dict) or set(request) - {variants.FIELD} not in shapes
            or request['selection'] != SELECTION
            or not isinstance(source, str) or not re.fullmatch('[0-9a-f]{40}', source)
            or request['source_sha'] != source or request['download_missing'] is not True
            or not isinstance(request['backend'], str) or request['backend'] not in RUNNERS
            or not isinstance(request['policy'], str) or request['policy'] not in policies
            or not isinstance(request['build'], str) or request['build'] not in formats.MODES
            or not isinstance(request['mode'], str) or request['mode'] not in formats.MODES[request['build']]
            or request['layer_residency'] not in ('resident', 'sequential') or request['offload_policy'] not in ('resident', 'sequential')):
        raise ValueError('expected exact native packed Glimmer selection, source, backend, build, mode and policy')
    proof, = [row for row in registry() if row['backend'] == request['backend']]
    policy = policies[request['policy']]
    controller = component_controller(request)
    if controller is not None:
        controller.validate_request(request)
    if variants.requested(request, controller) is not None and step_checked(request):
        raise ValueError(f'the {mlx_steps.named(request)} step check replaces the whole-model limits of this mode, so it takes no v2 limits')
    if (request['build'] not in proof['builds']
            or policy['backend'] != native.POLICY_BACKENDS[request['backend']]):
        raise ValueError('wrong native Glimmer build or resource policy for backend')
    check_placement(request, policy)
    if 'materialization' in request and (
            request['materialization'] != local_int4.POLICY
            or request['policy'] not in ('glimmer-quant-native-mlx-nax-packed-resident-v1', mlx_rope_components.POLICY,
                                         mlx_rms_components.POLICY, mlx_projection.POLICY, mlx_vision.POLICY)):
        raise ValueError('local materialization requires the exact MLX resident INT4 policy')
    for field in ('bf16_reference', 'quant_reference'):
        bf16.validate_request({'selection': bf16.PROOFS['candle-cuda'], 'glimmer_reference': request[field]}, 'candle-cuda')
    return proof, policy


def caller_fragment(text):
    lines = text.splitlines()
    profile = oracle.mapping_block(text, '      profile:')
    options = [line.strip() for line in profile if line.strip().startswith('options: [')]
    if (not {'on:', '  workflow_dispatch:'} <= set(lines) or len(options) != 1 or not options[0].endswith(']')
            or [p.strip().strip('"\'') for p in options[0][len('options: ['):-1].split(',')].count(SELECTION) != 1):
        raise ValueError('missing exact manual native Glimmer profile')
    field = oracle.mapping_block(text, f'      {INPUT}:')
    if not {'        type: string', '        required: false', "        default: '{}'"} <= set(field):
        raise ValueError('wrong native Glimmer request carrier')
    call = oracle.mapping_block(text, f'  {SELECTION}:')
    if call != [f'  {SELECTION}:', '    needs: validate-selection',
                 f"    if: github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}'",
                 '    permissions:', '      contents: read', '      actions: read', f'    uses: ./{WORKFLOW}',
                 '    with:', f'      request: ${{{{ inputs.{INPUT} }}}}']:
        raise ValueError('native Glimmer route must call exact manual reusable source after selection')
    queue = oracle.mapping_block(text, 'concurrency:')
    clause = f"        github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}' &&"
    if (queue.count(clause) != 1 or queue[queue.index(clause)+1] != "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"
            or '  cancel-in-progress: false' not in queue):
        raise ValueError('native Glimmer route must preserve each queued attempt')
    selector = oracle.mapping_block(text, '  validate-selection:')
    if ('          MODEL_PROFILE: ${{ inputs.profile }}' not in selector
            or '        run: python3.12 scripts/check_model_inference_policy.py --validate-selection' not in selector):
        raise ValueError('missing native Glimmer explicit selection barrier')
    return dict(workflow=CALLER, profile=SELECTION, input=field, call=call, queue=queue[queue.index(clause):queue.index(clause)+2], selector=selector)


def require_caller(env, request, source):
    ref = env.get('GITHUB_REF', '')
    if (env.get('GITHUB_ACTIONS') != 'true' or env.get('GITHUB_EVENT_NAME') != 'workflow_dispatch'
            or env.get('GITHUB_REPOSITORY', '').lower() != 'sceneworks/inference'
            or env.get('GITHUB_SHA') != source or env.get('GITHUB_WORKFLOW_SHA') != source
            or not ref.startswith(('refs/heads/', 'refs/tags/'))
            or env.get('GITHUB_WORKFLOW_REF') != f'SceneWorks/inference/{CALLER}@{ref}'):
        raise ValueError('native Glimmer requires the exact registered manual caller')
    inputs = json.loads(Path(env['GITHUB_EVENT_PATH']).read_bytes())['inputs']
    if inputs.get('profile') != SELECTION or canonical(json.loads(inputs[INPUT])) != canonical(request):
        raise ValueError('native Glimmer caller request differs')


def verify_reference_ancestry(request, source):
    # Training and memory reuse this module's guards without consuming an oracle.
    from scripts.ci import glimmer_quant_history as history
    bf16.verify_ancestry(request['bf16_reference']['source_sha'], source)
    files, model = oracle.closure(request['build'])
    return history.verify_ancestry(request['quant_reference'], request['build'], request['mode'], source, files), model


def plan(request, expected):
    return plan_for_source(request, native.repository_identity(expected))


def plan_for_source(request, source):
    """Rebuild the sealed plan for an independently verified revision/tree during release replay."""
    expected = source['revision']
    proof, policy = exact_request(request, expected)
    reference_files, model = verify_reference_ancestry(request, expected)
    route = caller_fragment((ROOT / CALLER).read_text(encoding='utf-8'))
    paths = (SCRIPT, WORKFLOW, REGISTRY, artifact.HISTORY, snapshots.SUPPLEMENT, 'scripts/ci/glimmer_model_snapshot.py',
             proof['source'], 'crates/llm/test-support/glimmer_quant_native.rs',
             'crates/llm/test-support/glimmer_reference.rs', 'scripts/ci/model-input-readers.json',
             'scripts/ci/model_proof_inputs.py', 'rust-toolchain.toml', 'Cargo.lock')
    controller = component_controller(request)
    if controller is not None:
        paths += (softmax.QUANT_SOURCES if controller is softmax else controller.sources(request) if controller is mlx_steps
                  else controller.SOURCES)
    elif step_checked(request):
        paths += misses.SOURCES
    if 'materialization' in request:
        paths += (local_int4.SCRIPT,)
    paths += variants.plan_sources(request, expected)
    extra = {}
    if controller in Q8_CONTROLLERS.values():
        extra['q8_control'] = controller.bind(model, reference_files)
    elif controller in (mlx_projection, mlx_vision):
        extra['projection_control'] = controller.bind(request, model, reference_files)
    elif controller in (w4a16_components, w4a16_q4_components):
        subprocess.run(['git', 'merge-base', '--is-ancestor', controller.PRIOR['source_sha'], expected], cwd=ROOT, check=True)
        extra['w4a16_control'] = dict(prior=controller.PRIOR, first_failure=controller.MISS,
                                    prior_assertion=controller.PRIOR_ASSERTION,
                                    arms=list(controller.ARMS), scratch_cap=controller.MAX_SCRATCH,
                                    report_cap=controller.MAX_REPORT)
    return dict(schema=SCHEMA, source=source, request=request, proof=proof, model=model, policy=policy, **extra,
                staged_model=snapshots.staged_model(request['build']),
                runner=runner_for(request), reference_files=reference_files,
                native_files={name: digest(ROOT / name) for name in paths}, caller_route_sha256=hashlib.sha256(canonical(route)).hexdigest())


def require_checkout(document, env):
    backend = document['request']['backend']
    native.require_host(backend, env, route='nax' if backend == 'mlx' else 'hosted')
    run, attempt = env.get('GITHUB_RUN_ID', ''), env.get('GITHUB_RUN_ATTEMPT', '')
    if (env.get('MODEL_PROOF_RUNNER_ENVIRONMENT') != 'self-hosted' or not re.fullmatch('[1-9][0-9]*', run)
            or not re.fullmatch('[1-9][0-9]*', attempt) or (backend == 'candle-cuda') != (os.name == 'nt')):
        raise ValueError('native Glimmer requires the registered self-hosted run attempt')
    name = f'glimmer-quant-native-src-{run}-{attempt}'
    expected = Path(env['GITHUB_WORKSPACE']).resolve() / name
    if (env.get('GLIMMER_QUANT_NATIVE_CWD') != name or native.linked(expected)
            or ROOT.resolve(strict=True) != expected or Path.cwd().resolve(strict=True) != expected):
        raise ValueError('native Glimmer requires its isolated exact checkout')
    return int(run), int(attempt)


def reference_binding(document, quant_root, bf16_root):
    request = document['request']
    qref, bref = request['quant_reference'], request['bf16_reference']
    bf16_sha = bf16.verify_directory(bf16_root, bref['source_sha'], bref['run_id'], bref['run_attempt'])
    quant_sha = artifact.verify_directory(quant_root, qref['source_sha'], qref['run_id'], qref['run_attempt'], bf16_root,
                                          consumer=document['source']['revision'])
    receipt = artifact.read_json(quant_root / 'receipt.json')
    if (receipt['request']['build'], receipt['request']['mode'], receipt['request']['bf16_reference']) != (request['build'], request['mode'], bref):
        raise ValueError('native proof requires the exact build/mode and paired BF16 reference')
    decision = artifact.read_json(quant_root / 'manifest.json')['bf16_fidelity_decision']
    if request['build'].endswith('_q8') and decision['passed'] is not True:
        raise ValueError('independent Q8 fidelity gate has not passed')
    return dict(quant_reference_receipt_sha256=quant_sha, bf16_reference_receipt_sha256=bf16_sha)


def verify_identity(document, observed):
    request, model = document['request'], document['model']
    mode = request['mode']
    activation = mode.split('-')[0]
    global_kv = {'q4kv':'q4', 'nvfp4kv':'nvfp4', 'bf16kv':'bf16'}[mode.split('-')[-1]]
    expected = dict(build=request['build'], mode=mode, repo=model['repo'], revision=model['revision'],
                    config_sha256=model['sha256']['config.json'], device=document['proof']['expected_devices'][0],
                    local_kv='bf16', global_kv=global_kv, activation=activation,
                    layer_residency=request['layer_residency'], offload_policy=request['offload_policy'])
    if not isinstance(observed, dict) or any(observed.get(key) != value for key, value in expected.items()):
        raise ValueError('wrong observed packed runtime, activation, cache or immutable source')
    policy = document['policy']
    if request['backend'] == 'mlx':
        required, working, peak = (observed.get(key) for key in ('load_required_bytes', 'working_room_bytes', 'peak_allocated_bytes'))
        extra = mlx_q8_components.EXTRA_BYTES if request['policy'] in Q8_CONTROLLERS else 0
        if (any(type(value) is not int for value in (required, working, peak)) or required <= 0 or working < 0
                or required + working + extra > policy['childFootprintCapBytes'] or not 0 < peak <= policy['childFootprintCapBytes']):
            raise ValueError('MLX estimated load/request and measured allocation must fit the selected host guard')
    else:
        host, device = (observed.get(key) for key in ('host_required_bytes', 'device_required_bytes'))
        if (type(host) is not int or type(device) is not int or not 0 < host <= policy['childFootprintCapBytes']
                or not 0 < device <= policy['childGpuCapBytes']
                or type(observed.get('cuda_ordinal')) is not int or observed['cuda_ordinal'] != 0
                or observed.get('cuda_visibility') != policy['cudaDeviceUuid']):
            raise ValueError('Candle actual load estimate exceeds or is missing from the selected host/device guard')


def verify_runtime(document, observed, generation):
    verify_identity(document, observed)
    if not isinstance(generation, dict) or generation.get('case') != 'short':
        raise ValueError('missing ordinary native serving result')
    ids = generation.get('token_ids')
    if (not isinstance(ids, list) or not ids or any(type(token) is not int or not 0 <= token < 202048 for token in ids)
            or not isinstance(generation.get('text'), str) or not generation['text'].strip()
            or generation.get('finish_reason') not in ('stop', 'length')
            or type(generation.get('done_events')) is not int or generation['done_events'] != 1
            or type(generation.get('prompt_tokens')) is not int or generation['prompt_tokens'] <= 0
            or type(generation.get('generated_tokens')) is not int or generation['generated_tokens'] != len(ids)
            or type(generation.get('target_forwards')) is not int or generation['target_forwards'] <= 0):
        raise ValueError('incomplete ordinary provider generation receipt')
    long_case = next(case for case in artifact.read_json(formats.DATA / 'reference_inputs.json')
                     if case['name'] == 'long')
    if (type(generation.get('long_prompt_tokens')) is not int
            or generation['long_prompt_tokens'] != len(long_case['input_ids'])
            or generation['long_prompt_tokens'] < 16384
            or type(generation.get('long_generated_tokens')) is not int
            or generation['long_generated_tokens'] <= 0
            or not isinstance(generation.get('long_text'), str) or not generation['long_text'].strip()
            or generation.get('long_finish_reason') != 'stop'):
        raise ValueError('incomplete ordinary long-context provider generation receipt')


def fetch_limits(document, root, quant_root, bf16_root):
    """The v2 limits this request names, bound to the same sealed references. None keeps v1."""
    request = document['request']
    coordinate = variants.requested(request)
    if coordinate is None:
        return None
    bindings = reference_binding(document, quant_root, bf16_root)
    references = dict(bf16=(request['bf16_reference'], bf16_root, bindings['bf16_reference_receipt_sha256']),
                      quant=(request['quant_reference'], quant_root, bindings['quant_reference_receipt_sha256']))
    return variants.fetch(coordinate, root, 'quant', request['build'], request['mode'], references, document['source']['revision'])


def limit_misses(document, output, quant_root, bf16_root, limits, prefix=''):
    """Every target row beyond a reference or Q8 fidelity limit."""
    q8 = (bf16_root, 'bf16', False) if document['request']['build'].endswith('_q8') else None
    return misses.forward(output, prefix, quant_root, ('primary', 'shadow'), limits, q8=q8)


def require_top_tokens(label, path, primary, shape, limit):
    """Every native top token stays within twice the v1 limit of the reference top.

    A row within its v1 limit cannot break this, so nothing else checked it. On a row whose
    reference margin is larger than that, it is the stable top ID check of verify_native_rows.
    """
    with primary.open('rb') as reference, path.open('rb') as native_rows:
        for index in range(shape[0]):
            expected, observed = artifact.row(reference, shape[1]), artifact.row(native_rows, shape[1])
            best = max(range(shape[1]), key=lambda i: (observed[i], -i))
            gap = max(expected) - expected[best]
            if gap > 2 * limit:
                raise ValueError(f'{label} native row {index}: top ID {best} is {gap} below the reference top, {2 * limit} permitted')


def recorded_rows(path, quant_root, case, key, shape, bf16_root):
    """The values verify_native_rows reports, without its verdict. Invalid rows still raise."""
    record = artifact.matrix_record(quant_root, case, key, shape, bf16_root)
    logits = key == 'logits'
    top = list(zip(record['top_ids'], record['margins'], strict=True)) if logits else None
    primary = quant_root / record['file']
    graded = variants.grade(primary, path, shape, dict(v1=[record['limits'][name] for name in artifact.METRICS]), top)
    if logits:
        require_top_tokens(f'{case["name"]}.{key}', path, primary, shape, record['limits']['max_abs'])
    baseline = None if key.startswith('tap') else bf16_root / f'{case["name"]}.{key}.bf16.f32le'
    fidelity = artifact.analyze_matrix(path, quant_root / record['shadow']['file'], shape, baseline, case['forced_ids'] if logits else None)[3]
    return dict(errors=dict(zip(artifact.METRICS, graded['errors'], strict=True)), limits=record['limits'],
                stable_top_ids=graded['v1']['stable_top_ids'], bf16_fidelity=fidelity)


def whole_model_misses(document, output, quant_root, bf16_root, prefix=''):
    """Record every v1 miss. The vision tower output still refuses, because no decoder step covers it."""
    table = limit_misses(document, output, quant_root, bf16_root, None, prefix)
    for entry in table:
        if entry['matrix'] == 'projection':
            raise ValueError(f"{entry['case']}.projection native row {entry['row']}: "
                             f"{entry['metric']} {entry['value']} > {entry['limits']['v1']}")
    return table


def verify_child(document, output, quant_root, bf16_root, bindings, plan_sha, limits=None):
    if component_controller(document['request']) is not None:
        raise ValueError('component diagnostics cannot qualify a native proof')
    variants.require_bound(document['request'], limits)
    value = artifact.read_json(output / 'native.json')
    expected = dict(schema='glimmer-quant-native-child-v1', request=document['request'], source=document['source'],
                    model=document['model'], proof=document['proof'], plan_sha256=plan_sha, **bindings)
    if set(value) != set(expected) | {'inputs', 'rows', 'runtime', 'generation'} or any(value.get(k) != v for k, v in expected.items()):
        raise ValueError('native child receipt does not bind exact source, proof, model and references')
    verify_runtime(document, value['runtime'], value['generation'])
    cases = artifact.cases()
    expected_inputs = {case['name']: dict(input_ids=case['input_ids'], position_ids=case['position_ids'],
                       media_ranges=[pair for media in case['media'] for pair in media['token_ranges']]) for case in cases}
    if value['inputs'] != expected_inputs:
        raise ValueError('native observed token positions or media ranges differ')
    expected_names = {f'{case["name"]}.{key}.native.f32le' for case in cases for key in artifact.matrix_shapes(case)}
    if set(value['rows']) != expected_names or {p.name for p in output.iterdir()} != expected_names | {'native.json'}:
        raise ValueError('unexpected or incomplete native matrix inventory')
    if any(native.linked(p) or not p.is_file() or p.stat().st_nlink != 1 for p in output.iterdir()):
        raise ValueError('unsafe native proof output entry')
    for case in cases:
        for key, shape in artifact.matrix_shapes(case).items():
            name = f'{case["name"]}.{key}.native.f32le'
            path = output / name
            if path.stat().st_size != 4 * math.prod(shape) or value['rows'][name] != dict(shape=shape, sha256=digest(path)):
                raise ValueError('native row hash or exact shape differs')
    replaced = step_checked(document['request'])
    try:
        results, versions = [], {}
        for case in cases:
            result = dict(case)
            for key, shape in artifact.matrix_shapes(case).items():
                name = f'{case["name"]}.{key}.native.f32le'
                path = output / name
                if replaced:
                    result[key] = recorded_rows(path, quant_root, case, key, shape, bf16_root)
                elif limits is None:
                    result[key] = artifact.verify_native_rows(path, quant_root, case, key, shape, bf16_root)
                else:
                    label = f'{case["name"]}.{key}'
                    baseline = None if key.startswith('tap') else bf16_root / f'{label}.bf16.f32le'
                    result[key] = variants.native_rows(limits, label, path, quant_root, dict(bf16_fidelity=baseline),
                                                       case['forced_ids'] if key == 'logits' else None)
                    versions[label] = result[key]['versions']
                if result[key].get('bf16_fidelity', 0) is None:
                    del result[key]['bf16_fidelity']
            results.append(result)
        rejected = {} if limits is None else dict(limits_rejected=variants.require_native(versions))
        if replaced:
            rejected['whole_model_misses'] = whole_model_misses(document, output, quant_root, bf16_root)
        fidelity = artifact.fidelity_decision(document['request']['build'], results)
        if document['request']['build'].endswith('_q8') and fidelity['passed'] is not True:
            raise ValueError('native Q8 fidelity to exact BF16 failed')
    except ValueError as error:
        misses.explain(error, lambda: limit_misses(document, output, quant_root, bf16_root, limits))
        raise
    return dict(cases=results, bf16_fidelity_decision=fidelity, runtime=value['runtime'], generation=value['generation'], **rejected)


def verify_process(process, policy):
    admission = validate_admission(process['admission'], policy_sha256=hashlib.sha256(canonical(policy)).hexdigest())
    fields = ('backend', 'childFootprintCapBytes', 'hostFreeReserveBytes', 'deadlineSeconds')
    if (any(admission.get(key) != policy[key] for key in fields) or process['returncode'] != 0
            or type(process['pid']) is not int or process['pid'] <= 0
            or type(process['peak_host_bytes']) is not int or not 0 < process['peak_host_bytes'] <= policy['childFootprintCapBytes']
            or process['host_free_at_launch'] != admission['hostAvailableBytes']
            or not isinstance(process['elapsed_seconds'], (int, float)) or not 0 < process['elapsed_seconds'] <= policy['deadlineSeconds']):
        raise ValueError('native process did not complete within exact admission, host or deadline policy')
    host = [sample for sample in process['samples'] if sample.get('phase') == 'process-sample']
    if not host or any(type(s['peak_bytes']) is not int or not 0 <= s['peak_bytes'] <= process['peak_host_bytes'] for s in host):
        raise ValueError('native process lacks bounded host samples')
    if policy['backend'] != 'windows-cuda':
        return
    uuid, cap, reserve = (policy[key] for key in ('cudaDeviceUuid','childGpuCapBytes','gpuFreeReserveBytes'))
    peak = process['peak_gpu_bytes']
    samples = [sample for sample in process['samples'] if sample.get('phase') == 'cuda-global-used-upper-bound-sample']
    if (any(admission.get(k) != policy[k] for k in ('cudaDeviceUuid','childGpuCapBytes','gpuFreeReserveBytes'))
            or process['gpu_free_at_launch'] != admission['gpuAvailableBytes']
            or (peak is not None and (type(peak) is not int or not 0 < peak <= cap))
            or (peak is None and not samples)
            or any(s['cudaDeviceUuid'] != uuid or type(s['gpuFreeBytes']) is not int or s['gpuFreeBytes'] < reserve
                   or type(s['childGlobalUsedGrowthBytes']) is not int or not 0 <= s['childGlobalUsedGrowthBytes'] <= cap for s in samples)):
        raise ValueError('native process lacks exact bounded CUDA watchdog evidence')


def verify_supervision(document, supervision, argv):
    policy = document['policy']
    body, claim = supervision['process'], supervision['device_claim']
    verify_process(body, policy)
    if policy['backend'] == 'windows-cuda':
        uuid = policy['cudaDeviceUuid']
        validate_shared_release_record(claim, [dict(argv=argv, supervision=body)],
                                       dict(backend='candle-cuda', required_cuda_device_uuid=uuid, required_cuda_physical_index=REGISTERED_CUDA_CARDS[uuid]))
    elif claim.get('protocol') != METAL_PROTOCOL or claim.get('post_execution_verified') is not True or claim.get('borrowed') is not False:
        raise ValueError('native MLX body lacks owned host Metal lease and post-census')


def verify_loaded_shards(document, assessment, snapshot):
    request = document['request']
    verify_model_readers(request['backend'], request['build'], document['staged_model'], assessment, snapshot)


def verify_model_readers(backend, build, staged, assessment, snapshot):
    # Reader binding records paths the native model actually opened; digest
    # pre/postflight is separate exact content verification of those files.
    path_type = PureWindowsPath if backend == 'candle-cuda' else PurePosixPath
    root = path_type(snapshot)
    if staged != snapshots.staged_model(build):
        raise ValueError('native reader inventory differs from the sealed snapshot')
    expected = {root / name for name in staged['sha256'] if name.endswith('.safetensors')}

    def paths(role):
        result = set()
        for receipt in assessment['actual_inputs']:
            if receipt['role'] != role:
                continue
            for item in receipt['items']:
                packet = item['absolute_lexical_path']
                display = packet['display']
                if bytes.fromhex(packet['os_encoded_hex']).decode('utf-8') != display:
                    raise ValueError('native exact reader path encoding differs')
                result.add(path_type(display))
        return result

    actual = paths('model-weights')
    if not expected or actual != expected:
        raise ValueError('native base weight readers did not cover exactly the sealed source shards')
    configs = paths('artifact-input')
    if (paths('tokenizer') != {root / 'tokenizer.json'} or root / 'config.json' not in configs
            or (build == 'bf16' and not configs <= {root / name for name in staged['sha256']})):
        raise ValueError('native tokenizer or configuration reader does not bind the selected source')


EVENT_STREAMS = ('discovery.events.jsonl', 'body.events.jsonl')


def prepare_event_streams(work):
    # run_guarded caps child observer output, but never writes it. Discovery
    # and libtest can both complete without emitting any observer events.
    # Own the empty streams before launch, separate from supervisor samples.
    for name in EVENT_STREAMS:
        (work / name).touch(exist_ok=False)


def native_log_stat(path, policy):
    cap = {'stdout.log': 'stdoutCapBytes', 'stderr.log': 'stderrCapBytes',
           'events.jsonl': 'eventCapBytes'}[path.name.split('.', 1)[1]]
    if native.linked(path.parent) or native.linked(path) or not path.is_file():
        raise ValueError('missing or linked native log')
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > policy[cap]:
        raise ValueError('non-regular, shared or oversized native log')
    return info


def verify_event_streams(folder, policy):
    for name in EVENT_STREAMS:
        native_log_stat(folder / name, policy)


def copy_native_log(path, destination, policy):
    info = native_log_stat(path, policy)
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        if not os.path.samestat(info, opened) or opened.st_nlink != 1:
            raise ValueError('native log replaced before copy')
        data = stream.read(info.st_size + 1)
    if len(data) != info.st_size or native.linked(destination):
        raise ValueError('native log changed or destination linked')
    with (destination / path.name).open('xb') as target:
        target.write(data)


def copy_native_logs(work, out, policy):
    for name in ('body.stdout.log', 'body.stderr.log', *EVENT_STREAMS):
        copy_native_log(work / name, out, policy)


def copy_diagnostics(work, out, destination, policy):
    # Never publish a file rejected by the successful evidence path. Keep
    # the original failure and its unaccepted record even if a log is unsafe.
    for folder, names in ((work, ('body.stdout.log', 'body.stderr.log', *EVENT_STREAMS)),
                          (out, ('discovery.stdout.log', 'discovery.stderr.log'))):
        for name in names:
            try:
                copy_native_log(folder / name, destination, policy)
            except (OSError, ValueError):
                continue


def verify_step_receipt(document, receipt, run, attempt, bindings):
    """Replay everything that a published step check seals. Its captured rows and logs are not published."""
    request, proof, policy = document['request'], document['proof'], document['policy']
    if request['policy'] not in STEP_POLICIES or not step_checked(request):
        raise ValueError('this request does not select a step check')
    controller, check = component_controller(request), mlx_steps.named(request)
    plan_sha = hashlib.sha256(canonical(document)).hexdigest()
    expected = dict(schema=diagnostic_schema(request), accepted=False, source=document['source'], request=request,
                    run_id=run, run_attempt=attempt, plan_sha256=plan_sha, **bindings)
    fields = {'runtime', 'compiled', 'executable_sha256', 'discovery', 'body_argv', 'supervision', 'execution',
              'input_assessment', 'independent_argv', 'independent_supervision', 'comparison'}
    if controller is mlx_steps:
        fields |= {'build_preparation', 'app_build', 'whole_model_misses'}
    if (set(receipt) != set(expected) | fields or receipt['accepted'] is not False
            or any(receipt[key] != value for key, value in expected.items())):
        raise ValueError(f'the {check} step receipt belongs to another source, mode, package or run')
    if receipt['comparison'].get('accepted') is not True:
        raise ValueError(f'the {check} step check refused this source')
    compiled, argv = receipt['compiled'], receipt['independent_argv']
    if (receipt['body_argv'] != [compiled['executable'], proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1']
            or not set(proof['cargo_features']) <= set(compiled['features'])
            or not re.fullmatch('[0-9a-f]{64}', receipt['executable_sha256'])
            or receipt['execution'] != dict(actual_devices=proof['expected_devices'], body_completed=1,
                                            parent_completed=None, successful_libtest_summaries=1)
            or len(argv) != 8 or argv[1] != '-I' or not PureWindowsPath(argv[2]).as_posix().endswith('/' + controller.SCRIPT)):
        raise ValueError(f'the {check} step receipt did not run the registered native body and comparison')
    if controller is mlx_steps:
        app_build.require_prepared(proof, receipt['build_preparation'])
        record = receipt['app_build']
        if app_build.check_records(proof, [record['app']], record['older_mac'], app_build.requested(request)) != record:
            raise ValueError(f'the {check} step receipt has another build record')
    verify_identity(document, receipt['runtime'])
    verify_process(receipt['discovery'], metadata_policy_payload(policy))
    verify_supervision(document, receipt['supervision'], receipt['body_argv'])
    verify_supervision(document, receipt['independent_supervision'], argv)
    verify_loaded_shards(document, receipt['input_assessment'], argv[4])
    controller.verify_report(document, receipt['comparison'], plan_sha, None)


def diagnostic_schema(request):
    controller = component_controller(request)
    return mlx_steps.schema(request) if controller is mlx_steps else controller.SCHEMA


def whole_model(request):
    """What a step-checked receipt says in place of an acceptance: the rule of its mode that decides."""
    return WHOLE_MODEL | dict(requires=mlx_steps.rule_of(request['mode']).SCHEMA)


def acceptance(request):
    """A proof whose whole-model limits were replaced is not an acceptance without its step receipt."""
    return dict(accepted=False, whole_model_limits=whole_model(request)) if step_checked(request) else dict(accepted=True)


def execution_owner(document):
    request = document['request']
    source = request['source_sha']
    require_caller(os.environ, request, source)
    run, attempt = require_checkout(document, os.environ)
    if os.environ.get('GLIMMER_QUANT_NATIVE_PLAN_SHA256') != hashlib.sha256(canonical(document)).hexdigest():
        raise ValueError('native plan differs from hosted metadata plan')
    return run, attempt


class PrivateRows:
    """Own only registered private scratch, even if a supervised arm fails."""

    def __init__(self, root, controller):
        native.unlinked_path(root, root.parent)
        if root.name != 'rows' or not root.is_dir() or any(root.iterdir()):
            raise ValueError('expected a fresh diagnostic scratch directory')
        self.root = root
        self.owner = root.stat()
        self.terminal = True  # No request admitted yet.
        self.sizes = {'runtime.json': 16384}
        if controller is w8a16_components:
            self.sizes.update({'window.current/' + k: n for k, n in controller.inventory().items()})
            self.sizes.update(controller.workspace.inventory())
            self.sizes.update({f'{case}.handle.json': 1024 for case in controller.workspace.CASES})
        elif controller in (mlx_projection, mlx_vision, w4a16_components, w4a16_q4_components, *Q8_CONTROLLERS.values()):
            self.sizes.update(controller.inventory())
            if controller is mlx_projection:
                self.sizes.update({f'{arm}/components.json': 65536 for arm in controller.ARMS})
        else:
            raise ValueError('unsupported private scratch controller')

    def supervise(self, document, argv, policy, work, env, label):
        def admitted(_policy):
            self.terminal = False
            return argv
        try:
            result = guarded(admitted, document['request']['backend'], policy, work, env, label=label)
        except SupervisionError as error:
            observed = getattr(error, 'owned_completion', None)
            if (shared_owned_completion({'owned_execution_completion': observed})
                    and observed['scope'] == 'supervisor-no-child-created'):
                self.terminal = True
            raise
        verify_supervision(document, result, argv)
        self.terminal = True
        return result

    def discard(self):
        if not self.terminal:
            raise ValueError('diagnostic completion or release unverified')
        root = self.root
        native.unlinked_path(root, root.parent)
        if not os.path.samestat(self.owner, root.stat()):
            raise ValueError('diagnostic scratch owner changed')
        # A partial arm may contain a subset of the bounded inventory. Validate
        # the entire subset before unlinking a single file. Never follow links.
        directories = {root / key.split('/')[0] for key in self.sizes if '/' in key}
        files, found = [], []

        def inspect(path):
            key = path.relative_to(root).as_posix()
            info = path.lstat()
            if (native.linked(path) or key not in self.sizes or not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1 or info.st_size > self.sizes[key]):
                raise ValueError('foreign diagnostic scratch entry')
            files.append(path)

        for path in root.iterdir():
            if path in directories and not native.linked(path) and path.is_dir():
                found.append(path)
                for entry in path.iterdir():
                    inspect(entry)
            else:
                inspect(path)
        for path in files:
            path.unlink()
        for path in found:
            path.rmdir()
        root.rmdir()

    def on_error(self, error):
        try:
            self.discard()
        except Exception:
            message = ('private diagnostic scratch retained: completion or release unverified'
                       if not self.terminal else 'private diagnostic scratch cleanup refused or incomplete')
            error.add_note(message)
            print(message, file=sys.stderr)


def execute(document):
    request, proof, policy = document['request'], document['proof'], document['policy']
    backend, source = request['backend'], request['source_sha']
    run, attempt = execution_owner(document)
    root = Path(os.environ['RUNNER_TEMP'])
    work = native.owned_output(root / f'glimmer-quant-native-work-{run}-{attempt}', root)
    out = native.owned_output(root / f'glimmer-quant-native-{run}-{attempt}', root)
    controller = component_controller(request)
    diagnostic = controller is not None
    child = (work if diagnostic and controller is not softmax else out) / 'rows'
    child.mkdir()
    private = PrivateRows(child, controller) if controller in (w8a16_components, w4a16_components, w4a16_q4_components, *Q8_CONTROLLERS.values(), mlx_projection, mlx_vision) else None
    quant_root, bf16_root = work / 'quant-reference', work / 'bf16-reference'
    error_path = root / f'glimmer-quant-native-diagnostic-{run}-{attempt}' / 'unaccepted.json'
    try:
        bref, qref = request['bf16_reference'], request['quant_reference']
        if controller in (w4a16_components, w4a16_q4_components, *Q8_CONTROLLERS.values(), mlx_projection, mlx_vision):
            controller.verify_prior(document)
        bf16.fetch(bref, bf16_root)
        artifact.fetch(qref, quant_root, bf16_root, request['build'], request['mode'], source)
        bindings = reference_binding(document, quant_root, bf16_root)
        limits = fetch_limits(document, work / 'limits', quant_root, bf16_root)
        model = document['staged_model']
        staging = {}
        if 'materialization' in request:
            snapshot, staging['materialization'] = local_int4.stage(model, work, run, attempt, source)
        else:
            snapshot = snapshots.stage(model)

        def verify_snapshot():
            if staging:
                local_int4.verify(snapshot, model, staging['materialization'])
                local_int4.verify_receipt(staging['materialization'], model, str(snapshot), run, attempt)
            else:
                oracle.verify_source_bytes(snapshot, model, runner_hub_cache({}).resolve())

        plan_path = out / 'plan.json'
        plan_path.write_bytes(canonical(document))
        plan_sha = digest(plan_path)
        env = offline_environment()
        toolchain = native.verified_toolchain(env, root=ROOT)
        preparation = native.prepare_build(proof, env)
        env.pop('MODEL_INFERENCE_CASE_FQN', None)
        env.pop('SCENEWORKS_METAL_EXECUTION_LOCK_FD', None)
        if backend == 'candle-cuda':
            env['RUSTC_WRAPPER'] = ''
            env['CANDLE_LLM_CUDA_STREAM'] = 'own'
            env.pop('CANDLE_LLM_DEVICE', None)
        metadata_policy = metadata_policy_payload(policy)
        write(work / 'metadata-policy.json', metadata_policy)
        prepare_event_streams(work)
        discovery_argv = native.command(proof, True)
        discovery = run_guarded(discovery_argv, cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=''),
                                policy=load_policy(work / 'metadata-policy.json'), stdout_path=out / 'discovery.stdout.log',
                                stderr_path=out / 'discovery.stderr.log', event_path=work / 'discovery.events.jsonl',
                                require_gpu_sample=False, reap_metadata_descendants=backend == 'candle-cuda')
        discovery = asdict(discovery)
        verify_process(discovery, metadata_policy)
        compiled = native.verify_discovery(proof, (out / 'discovery.stdout.log').read_text(encoding='utf-8'))
        if not set(proof['cargo_features']) <= set(compiled['features']):
            raise ValueError('native discovered target lacks the exact requested Cargo features')
        executable = Path(compiled['executable'])
        slot = Path(env['CARGO_TARGET_DIR']).resolve(strict=True)
        if not executable.is_absolute() or not executable.is_file() or not executable.resolve(strict=True).is_relative_to(slot):
            raise ValueError('native executable outside the selected dev-host build slot')
        executable_sha = digest(executable)
        env.update(MODEL_INFERENCE_CASE_FQN=proof['fqn'], GLIMMER_QUANT_NATIVE_PLAN=str(plan_path),
                   GLIMMER_QUANT_NATIVE_MODEL=str(snapshot), GLIMMER_QUANT_NATIVE_REFERENCE=str(quant_root),
                   GLIMMER_QUANT_NATIVE_BF16_REFERENCE=str(bf16_root), GLIMMER_QUANT_NATIVE_OUTPUT=str(child),
                   GLIMMER_QUANT_NATIVE_PLAN_SHA256=plan_sha, GLIMMER_QUANT_NATIVE_REFERENCE_SHA256=bindings['quant_reference_receipt_sha256'],
                   GLIMMER_QUANT_NATIVE_BF16_SHA256=bindings['bf16_reference_receipt_sha256'])
        write(work / 'policy.json', policy)
        argv = [compiled['executable'], proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1']
        if controller in Q8_CONTROLLERS.values():
            env.update(controller.CONTROL['environment'])
        if private:
            supervision = private.supervise(document, argv, load_policy(work / 'policy.json'), work, env, 'body')
        else:
            supervision = guarded(argv, backend, load_policy(work / 'policy.json'), work, env, label='body')
            verify_supervision(document, supervision, argv)
        copy_native_logs(work, out, policy)
        text = (out / 'body.stdout.log').read_text(encoding='utf-8') + '\n' + (out / 'body.stderr.log').read_text(encoding='utf-8')
        execution = native.verify_execution(proof, text)
        input_assessment = assess_inputs(proof, text)
        verify_loaded_shards(document, input_assessment, str(snapshot))
        verify_snapshot()
        if reference_binding(document, quant_root, bf16_root) != bindings or plan(request, source) != document or digest(executable) != executable_sha:
            raise ValueError('native proof inputs, source or compiled test changed during execution')
        if controller is softmax:
            softmax.seal(out, document, run, attempt, bindings=bindings, paths=dict(model=str(snapshot)),
                         compiled=compiled, executable_sha256=executable_sha, toolchain=toolchain,
                         discovery=discovery, discovery_argv=discovery_argv, supervision=supervision,
                         body_argv=argv, execution=execution, input_assessment=input_assessment)
            return
        if diagnostic:
            controller.verify_scratch(child)
            runtime = artifact.read_json(child / 'runtime.json')
            verify_identity(document, runtime)
            command = [sys.executable, '-I', str(ROOT / controller.SCRIPT), str(plan_path), str(snapshot),
                       str(quant_root), str(child), str(work / 'comparison.json')]
            env = offline_environment()
            for key in ('HF_TOKEN_PATH', 'HF_HOME', 'HF_MODULES_CACHE', 'HF_HUB_CACHE',
                        'PYTORCH_NO_CUDA_MEMORY_CACHING', 'PYTORCH_CUDA_ALLOC_CONF', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
                env.pop(key, None)
            env.update(PYTORCH_ALLOC_CONF='backend:native', CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0',
                       GLIMMER_QUANT_NATIVE_PLAN_SHA256=plan_sha)
            if private:
                independent = private.supervise(document, command, load_policy(work / 'policy.json'), work, env, 'components')
            else:
                independent = guarded(command, backend, load_policy(work / 'policy.json'), work, env, label='components')
                verify_supervision(document, independent, command)
            comparison = artifact.read_json(work / 'comparison.json')
            if controller in (nvfp4_components, w8a16_components, w4a16_components, w4a16_q4_components, mlx_components, mlx_rope_components,
                              mlx_rms_components, mlx_steps, mlx_projection, mlx_vision, *Q8_CONTROLLERS.values()):
                controller.verify_report(document, comparison, plan_sha, quant_root, child)
            else:
                controller.verify_report(document, comparison, plan_sha, quant_root)
            if controller in (mlx_projection, mlx_vision):
                controller.verify_prior(document)
            diagnostic_details = {}
            if controller is w8a16_components:
                # CPU-only replay of original gates before deleting private scratch.
                diagnostic_details['workspace_gates'] = controller.workspace.gates(
                    child, quant_root, bf16_root, comparison['scratch'])
            if controller is mlx_steps:
                # The v1 misses of this build, which the check records and does not judge.
                diagnostic_details.update(build_preparation=preparation, app_build=app_build.verify(proof, preparation, text, app_build.requested(request)),
                                          whole_model_misses=limit_misses(document, child, quant_root, bf16_root, None))
                mlx_steps.keep_rows(child, out)
            verify_snapshot()
            if (reference_binding(document, quant_root, bf16_root) != bindings
                    or plan(request, source) != document or digest(plan_path) != plan_sha):
                raise ValueError('component diagnostic inputs or sources changed during comparison')
            write(out / 'diagnostic.json', dict(
                schema=diagnostic_schema(request), accepted=False, source=document['source'], request=request,
                run_id=run, run_attempt=attempt, plan_sha256=plan_sha, **bindings, runtime=runtime,
                compiled=compiled, executable_sha256=executable_sha, discovery=discovery, body_argv=argv,
                supervision=supervision, execution=execution, input_assessment=input_assessment,
                independent_argv=command, independent_supervision=independent, comparison=comparison, **diagnostic_details, **staging))
            if private:
                private.discard()
            else:
                shutil.rmtree(child)
            print(json.dumps(dict(accepted=False, diagnostic=diagnostic_schema(request), source=source, run_id=run)))
            return
        result = verify_child(document, child, quant_root, bf16_root, bindings, plan_sha, limits)
        named = {} if limits is None else dict(limits_receipt_sha256=limits['receipt_sha256'])
        files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob('*')) if p.is_file()}
        receipt = dict(schema='glimmer-quant-native-receipt-v1', **acceptance(request), source=document['source'], run_id=run, run_attempt=attempt,
                       plan_sha256=plan_sha, request=request, proof=proof, policy=policy, model=document['model'],
                       staged_model=document['staged_model'],
                       **bindings, compiled=compiled, executable_sha256=executable_sha, toolchain=toolchain,
                       build_preparation=preparation, model_path=str(snapshot), discovery=discovery, discovery_argv=discovery_argv,
                       body_argv=argv, supervision=supervision, execution=execution, input_assessment=input_assessment,
                       result=result, files=files, **staging, **named)
        write(out / 'receipt.json', receipt)
        verify_directory(out, document, quant_root, bf16_root, run, attempt, limits)
        print(json.dumps(dict(**acceptance(request), source=source, run_id=run, run_attempt=attempt, build=request['build'], mode=request['mode'], backend=backend)))
    except BaseException as error:
        if private:
            private.on_error(error)
        if not isinstance(error, Exception):
            raise
        # A failed final replay must not leave any accepted candidate receipt.
        (out / 'receipt.json').unlink(missing_ok=True)
        error_path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(error, SupervisionError):
            write_unaccepted_record(error_path, kind=SELECTION, coordinate=f'{source}/{run}/{attempt}', error=error)
        else:
            write(error_path, dict(accepted=False, source_sha=source, run_id=run, run_attempt=attempt, kind=SELECTION, failure=type(error).__name__))
        copy_diagnostics(work, out, error_path.parent, policy)
        misses.retain(error, error_path.parent, child, document, run, attempt)
        if diagnostic:
            for log in ('components.stdout.log', 'components.stderr.log'):
                if (work / log).is_file():
                    try:
                        copy_native_log(work / log, error_path.parent, policy)
                    except (OSError, ValueError):
                        if not private:
                            raise
                        error.add_note('Unsafe private diagnostic log omitted')
        raise


def verify_directory(out, document, quant_root, bf16_root, run, attempt, limits=None):
    if component_controller(document['request']) is not None:
        raise ValueError('component diagnostics cannot qualify a native proof')
    variants.require_bound(document['request'], limits)
    receipt = artifact.read_json(out / 'receipt.json')
    expected = dict(schema='glimmer-quant-native-receipt-v1', **acceptance(document['request']), source=document['source'], run_id=run, run_attempt=attempt,
                    request=document['request'], proof=document['proof'], model=document['model'], policy=document['policy'],
                    staged_model=document['staged_model'])
    fields = {'plan_sha256', 'quant_reference_receipt_sha256', 'bf16_reference_receipt_sha256', 'compiled',
              'executable_sha256', 'toolchain', 'build_preparation', 'model_path', 'discovery', 'discovery_argv',
              'body_argv', 'supervision', 'execution', 'input_assessment', 'result', 'files'}
    if limits is not None:
        variants.recheck(limits)
        expected['limits_receipt_sha256'] = limits['receipt_sha256']
    if 'materialization' in document['request']:
        fields.add('materialization')
        local_int4.verify_receipt(receipt.get('materialization'), document['staged_model'], receipt['model_path'],
                                  run, attempt)
    if (set(receipt) != set(expected) | fields or any(receipt.get(k) != v for k, v in expected.items())
            or receipt.get('accepted') is not expected['accepted'] or (out / 'plan.json').read_bytes() != canonical(document)
            or not isinstance(receipt['executable_sha256'], str) or not re.fullmatch('[0-9a-f]{64}', receipt['executable_sha256'])
            or receipt['toolchain']['declaration_sha256'] != document['native_files']['rust-toolchain.toml']):
        raise ValueError('wrong native proof receipt identity')
    if any(native.linked(p) or (p.is_file() and p.stat().st_nlink != 1)
           or (p.is_dir() and p != out / 'rows') or not (p.is_file() or p.is_dir()) for p in out.rglob('*')):
        raise ValueError('unsafe native proof artifact entry')
    files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p != out / 'receipt.json'}
    names = {'plan.json', 'discovery.stdout.log', 'discovery.stderr.log', 'discovery.events.jsonl', 'body.stdout.log', 'body.stderr.log', 'body.events.jsonl', 'rows/native.json'}
    names.update(f'rows/{case["name"]}.{key}.native.f32le' for case in artifact.cases() for key in artifact.matrix_shapes(case))
    if set(files) != names or files != receipt['files'] or receipt['plan_sha256'] != files['plan.json']:
        raise ValueError('native proof evidence digest differs')
    proof = document['proof']
    discovery = native.verify_discovery(proof, (out / 'discovery.stdout.log').read_text(encoding='utf-8'))
    if (discovery != receipt['compiled'] or receipt['discovery_argv'] != native.command(proof, True)
            or not set(proof['cargo_features']) <= set(discovery['features'])):
        raise ValueError('native proof compiled target differs')
    if receipt['body_argv'] != [discovery['executable'], proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1']:
        raise ValueError('native body is not the selected discovered test')
    verify_event_streams(out, document['policy'])
    verify_process(receipt['discovery'], metadata_policy_payload(document['policy']))
    verify_supervision(document, receipt['supervision'], receipt['body_argv'])
    text = (out / 'body.stdout.log').read_text(encoding='utf-8') + '\n' + (out / 'body.stderr.log').read_text(encoding='utf-8')
    if native.verify_execution(proof, text) != receipt['execution'] or assess_inputs(proof, text) != receipt['input_assessment']:
        raise ValueError('native proof actual device, body or input receipts differ')
    verify_loaded_shards(document, receipt['input_assessment'], receipt['model_path'])
    bindings = reference_binding(document, quant_root, bf16_root)
    if any(receipt.get(key) != val for key, val in bindings.items()):
        raise ValueError('native proof oracle receipt changed')
    if not artifact.equivalent(receipt['result'], verify_child(document, out / 'rows', quant_root, bf16_root, bindings, receipt['plan_sha256'], limits)):
        raise ValueError('native proof comparisons changed')
    return digest(out / 'receipt.json')


def fetch(coordinate, out, document, quant_root, bf16_root, limits=None):
    """Authenticate the selected successful Actions run and bounded archive before replay."""
    bf16.validate_request({'selection': bf16.PROOFS['candle-cuda'], 'glimmer_reference': coordinate}, 'candle-cuda')
    source, run, attempt, aid = (coordinate[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    if source != document['source']['revision']:
        raise ValueError('native artifact source differs from its selected plan')
    actual = bf16.api(f'runs/{run}/attempts/{attempt}')
    meta = bf16.api(f'artifacts/{aid}')
    if ((actual['id'], actual['run_attempt'], actual['head_sha'], actual['event'], actual['path'], actual['status'], actual['conclusion'])
            != (run, attempt, source, 'workflow_dispatch', CALLER, 'completed', 'success')
            or actual['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or meta['id'] != aid or meta['expired'] is not False or meta['workflow_run']['id'] != run
            or meta['workflow_run']['head_sha'] != source or meta['name'] != f'glimmer-quant-native-{source}-{run}-{attempt}'
            or meta['digest'] != 'sha256:' + coordinate['artifact_sha256']):
        raise ValueError('native artifact is not from its exact successful manual run')
    data = bf16.api(f'artifacts/{aid}/zip', archive=True)
    if hashlib.sha256(data).hexdigest() != coordinate['artifact_sha256']:
        raise ValueError('native Actions artifact archive digest mismatch')
    names = {'receipt.json', 'plan.json', 'discovery.stdout.log', 'discovery.stderr.log', 'discovery.events.jsonl',
             'body.stdout.log', 'body.stderr.log', 'body.events.jsonl', 'rows/native.json'}
    names.update(f'rows/{case["name"]}.{key}.native.f32le' for case in artifact.cases() for key in artifact.matrix_shapes(case))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if (set(archive.namelist()) != names or len(entries) != len(names)
                or sum(entry.file_size for entry in entries) > 384 * 1024**2):
            raise ValueError('unexpected or oversized native proof archive')
        out.mkdir()
        (out / 'rows').mkdir()
        for item in entries:
            with (out / item.filename).open('xb') as stream:
                stream.write(archive.read(item))
    return verify_directory(out, document, quant_root, bf16_root, run, attempt, limits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request-env', required=True, choices=['MODEL_PROOF_REQUEST'])
    parser.add_argument('--expected-sha', required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument('--plan', action='store_true')
    phase.add_argument('--execute', action='store_true')
    phase.add_argument('--cleanup', action='store_true')
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env])
    require_caller(os.environ, request, args.expected_sha)
    document = plan(request, args.expected_sha)
    if args.plan:
        if component_controller(request) in (mlx_projection, mlx_vision):
            component_controller(request).verify_prior(document)
        print(json.dumps(document, allow_nan=False))
    elif args.cleanup:
        if request.get('materialization') != local_int4.POLICY:
            raise ValueError('no private INT4 snapshot requested')
        run, attempt = execution_owner(document)
        work = Path(os.environ['RUNNER_TEMP']) / f'glimmer-quant-native-work-{run}-{attempt}'
        if component_controller(request) in (mlx_projection, mlx_vision) and os.path.lexists(work / 'rows'):
            raise ValueError('retain local source while private diagnostic scratch is unresolved')
        local_int4.cleanup(document['staged_model'], work, run, attempt, args.expected_sha)
    else:
        execute(document)
