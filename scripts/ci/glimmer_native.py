"""Shared exact, manual-only Glimmer DFlash2 and PEFT native proof controller."""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import hashlib
import heapq
import io
import json
import math
import os
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import struct
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapter_reference as adapter_ctrl, glimmer_adapter_reference_artifact as adapter_art
from scripts.ci import glimmer_adapter_reference_formats as adapter_fmt, glimmer_adapted_q8 as adapted_q8
from scripts.ci import glimmer_draft_reference as draft_ctrl, glimmer_draft_reference_artifact as draft_art
from scripts.ci import glimmer_app_build as app_build, glimmer_draft_reference_formats as draft_fmt
from scripts.ci import glimmer_model_snapshot as snapshots, glimmer_mlx_image as image
from scripts.ci import glimmer_nvfp4_draft_body as draft_body
from scripts.ci import glimmer_w8a16_adapter as w8_adapter, glimmer_lora_layers_native as lora_layers
from scripts.ci import glimmer_nvfp4_draft_same_input as draft_same
from scripts.ci import glimmer_mlx_q8_parity as mlx_parity
from scripts.ci import glimmer_nvfp4_draft_components as components
from scripts.ci import glimmer_kernel_probe as kernel_probe
from scripts.ci import glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_quant_native as quant_native, glimmer_quant_reference as quant_ctrl
from scripts.ci import glimmer_quant_reference_artifact as quant_art, glimmer_reference_artifact as bf16_art
from scripts.ci import glimmer_reference_history as history, glimmer_softmax_components as softmax
from scripts.ci import glimmer_native_misses as misses, glimmer_pass_rules_native as pass_rules
from scripts.ci import glimmer_pass_rules_build as build
from scripts.ci import glimmer_variants_artifact as variants, model_inference_proofs as native
from scripts.ci.model_proof_inputs import assess_inputs, validate_contract
from scripts.ci.model_proof_resources import metadata_policy_payload
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, run_guarded, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

CALLER = quant_ctrl.CALLER_WORKFLOW
INPUT = 'glimmer_qualification_request'
KINDS = ('draft', 'adapter')
FIELDS = {'selection','source_sha','backend','policy','build','mode','download_missing','layer_residency','offload_policy',
          'bf16_reference','base_reference','draft_tier','draft_reference','adapter_origin','adapter_digest','adapter_reference','adapted_bf16_reference'}
BASE_OUTPUTS = {'plan.json','discovery.stdout.log','discovery.stderr.log','discovery.events.jsonl',
                'body.stdout.log','body.stderr.log','body.events.jsonl','rows/native.json'}
MAX_ARCHIVE = 384 * 1024**2
GREEDY_CASES = ('short','image','video','tool','schema','long')
SAMPLE_POLICY = dict(temperature=1.0, top_k=64, top_p=.95, presence_penalty=0.,
                     presence_penalty_generated_only=False, repetition_penalty=1., repetition_context=0)
SAMPLE_LIMITS = dict(js=.005, total_variation=.05, sampled_logprob_abs=.15, observed_logprob_abs=.001)


# The owner's decision of 2026-12-25: the layer check replaces the whole-model limits of this mode only (nvfp4_lora_layers_v1.md, section 1).
LAYER_CHECKED=('candle-cuda','nvfp4','mixed-bf16kv')
WHOLE_MODEL=dict(limits='v2',verdict='replaced',requires='glimmer-nvfp4-lora-layers-v1')


def layer_checked(request):
    """An adapter proof that a layer check completes: one that lora_layers_v1.md covers, or an adapter on NVFP4 with BF16 K/V,
    alone without v3 limits, or beside a draft model that v3 grades (lora_q8_draft_rules_v1.md)."""
    if lora_layers.covers(request):
        return True
    if tuple(request[key] for key in ('backend','build','mode'))!=LAYER_CHECKED or request['adapter_origin'] is None:
        return False
    return request.get(pass_rules.FIELD) is None if request['draft_tier'] is None else pass_rules.mode(request)=='grade'


def whole_model(request):
    return lora_layers.whole_model(request) if lora_layers.covers(request) else WHOLE_MODEL


def require_decisive(versions):
    """What still refuses in the layer-checked mode: the vision tower's limits and the top token. Other misses are recorded."""
    rejected={version:[key for key,value in versions.items() if not value[version]['accepted']] for version in ('v1','v2')}
    print(json.dumps(dict(whole_model_limits='replaced',compared=len(versions),rejected=rejected)),flush=True)
    wrong=[key for key in rejected['v2'] if key.endswith('.projection') or 'top_id' in versions[key]['v2']['rejected_by']]
    if wrong:
        raise ValueError(f"native output fails the vision tower limits or the top-token check: {', '.join(wrong[:8])}")
    return rejected


def selection(kind):
    if kind not in (*KINDS,'bf16'):  # glimmer_bf16_native.py shares this module's route checks
        raise ValueError('unknown native Glimmer qualification profile')
    return f'glimmer-{kind}-native'


def workflow(kind):
    return f'.github/workflows/{selection(kind)}.yml'


def registry_path(kind):
    return f'scripts/ci/{selection(kind)}-proofs.json'


def registry(kind, root=ROOT):
    value = quant_art.read_json(root / registry_path(kind))
    if set(value) != {'schema_version','proofs'} or value['schema_version'] != 1 or len(value['proofs']) != 2:
        raise ValueError('wrong dedicated native Glimmer registry')
    result = value['proofs']
    if {row['backend'] for row in result} != {'mlx','candle-cuda'}:
        raise ValueError('both exact native backends must be registered')
    for row in result:
        mlx = row['backend'] == 'mlx'
        pkg = 'mlx-llm' if mlx else 'candle-llm'
        fqn = ('provider::glimmer_draft_proof::paired_' + ('draft' if kind == 'draft' else 'peft') if mlx else
               'provider::glimmer::tests::glimmer_' + ('dflash' if kind == 'draft' else 'adapter') + '_native_provider')
        file = ('crates/llm/mlx-llm/src/provider/glimmer_draft_proof.rs' if mlx else 'crates/llm/candle-llm/src/provider/glimmer/tests.rs')
        builds = ['bf16','mlx_q8','int4'] if mlx else ['bf16','candle_q8','int4','nvfp4']
        features = ['campaign','model-inference-proof'] if mlx else ['cuda','model-inference-proof']
        devices = ['mlx-metal'] if mlx else ['candle-cuda']
        if (row['package'],row['target'],row['target_kind'],row['execution_role'],row['fqn'],row['source'],row['builds'],row['cargo_features'],row['expected_devices']) != (
                pkg,pkg.replace('-','_'),'lib','direct',fqn,file,builds,features,devices):
            raise ValueError('wrong exact native Glimmer backend proof declaration')
        if validate_contract(row, required=True)['source_identity'] != file+'::'+fqn:
            raise ValueError('wrong native proof reader contract')
    return result


# The adapter-only profile runs no assistant. Keep its placement and runner
# mapping separate from the packed-target and combined-profile policies.
MLX_BF16_ADAPTER_POLICY = dict(quant_native.MLX_POLICY, childFootprintCapBytes=70 << 30)
# Only after the assistant groups have been materialized and the measured
# process has left room for the complete serving phase (including vision).
MLX_BF16_DRAFT_POLICY = dict(quant_native.MLX_POLICY, childFootprintCapBytes=75 << 30)
BF16_DRAFT_SETTLED_MAX = 63_066_205_568
BF16_DRAFT_ROUTES = {
    f'glimmer-{kind}-native-mlx-{route}-bf16-draft-v1': f'glimmer-quant-native-mlx-{route}-v1'
    for kind in KINDS for route in ('nax', 'nax-cv-validation')
}
BF16_ADAPTER_ROUTES = {
    image.POLICY: 'glimmer-quant-native-mlx-nax-cv-validation-v1',
    'glimmer-adapter-native-mlx-nax-bf16-adapter-v1': 'glimmer-quant-native-mlx-nax-v1',
    'glimmer-adapter-native-mlx-nax-cv-validation-bf16-adapter-v1': 'glimmer-quant-native-mlx-nax-cv-validation-v1',
}


def policy_for(kind, request):
    prefix = selection(kind)+'-'
    value = request['policy']
    if not isinstance(value,str) or not value.startswith(prefix):
        raise ValueError('native Glimmer policy must bind the selected profile and physical device')
    if parity.route(kind,request) is not None:
        key=f"glimmer-quant-native-gpu{parity.POLICIES[value]['card']}-v1"
        return quant_native.POLICIES[key],quant_native.runner_for(dict(request,policy=key))
    if kernel_probe.route(kind,request) is not None:
        key=f'glimmer-quant-native-gpu{kernel_probe.placement(value)[0]}-v1'
        return quant_native.POLICIES[key],quant_native.runner_for(dict(request,policy=key))
    if components.route(kind,request) is not None:
        key=f'glimmer-quant-native-gpu{components.card(request)}-v1'
        return quant_native.POLICIES[key],quant_native.runner_for(dict(request,policy=key))
    if draft_body.route(kind,request) is not None or draft_same.route(kind,request) is not None:
        key='glimmer-quant-native-gpu1-v1'
        return quant_native.POLICIES[key],quant_native.runner_for(dict(request,policy=key))
    if mlx_parity.route(kind,request) is not None:
        key='glimmer-quant-native-mlx-nax-cv-validation-q8-resident-v3'
        return quant_native.POLICIES[key],quant_native.runner_for(dict(request,policy=key))
    if lora_layers.route(kind,request) is not None:
        return lora_layers.placement(request)
    if w8_adapter.route(kind,request) is not None:
        key='glimmer-quant-native-gpu0-v1'
        return quant_native.POLICIES[key],quant_native.runner_for(dict(request,policy=key))
    if value == softmax.ADAPTER:
        softmax.validate_request(request)
        key = 'glimmer-quant-native-gpu0-v1'
        return quant_native.POLICIES[key], quant_native.runner_for(dict(request, policy=key))
    if value == app_build.OLDER_ADAPTER_POLICY:
        if request['build'] != 'mlx_q8' or request['draft_tier'] is not None:
            raise ValueError('only the Q8 build with its adapter alone runs with the kernels of an older Mac')
        key = 'glimmer-quant-native-mlx-nax-q8-resident-v3'
        return quant_native.POLICIES[key], quant_native.runner_for(dict(request, policy=key))
    if value in BF16_DRAFT_ROUTES:
        if (request['build'] != 'bf16' or request['draft_tier'] != 'bf16'
                or (request['layer_residency'], request['offload_policy']) != ('resident', 'sequential')):
            raise ValueError('the 75 GiB MLX policy requires BF16 target and draft, resident decoder and staged vision')
        return MLX_BF16_DRAFT_POLICY, quant_native.runner_for(dict(request,policy=BF16_DRAFT_ROUTES[value]))
    if value in BF16_ADAPTER_ROUTES:
        if (kind != 'adapter' or request['build'] != 'bf16' or request['draft_tier'] is not None
                or (request['layer_residency'], request['offload_policy']) != ('resident', 'sequential')):
            raise ValueError('the 70 GiB MLX policy requires only a BF16 adapter, resident decoder and staged vision')
        return MLX_BF16_ADAPTER_POLICY, quant_native.runner_for(dict(request,policy=BF16_ADAPTER_ROUTES[value]))
    key = 'glimmer-quant-native-'+value[len(prefix):]
    if key not in quant_native.POLICIES:
        raise ValueError('unregistered native Glimmer physical policy')
    policy = quant_native.POLICIES[key]
    return policy,quant_native.runner_for(dict(request,policy=key))


def exact_request(kind, request, source):
    if (not isinstance(request,dict) or set(request)-{variants.FIELD,pass_rules.FIELD} != FIELDS or request['selection'] != selection(kind)
            or not isinstance(source,str) or not re.fullmatch('[0-9a-f]{40}',source) or request['source_sha'] != source
            or request['download_missing'] is not True or any(not isinstance(request[k],str) for k in ('backend','build','mode','policy','layer_residency','offload_policy'))
            or request['build'] not in draft_fmt.PAIRINGS or request['backend'] not in draft_fmt.PAIRINGS[request['build']]
            or request['mode'] not in draft_fmt.TARGET_MODES[request['build']]
            or request['layer_residency'] not in ('resident','sequential') or request['offload_policy'] not in ('resident','sequential')):
        raise ValueError('wrong exact native Glimmer source, pairing, mode or residency')
    proof, = [row for row in registry(kind) if row['backend']==request['backend']]
    policy,runner = policy_for(kind,request)
    if policy['backend'] != native.POLICY_BACKENDS[request['backend']] or request['build'] not in proof['builds']:
        raise ValueError('native model/backend/device policy mismatch')
    quant_native.check_placement(request,policy)
    bound=variants.requested(request)
    pass_rules.requested(request)
    if layer_checked(request) and bound is None and not lora_layers.covers(request):
        raise ValueError('LoRA on NVFP4 with BF16 K/V still needs its v2 limits for the vision tower and the top token')
    for field in ('bf16_reference','base_reference'):
        adapter_ctrl.validate_coordinate(request[field])
    if request['build']=='bf16' and request['base_reference']!=request['bf16_reference']:
        raise ValueError('BF16 target requires the same exact base coordinate')
    if request['draft_tier'] is None:
        if kind=='draft' or request['draft_reference'] is not None:
            raise ValueError('draft profile/component requires exact original assistant and reference')
    else:
        draft_fmt.exact_pair(request['backend'],request['build'],request['mode'],request['draft_tier'])
        adapter_ctrl.validate_coordinate(request['draft_reference'])
    if request['adapter_origin'] is None:
        if kind=='adapter' or any(request[k] is not None for k in ('adapter_digest','adapter_reference','adapted_bf16_reference')):
            raise ValueError('adapter profile/component requires exact original PEFT fixture and reference')
    else:
        origin=adapter_fmt.ORIGINS[request['build']]
        if request['adapter_origin']!=origin or request['adapter_digest']!=adapter_fmt.FIXTURE_DIGESTS[origin]:
            raise ValueError('foreign or unqualified BF16-origin QAD adapter transfer')
        adapter_ctrl.validate_coordinate(request['adapter_reference'])
        if request['build'].endswith('_q8'):
            adapter_ctrl.validate_coordinate(request['adapted_bf16_reference'])
        elif request['adapted_bf16_reference'] is not None:
            raise ValueError('adapted BF16 reference applies to same-origin derived Q8 only')
    if step_checked(request) and variants.FIELD in request:
        raise ValueError(f'the {quant_native.mlx_steps.named(request)} step check replaces the whole-model limits of the plain target, so it takes no v2 limits')
    return proof,policy,runner


def step_checked(request):
    """The step check grades the plain target of these drafting proofs, as in the generation proof. An adapted target keeps its limits."""
    return quant_native.step_checked(request) and request['adapter_origin'] is None


def caller_fragment(kind,text):
    name=selection(kind)
    block=quant_ctrl.mapping_block
    field=block(text,'      '+INPUT+':')
    profile=block(text,'      profile:')
    options,=[line.strip() for line in profile if line.strip().startswith('options: [')]
    call=block(text,'  '+name+':')
    selector=block(text,'  validate-selection:')
    queue=block(text,'concurrency:')
    condition=f"github.event_name == 'workflow_dispatch' && inputs.profile == '{name}'"
    group=['        '+condition+' &&',"        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    quant_prefix=['concurrency:','  group: >-',"    ${{ github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-quant-reference' &&",group[1]]
    profiles={'glimmer-quant-reference'}
    found=False
    if queue[:len(quant_prefix)]==quant_prefix:
        for offset in range(len(quant_prefix),len(queue)-1,2):
            match=re.fullmatch(r"        github.event_name == 'workflow_dispatch' && inputs.profile == '([a-z0-9-]+)' &&",queue[offset])
            if not match or queue[offset+1]!=group[1] or match[1] in profiles:
                break
            profiles.add(match[1])
            if match[1]==name:
                found=True
                break
    memory_clause="        github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-memory-terminal' &&"
    memory_order=(memory_clause not in queue or queue.count(memory_clause)==1 and group[0] in queue and queue.index(group[0])<queue.index(memory_clause))
    if (not {'on:','  workflow_dispatch:'}<=set(text.splitlines()) or options[10:-1].split(', ').count(name)!=1
            or not {'        type: choice','        required: true','        default: ""'}<=set(profile)
            or field!=['      '+INPUT+':',"        description: 'Exact profile-specific Glimmer qualification request JSON.'",'        type: string','        required: false',"        default: '{}'"]
            or call!=['  '+name+':','    needs: validate-selection','    if: '+condition,'    permissions:','      contents: read','      actions: read','    uses: ./'+workflow(kind),'    with:','      request: ${{ inputs.'+INPUT+' }}']
            or '          MODEL_PROFILE: ${{ inputs.profile }}' not in selector
            or '        run: python3.12 scripts/check_model_inference_policy.py --validate-selection' not in selector
            or not found or not memory_order or queue.count(group[0])!=1 or '  cancel-in-progress: false' not in queue):
        raise ValueError('native Glimmer needs its exact manual profile, shared field and unique queued attempt')
    return dict(profile=name,input=field,call=call,selector=selector,queue=group)


def require_caller(kind,env,request,source):
    ref=env.get('GITHUB_REF','')
    if (env.get('GITHUB_ACTIONS')!='true' or env.get('GITHUB_EVENT_NAME')!='workflow_dispatch'
            or env.get('GITHUB_REPOSITORY','').lower()!='sceneworks/inference' or env.get('GITHUB_SHA')!=source
            or env.get('GITHUB_WORKFLOW_SHA')!=source or not ref.startswith(('refs/heads/','refs/tags/'))
            or env.get('GITHUB_WORKFLOW_REF')!=f'SceneWorks/inference/{CALLER}@{ref}'):
        raise ValueError('native Glimmer requires the registered manual Actions caller')
    inputs=json.loads(Path(env['GITHUB_EVENT_PATH']).read_bytes())['inputs']
    if inputs.get('profile')!=selection(kind) or canonical(json.loads(inputs[INPUT]))!=canonical(request):
        raise ValueError('native Glimmer selection and request carrier differ')


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True,encoding='utf-8').strip()


def metadata(request,source,caller):
    manifest=quant_art.read_json(ROOT/quant_ctrl.MODEL_FILES)
    model=draft_fmt.target_model(request['build'],manifest)
    bref=request['bf16_reference']['source_sha']
    bf16_art.verify_ancestry(bref,source)
    if request['build']!='bf16':
        quant_native.verify_reference_ancestry(dict(request,quant_reference=request['base_reference']),source)
    result=dict(model=model,draft=None,adapter=None,reference_files={})
    if request['draft_tier'] is not None:
        files,target,draft,_=draft_ctrl.closure(request['build'],request['draft_tier'])
        ancestor=request['draft_reference']['source_sha']
        files=history.checked_files('draft',files,request['draft_reference'],request,source)
        previous=quant_art.read_json(ROOT/draft_fmt.DRAFT_MANIFEST)
        old_manifest=json.loads(git('show',f'{ancestor}:{draft_fmt.DRAFT_MANIFEST}'))
        old_target=json.loads(git('show',f'{ancestor}:{quant_ctrl.MODEL_FILES}'))
        if (draft_fmt.pinned_draft(request['draft_tier'],old_manifest)!=draft or draft_fmt.pinned_draft(request['draft_tier'],previous)!=draft
                or draft_fmt.target_model(request['build'],old_target)!=target or target!=model
                or draft_ctrl.caller_fragment(git('show',f'{ancestor}:{CALLER}'))!=draft_ctrl.caller_fragment(caller)):
            raise ValueError('native draft reference source, pairing or selected caller changed')
        result.update(draft=draft)
        result['reference_files']['draft']=files
    if request['adapter_origin'] is not None:
        files,adapted_model,adapter=adapter_ctrl.closure(request)
        ancestor=request['adapter_reference']['source_sha']
        files=history.checked_files('adapter',files,request['adapter_reference'],request,source)
        old_target=json.loads(git('show',f'{ancestor}:{quant_ctrl.MODEL_FILES}'))
        if adapter_fmt.model_for(request['build'],old_target)!=adapted_model or adapter_ctrl.caller_route(git('show',f'{ancestor}:{CALLER}'))!=adapter_ctrl.caller_route(caller):
            raise ValueError('native adapter reference source, pairing or selected caller changed')
        adapter_ctrl.verify_references_ancestry(request,source)
        result.update(adapter=adapter)
        result['reference_files']['adapter']=files
    return result


def plan(kind,request,source,*,replay=False):
    proof,policy,runner=exact_request(kind,request,source)
    current=git('rev-parse','HEAD')
    exact=native.repository_identity(current if replay else source)
    from scripts.ci.glimmer_source_closure import SOURCE_CLOSURE_PATHS, source_identity
    identity=source_identity(source, ROOT)
    if not replay and exact!=identity:
        raise ValueError('native producer identity differs from the shared release source closure')
    caller=(ROOT/CALLER).read_text(encoding='utf-8')
    bound=metadata(request,current if replay else source,caller)
    qualified=set(bound)
    common=[*app_build.SOURCES,'scripts/ci/glimmer_native.py','scripts/ci/glimmer_quant_native.py',quant_art.HISTORY,history.PATH,'scripts/ci/glimmer_model_snapshot.py',
            f'scripts/ci/glimmer_{kind}_native.py',workflow(kind),registry_path(kind),proof['source'],
            'crates/llm/test-support/glimmer_native.rs','crates/llm/test-support/glimmer_reference.rs',
            'scripts/ci/model-input-readers.json','scripts/ci/model_proof_inputs.py','rust-toolchain.toml','Cargo.lock']
    if request['policy']==image.POLICY:
        common.extend(image.SOURCES)
    parity_case=parity.route(kind,request)
    if parity_case is not None:
        bound[parity.field(request)]=parity_case
        common.extend(parity.SOURCES)
    probe=kernel_probe.route(kind,request)
    if probe is not None:
        bound[kernel_probe.FIELD]=probe
        common.extend(kernel_probe.SOURCES)
    component_case=components.route(kind,request)
    if component_case is not None:
        bound[components.FIELD]=component_case
        common.extend(components.SOURCES)
    body_case=draft_body.route(kind,request)
    if body_case is not None:
        bound[draft_body.FIELD]=body_case
        common.extend(draft_body.SOURCES)
    same_case=draft_same.route(kind,request)
    if same_case is not None:
        bound[draft_same.FIELD]=same_case
        common.extend(draft_same.SOURCES)
    q8_case=mlx_parity.route(kind,request)
    if q8_case is not None:
        bound[mlx_parity.FIELD]=mlx_parity.bind(q8_case,bound)
        common.extend(mlx_parity.SOURCES)
        if 'geometry' in q8_case:
            common.extend(mlx_parity.geometry.SOURCES)
    window=w8_adapter.route(kind,request)
    if window is not None:
        bound[w8_adapter.FIELD]=window
        common.extend(w8_adapter.SOURCES)
    layers=lora_layers.route(kind,request)
    if layers is not None:
        bound[lora_layers.FIELD]=layers
    common.extend(lora_layers.sources(request))
    if request['policy']==softmax.ADAPTER:
        common.extend(softmax.SOURCES)
    if step_checked(request):
        common.extend(misses.SOURCES)
    if adapted_q8.selected(request):
        common.extend(adapted_q8.SOURCES)
    route=None if set(bound)==qualified and request['policy'] not in (image.POLICY,softmax.ADAPTER) else request['policy']
    variants.requested(request,route)
    pass_rules.requested(request,route)
    common.extend(variants.plan_sources(request,current if replay else source))
    common.extend(pass_rules.plan_sources(request,current if replay else source))
    files={name:digest(ROOT/name) for name in common}
    # The same full release closure includes shared layers, kernels, vendor,
    # checkpoint readers, Cargo patches, workflows, guards and supervisors.
    # Record Git object identities, including an explicit empty entry for any
    # absent optional path. The shared helper refuses any closure delta on replay.
    files.update({path+'#git-object':git('ls-tree','HEAD','--',path) for path in SOURCE_CLOSURE_PATHS})
    return dict(schema=selection(kind)+'-plan-v1',source=identity,request=request,proof=proof,policy=policy,runner=runner,
                staged_model=snapshots.staged_model(request['build']),native_files=files,
                caller_route_sha256=hashlib.sha256(canonical(caller_fragment(kind,caller))).hexdigest(),**bound)


def require_checkout(kind,document,env):
    backend=document['request']['backend']
    native.require_host(backend,env,route='nax' if backend=='mlx' else 'hosted')
    run,attempt=env.get('GITHUB_RUN_ID',''),env.get('GITHUB_RUN_ATTEMPT','')
    if (env.get('MODEL_PROOF_RUNNER_ENVIRONMENT')!='self-hosted' or not re.fullmatch('[1-9][0-9]*',run)
            or not re.fullmatch('[1-9][0-9]*',attempt) or (backend=='candle-cuda')!=(os.name=='nt')):
        raise ValueError('native Glimmer requires the exact self-hosted run attempt')
    name=f'{selection(kind)}-src-{run}-{attempt}'
    expected=Path(env['GITHUB_WORKSPACE']).resolve()/name
    if env.get('GLIMMER_NATIVE_CWD')!=name or native.linked(expected) or ROOT.resolve(strict=True)!=expected or Path.cwd().resolve(strict=True)!=expected:
        raise ValueError('native Glimmer must run in its isolated exact checkout')
    return int(run),int(attempt)


def get_references(document,root,native_sha):
    request=document['request']
    bf16_root=root/'bf16-reference'
    bf16_sha=bf16_art.fetch(request['bf16_reference'],bf16_root)
    base_root=bf16_root
    base_sha=bf16_sha
    if request['build']!='bf16':
        base_root=root/'base-reference'
        base_sha=quant_art.fetch(request['base_reference'],base_root,bf16_root,request['build'],request['mode'],native_sha)
        if request['build'].endswith('_q8') and quant_art.read_json(base_root/'manifest.json')['bf16_fidelity_decision']['passed'] is not True:
            raise ValueError('same stored Q8 source did not pass its independent base fidelity')
    adapted_root=None
    adapted_sha=None
    if request['adapted_bf16_reference'] is not None:
        adapted_root=root/'adapted-bf16-reference'
        adapted_sha=adapter_art.fetch(request['adapted_bf16_reference'],adapted_root,bf16_root,bf16_root,None,native_sha,
                                      ('bf16','native-bf16kv','bf16',request['adapter_digest']))
    draft_root=draft_sha=None
    if document['draft'] is not None:
        draft_root=root/'draft-reference'
        draft_sha=draft_art.fetch(request['draft_reference'],draft_root,native_sha,request['backend'],request['build'],request['mode'],request['draft_tier'])
    adapter_root=adapter_sha=None
    if document['adapter'] is not None:
        adapter_root=root/'adapter-reference'
        adapter_sha=adapter_art.fetch(request['adapter_reference'],adapter_root,base_root,bf16_root,adapted_root,native_sha,
                                      tuple(request[k] for k in ('build','mode','adapter_origin','adapter_digest')))
    roots=dict(bf16_reference=bf16_root,base_reference=base_root,adapted_bf16_reference=adapted_root,
               draft_reference=draft_root,adapter_reference=adapter_root)
    return roots,reference_binding(document,roots)


def fetch_limits(document,root,roots,bindings,native_sha):
    """The v2 limits this request names, bound to the same sealed references. None keeps v1."""
    request=document['request']
    coordinate=variants.requested(request)
    if coordinate is None:
        return None
    adapted=document['adapter'] is not None
    kind='adapter' if adapted else 'bf16' if request['build']=='bf16' else 'quant'
    names=dict(bf16='bf16',quant='base',adapted_bf16='adapted_bf16',adapter='adapter')
    receipts=dict(bf16='bf16_receipt_sha256',quant='base_receipt_sha256',adapted_bf16='adapted_bf16_receipt_sha256',
                  adapter='adapter_reference_receipt_sha256')
    from scripts.ci.glimmer_variants import reference_names
    references={name:(request[names[name]+'_reference'],roots[names[name]+'_reference'],bindings[receipts[name]])
                for name in reference_names(kind,request['build'])}
    return variants.fetch(coordinate,root/'limits',kind,request['build'],request['mode'],references,native_sha)


def reference_binding(document,roots):
    request=document['request']
    coordinate=request['bf16_reference']
    bref=roots['bf16_reference']
    base=roots['base_reference']
    if request['build']=='bf16':
        if base!=bref:
            raise ValueError('BF16 base and BF16 oracle must be identical')
        bf16_sha=base_sha=bf16_art.verify_directory(bref,coordinate['source_sha'],coordinate['run_id'],coordinate['run_attempt'])
    else:
        # Recheck the same target, consuming revision and fidelity gate as the packed provider.
        target=dict(request,quant_reference=request['base_reference'])
        bound=quant_native.reference_binding(dict(source=document['source'],request=target),base,bref)
        bf16_sha=bound['bf16_reference_receipt_sha256']
        base_sha=bound['quant_reference_receipt_sha256']
    draft_sha=None
    if document['draft'] is not None:
        coordinate=request['draft_reference']
        root=roots['draft_reference']
        value=quant_art.read_json(root/'receipt.json')
        exact=value['request']
        if tuple(exact[k] for k in ('backend','build','mode','draft_tier'))!=tuple(request[k] for k in ('backend','build','mode','draft_tier')) or value['draft']!=document['draft'] or value['target']!=document['model']:
            raise ValueError('draft oracle does not bind selected native target and original assistant')
        draft_sha=draft_art.verify_directory(root,coordinate['source_sha'],coordinate['run_id'],coordinate['run_attempt'],exact)
    adapted_sha=adapter_sha=None
    if document['adapter'] is not None:
        adapted_root=roots['adapted_bf16_reference']
        if adapted_root is not None:
            coordinate=request['adapted_bf16_reference']
            adapted_sha=adapter_art.verify_directory(adapted_root,coordinate['source_sha'],coordinate['run_id'],coordinate['run_attempt'],bref,bref,None)
        coordinate=request['adapter_reference']
        root=roots['adapter_reference']
        adapter_sha=adapter_art.verify_directory(root,coordinate['source_sha'],coordinate['run_id'],coordinate['run_attempt'],base,bref,adapted_root)
        value=quant_art.read_json(root/'receipt.json')
        exact=value['request']
        keys=('build','mode','adapter_origin','adapter_digest','bf16_reference','base_reference','adapted_bf16_reference')
        if any(exact[k]!=request[k] for k in keys) or value['adapter']!=document['adapter'] or value['model']['sha256']!=document['model']['sha256']:
            raise ValueError('adapted oracle does not bind exact native target, factors and reference ancestry')
    return dict(reference_receipt_sha256=draft_sha if request['selection']==selection('draft') else adapter_sha,
                bf16_receipt_sha256=bf16_sha,base_receipt_sha256=base_sha,adapted_bf16_receipt_sha256=adapted_sha,
                draft_reference_receipt_sha256=draft_sha,adapter_reference_receipt_sha256=adapter_sha)


def expected_inputs():
    return {case['name']:dict(input_ids=case['input_ids'],position_ids=case['position_ids'],
            media_ranges=[pair for medium in case['media'] for pair in medium['token_ranges']]) for case in quant_art.cases()}


def target_shapes(document,case):
    shapes=quant_art.matrix_shapes(case)
    return {key:shape for key,shape in shapes.items() if document['adapter'] is not None or document['request']['build']!='bf16' or not key.startswith('tap')}


def draft_inventory():
    values={}
    for case in draft_fmt.CASES:
        shapes=draft_fmt.matrix_shapes(case)
        values.update({draft_art.matrix_file(case,key):shape for key,shape in shapes.items()})
        axes,scores=draft_art.actual_selector_files(case)
        values[axes]=[case['block_rows']-1,2,draft_fmt.TOPK]
        values[scores]=shapes['selector_scores']
    return values


def matrix_inventory(document,sample_rows):
    values={f'target.{case["name"]}.{key}.native.f32le': shape for case in quant_art.cases() for key,shape in target_shapes(document,case).items()}
    if document['draft'] is not None:
        values.update(draft_inventory())
    if document['adapter'] is not None:
        values.update({adapter_art.witness_file(target,plane):shape for target,planes in adapter_fmt.witness_shapes().items() for plane,shape in planes.items()})
    if type(sample_rows) is not int or not 1<=sample_rows<=64:
        raise ValueError('sampled proof requires 1–64 actual committed target rows')
    for label in ('baseline','selected'):
        values[f'sampled.{label}.f32le']=[sample_rows,draft_fmt.VOCAB]
    return values


def verify_bf16_rows(path,root,case,key,shape):
    primary=root/f'{case["name"]}.{key}.bf16.f32le'
    shadow=root/f'{case["name"]}.{key}.fp32.f32le'
    limits,ids,margins,_=quant_art.analyze_matrix(primary,shadow,shape,None,case['forced_ids'] if key=='logits' else None)
    if path.stat().st_size!=4*math.prod(shape):
        raise ValueError('wrong native BF16 output extent')
    worst=[0.]*3
    stable=0
    with primary.open('rb') as reference,path.open('rb') as actual:
        for index in range(shape[0]):
            expected,observed=quant_art.row(reference,shape[1]),quant_art.row(actual,shape[1])
            metric,_,_=quant_art.distances(expected,observed)
            if any(value>limits[name] for name,value in zip(quant_art.METRICS,metric,strict=True)):
                raise ValueError(f'native BF16 {case["name"]}/{key} exceeds independent numerical limit')
            worst=[max(x,y) for x,y in zip(worst,metric,strict=True)]
            if key=='logits' and margins[index]>2*limits['max_abs']:
                if max(range(shape[1]),key=lambda j:(observed[j],-j))!=ids[index]:
                    raise ValueError('native BF16 stable target token differs')
                stable+=1
    return dict(errors=dict(zip(quant_art.METRICS,worst,strict=True)),limits=limits,stable_top_ids=stable)


def versioned_rows(document,path,roots,case,key,limits):
    """One target matrix under v1 and v2, with the unchanged fidelity metrics."""
    request=document['request']
    label=f'{case["name"]}.{key}'
    if document['adapter'] is not None:
        adapted=roots['adapted_bf16_reference']
        baselines=dict(unadapted_delta=adapter_art.base_file(request,roots['base_reference'],case,key),
                       adapted_bf16_fidelity=None if adapted is None else adapted/f'{label}.primary.f32le')
        sealed=roots['adapter_reference']
    elif request['build']=='bf16':
        baselines,sealed={},roots['bf16_reference']
    else:
        baselines=dict(bf16_fidelity=None if key.startswith('tap') else roots['bf16_reference']/f'{label}.bf16.f32le')
        sealed=roots['base_reference']
    return variants.native_rows(limits,label,path,sealed,baselines,case['forced_ids'] if key=='logits' else None)


def target_comparison(document,output,roots,*,diagnostics=None,rows=None,bindings=None,limits=None,graded=None):
    request=document['request']
    variants.require_bound(request,limits)
    replaced,covered=layer_checked(request),lora_layers.covers(request)
    results=[]
    versions={}
    for case in quant_art.cases():
        record=dict(case)
        for key,shape in target_shapes(document,case).items():
            path=output/f'target.{case["name"]}.{key}.native.f32le'
            if limits is not None:
                record[key]=versioned_rows(document,path,roots,case,key,limits)
                versions[f'{case["name"]}.{key}']=record[key]['versions']
            elif document['adapter'] is not None:
                oracle=roots['adapter_reference']
                exact=quant_art.read_json(oracle/'receipt.json')['request']
                if covered:
                    record[key]=lora_layers.recorded_rows(path,oracle,exact,case,key,shape,roots['base_reference'])
                else:
                    moved=adapted_q8.selected(request)
                    adapted=roots['adapted_bf16_reference']
                    record[key]=adapter_art.verify_native_rows(path,oracle,exact,case,key,shape,roots['base_reference'],None if moved else adapted)
                    if moved:
                        record[key]['adapted_bf16_fidelity']=adapted_q8.drift(path,oracle,adapted,case,key,shape)
            elif request['build']=='bf16':
                record[key]=verify_bf16_rows(path,roots['bf16_reference'],case,key,shape)
            else:
                verify=quant_native.recorded_rows if step_checked(request) else quant_art.verify_native_rows
                record[key]=verify(path,roots['base_reference'],case,key,shape,roots['bf16_reference'])
                if record[key]['bf16_fidelity'] is None:
                    del record[key]['bf16_fidelity']
        results.append(record)
    rejected={} if limits is None else dict(limits_rejected=(require_decisive if replaced else variants.require_native)(versions))
    if replaced:
        rejected['whole_model_misses']=limit_misses(document,output,roots,limits)
        if covered:
            lora_layers.require_vision(rejected['whole_model_misses'],whole_model(request)['limits'])
    if document['adapter'] is not None:
        witness=adapter_art.verify_witnesses(output,document['adapter'],adapter_fmt.DATA/'peft'/document['adapter']['origin'])
        # Recompute residuals from the actual native original input and sealed
        # factor bytes, then compare all four observed planes with the separate
        # real short-case adapter oracle. This rules out an arbitrary probe input.
        # Sealed v3 adapter limits replace this comparison. Their grade already reports its verdict. Draft limits do not.
        # The layer check replaces it too: `whole_model_misses` lists these planes.
        for name,planes in adapter_fmt.witness_shapes().items() if 'adapter' not in (graded or {}) and not replaced else ():
            errors={}
            for plane,shape in planes.items():
                filename=adapter_art.witness_file(name,plane)
                key='selector_hidden' if plane=='residual' else 'layer0_residual'
                try:
                    errors[plane]=draft_art.compare_native_matrix(roots['adapter_reference']/filename,output/filename,shape,key)
                except ValueError as error:
                    if diagnostics is not None:
                        try:
                            failure=adapter_witness_failure(output,roots['adapter_reference'],rows,
                                bindings['adapter_reference_receipt_sha256'],name,plane,error)
                            diagnostics['adapter_witness_failure']=failure
                            error.add_note('Independent adapter witness: '+json.dumps(failure,allow_nan=False))
                        except Exception as diagnostic_error:
                            error.add_note('Adapter witness diagnostic unavailable: '+type(diagnostic_error).__name__)
                    raise
            witness[name]['independent_plane_errors']=errors
        selected_q8 = adapted_q8.selected(request)
        decision=(adapted_q8.decisions(request,results,roots['adapter_reference'],roots['adapted_bf16_reference'])
                  if selected_q8 else adapter_art.decisions(request,results))
        transfer=document['adapter']['bf16_origin_transfer']
        fidelity=decision['adapted_bf16_fidelity']
        if selected_q8:
            extra=dict(reference_parity=fidelity['reference_parity']['passed'] is True,
                       native_fidelity=fidelity['native_fidelity']['passed'] is True,
                       fidelity_status=fidelity['fidelity_status'])
            transfer_parity=fidelity['passed'] is True
        else:
            extra={}
            transfer_parity=transfer=='same-origin' or fidelity['passed'] is True
        return dict(cases=results,adapter_witnesses=witness,adapter_decisions=decision,
                    bf16_transfer='refused' if transfer.startswith('refused') else 'qualified',
                    transfer_parity=transfer_parity,**extra,**rejected)
    fidelity=None if request['build']=='bf16' else quant_art.fidelity_decision(request['build'],results)
    if request['build'].endswith('_q8') and fidelity['passed'] is not True:
        raise ValueError('native unadapted Q8 fidelity failed')
    if step_checked(request):
        rejected['whole_model_misses']=quant_native.whole_model_misses(document,output,roots['base_reference'],roots['bf16_reference'],'target.')
    return dict(cases=results,bf16_fidelity_decision=fidelity,**rejected)


def actual_codebook_packet(document,bindings,books):
    return dict(draft=document['draft'],reference_receipt_sha256=bindings['draft_reference_receipt_sha256'],
                rows=[dict(direction=d,token=token,values=list(values)) for (d,token),values in sorted(books.cache.items())])


class ArchivedCodebooks:
    """Replay only source rows extracted and sealed by the successful guarded producer."""
    def __init__(self,document,bindings,path):
        value=quant_art.read_json(path)
        if set(value)!={'draft','reference_receipt_sha256','rows'} or value['draft']!=document['draft'] or value['reference_receipt_sha256']!=bindings['draft_reference_receipt_sha256']:
            raise ValueError('raw selector codebook packet has foreign source or oracle identity')
        self.reference_receipt_sha256=value['reference_receipt_sha256']
        self.rows={}
        self.used=set()
        for row in value['rows']:
            key=(row['direction'],row['token'])
            data=row['values']
            if (set(row)!={'direction','token','values'} or key in self.rows or key[0] not in ('predecessor','successor')
                    or type(key[1]) is not int or not 0<=key[1]<draft_fmt.VOCAB or len(data)!=draft_fmt.RANK
                    or any(type(v) not in (float,int) or not math.isfinite(v) or adapter_art.round_bf16(v)!=v for v in data)):
                raise ValueError('invalid raw original BF16 codebook row')
            self.rows[key]=data
        if not self.rows or len(self.rows)>2*sum(case['block_rows']*draft_fmt.TOPK for case in draft_fmt.CASES):
            raise ValueError('wrong bounded used selector row inventory')

    def require_reference(self,root):
        if self.reference_receipt_sha256!=digest(root/'receipt.json'):
            raise ValueError('raw selector packet belongs to another independent reference')

    def row(self,direction,token):
        key=(direction,token)
        if key not in self.rows:
            raise ValueError('missing used original selector codebook row')
        self.used.add(key)
        return self.rows[key]

    def finish(self):
        if self.used!=set(self.rows):
            raise ValueError('foreign unused selector rows in native packet')


def with_books(document,roots,bindings,packet,draft_snapshot,use):
    """Run use(books) on the original codebooks and archive the rows it read, or replay that archive."""
    if draft_snapshot is not None:
        with draft_art.SelectorCodebooks(roots['draft_reference'],draft_snapshot) as books:
            results=use(books)
            value=actual_codebook_packet(document,bindings,books)
        # Only a fully rehashed original source may publish the tapped codebook subset.
        write(packet,value)
    else:
        books=ArchivedCodebooks(document,bindings,packet)
        results=use(books)
        books.finish()
    return results


def compare_draft(document,output,roots,bindings,packet,draft_snapshot=None):
    if document['draft'] is None:
        return None
    ref=roots['draft_reference']
    def compare(books):
        return [draft_art.compare_native_case(ref,output,case['name'],books) for case in draft_fmt.CASES]
    return with_books(document,roots,bindings,packet,draft_snapshot,compare)


def grade_pass_rules(document,output,roots,bindings,packet,draft_snapshot,bound):
    """Every component under its sealed v3 limits, each with the old verdict beside it."""
    graded={}
    if 'draft' in bound:
        def grade(books):
            return pass_rules.grade_draft(bound['draft'],output,roots['draft_reference'],books)
        graded['draft']=with_books(document,roots,bindings,packet,draft_snapshot,grade)
    if 'adapter' in bound:
        graded['adapter']=pass_rules.grade_adapter(bound['adapter'],output,roots['adapter_reference'],document['adapter'])
    return graded


def record_codebooks(document,output,roots,bindings,packet,draft_snapshot,bound):
    """A recorded run keeps the codebook rows its later selector check needs. No verdict is formed or printed."""
    def read(books):
        for case in pass_rules.inputs.draft_cases(document['request'][pass_rules.FIELD]['input']):
            pass_rules.attempted(draft_art.compare_actual_selector,roots['draft_reference'],output,case,books)
    if document['draft'] is not None:
        with_books(document,roots,bindings,packet,draft_snapshot,read)


def token_ids(value):
    return isinstance(value,list) and bool(value) and all(type(token) is int and 0<=token<draft_fmt.VOCAB for token in value)


def expected_depth(document):
    request=document['request']
    # MLX packed global GQA (32 Q / 2 KV) fits only two verification rows
    # inside the supported vector kernel. The BF16 path and Candle support 3.
    return 1 if request['backend']=='mlx' and request['build']!='bf16' else 3


def verify_run(run,document,*,draft):
    fields={'token_ids','text','finish_reason','done_events','prompt_tokens','generated_tokens','target_forwards','elapsed_ns','proposer',
            'proposed_tokens','accepted_tokens','verify_steps','prefix_hit_tokens','fallbacks','tool_calls','prompt_token_ids','adapter_digest',
            'requested_depth','effective_depth','requested_verify','effective_verify','draft_format','draft_precision','demoted_at','draft_forwards'}
    if not isinstance(run,dict) or not fields<=set(run) or not token_ids(run['token_ids']) or not token_ids(run['prompt_token_ids']):
        raise ValueError('missing actual streamed native token or ordered rendered prompt witness')
    for key in ('done_events','prompt_tokens','generated_tokens','target_forwards','elapsed_ns','proposed_tokens','accepted_tokens','verify_steps','prefix_hit_tokens','draft_forwards'):
        if type(run[key]) is not int or run[key]<0:
            raise ValueError('invalid native generation observation '+key)
    if (run['done_events']!=1 or run['finish_reason'] not in ('stop','length') or run['prompt_tokens']!=len(run['prompt_token_ids'])
            or run['generated_tokens']!=len(run['token_ids']) or min(run['target_forwards'],run['elapsed_ns'])<=0
            or run['accepted_tokens']>run['proposed_tokens'] or run['prefix_hit_tokens']>run['prompt_tokens']
            or not isinstance(run['fallbacks'],list) or any(not isinstance(reason,str) or not reason for reason in run['fallbacks'])
            or not isinstance(run['text'],str) or not isinstance(run['tool_calls'],list) or not (run['text'].strip() or run['tool_calls'])
            or run['adapter_digest']!=document['request']['adapter_digest']):
        raise ValueError('native generation lacked actual work, exact loaded adapter, ordered prompt identity, or timings')
    depth=expected_depth(document) if draft else None
    tier=document['request']['draft_tier']
    precision=(tier if tier=='bf16' else tier+'-w4a16') if draft else None
    if (run['requested_depth']!=depth or run['effective_depth']!=depth
            or draft and (type(run['requested_depth']) is not int or type(run['effective_depth']) is not int)
            or run['requested_verify']!='linear' or run['effective_verify']!='linear'
            or run['demoted_at'] is not None or run['draft_format']!=('dflash2' if draft else None) or run['draft_precision']!=precision
            or run['proposer']!=('block_draft' if draft else 'none')):
        raise ValueError('mandatory native run did not execute exact requested supported depth, draft precision and linear verifier')
    if draft and min(run['proposed_tokens'],run['verify_steps'],run['draft_forwards'])<=0:
        raise ValueError('mandatory native block-draft run lacked actual draft forwards, proposals or verification')
    if not draft and any(run[key] for key in ('proposed_tokens','accepted_tokens','draft_forwards')):
        raise ValueError('plain baseline unexpectedly executed a draft')
    return run


def equal_greedy(a,b):
    return all(a[k]==b[k] for k in ('token_ids','text','finish_reason','tool_calls','prompt_tokens','generated_tokens','prompt_token_ids','adapter_digest'))


def prefix_length(a,b):
    return next((i for i,(left,right) in enumerate(zip(a,b)) if left!=right),min(len(a),len(b)))


def key_hash(key):
    if not isinstance(key,list) or not key or any(type(token) is not int or not -(2**31)<=token<2**31 for token in key):
        raise ValueError('invalid actual ordered cache lookup key')
    return 'sha256:'+hashlib.sha256(struct.pack(f'<{len(key)}i',*key)).hexdigest()


def mlx_media_key(case,changed):
    """Reconstruct the actual MLX sealed media key from independent frozen RGB8 source bytes.

    The prefix proof changes exactly the first byte of frame zero by XOR 1. No
    learned preprocessing occurs here. The publisher fixture provides geometry,
    exact original RGB checksums, groups and timestamps.
    """
    ids=case['input_ids']
    hasher=hashlib.sha256(b'Glimmer fused media v1')
    hasher.update(struct.pack('<9i',*ids[:9]))
    media=case['media']
    hasher.update(struct.pack('<Q',sum(len(item['token_ranges']) for item in media)))
    for item in media:
        height,width=item['input_hw'];grid_height,grid_width=item['grid_hw']
        frames=[]
        for seed,checksum in zip(item['source_seeds'],item['source_rgb_sha256'],strict=True):
            rgb=bytearray((17*y+13*x+31*c+53*seed+(y//3%2)*103+(x//7%2)*67)%256
                          for y in range(height) for x in range(width) for c in range(3))
            if hashlib.sha256(rgb).hexdigest()!=checksum:
                raise ValueError('independent prefix RGB fixture digest differs')
            frames.append(rgb)
        if changed:
            frames[0][0]^=1
        groups=item['groups_frame_indices'] if item['kind']=='video' else [[0,0]]
        for (start,end),group in zip(item['token_ranges'],groups,strict=True):
            hasher.update(bytes([int(item['kind']=='video')]))
            hasher.update(struct.pack('<4Q',start,end,grid_width,grid_height))
            for index in group:
                hasher.update(struct.pack('<II',width,height))
                hasher.update(frames[index])
    for item in media:
        if item['kind']=='video':
            timestamps=item['timestamps_seconds']
            hasher.update(struct.pack('<Q',len(timestamps)))
            hasher.update(struct.pack(f'<{len(timestamps)}f',*timestamps))
    return [-1,*struct.unpack('<8i',hasher.digest()),*ids[9:]]


def candle_lookup_key(ids):
    first=next((i for i,token in enumerate(ids) if token in (200080,200082)),None)
    if first is None or first<=0:
        raise ValueError('missing real Glimmer pre-vision delimiter')
    return ids[:first+1]


def tiled_snapshots(document):
    """Whether this mode keeps prefix snapshots only between whole tiles."""
    return document['request']['backend']!='mlx'


def verify_second_turn(document,turns):
    """The second turn of a chat equals its run from an empty cache in every combination of drafting, and in a wave."""
    if set(turns)!={'case','runs','wave_token_ids','wave_prompt_token_ids'} or turns['case']!='window':
        raise ValueError('incomplete warm second turn record')
    order=[(None,False),('plain',False)]
    if document['draft'] is not None:
        order+=[(None,True),('plain',True),('draft',False),('draft',True)]
    if [entry['first'] for entry in turns['runs']]!=[first for first,_ in order]:
        raise ValueError('second turn lacks a combination of drafted and plain turns')
    runs=[verify_run(entry['second'],document,draft=draft) for entry,(_,draft) in zip(turns['runs'],order,strict=True)]
    cold=runs[0];prompt=cold['prompt_token_ids'];hits=runs[1]['prefix_hit_tokens']
    first,=[case['input_ids'] for case in quant_art.cases() if case['name']=='window']
    if not 0<hits<=prefix_length(first,prompt) or hits%256 or 200080 not in prompt[hits:]:
        raise ValueError('second turn did not continue a whole number of tiles before its image')
    for entry,run,(before,draft) in zip(turns['runs'],runs,order,strict=True):
        # A drafted turn cannot continue a snapshot without draft state.
        reused=0 if before is None or before=='plain' and draft else hits
        ends=[reused,reused,min(reused,draft_fmt.WINDOW-1)] if draft else None
        if run['prefix_hit_tokens']!=reused or entry['restored']!=ends or not equal_greedy(run,cold):
            raise ValueError(f'second turn drafted={draft} after {before} differs from an empty cache')
    if turns['wave_token_ids']!=cold['token_ids'] or turns['wave_prompt_token_ids']!=prompt:
        raise ValueError('second turn in a wave differs from its single request')
    return hits


def verify_prefix(document,prefix):
    fields={'case','cold','warm','fresh','foreign','foreign_fresh','cold_key','warm_key','fresh_key','foreign_key','foreign_fresh_key',
            'foreign_identity','foreign_max_hit_tokens','active_adapter_key','foreign_adapter_key','foreign_adapter_hit_tokens'}
    if set(prefix)!=fields:
        raise ValueError('missing exact raw prefix, foreign identity or fresh control witness')
    has_draft=document['draft'] is not None
    cold,warm,fresh,foreign,foreign_fresh=[verify_run(prefix[name],document,draft=has_draft) for name in ('cold','warm','fresh','foreign','foreign_fresh')]
    name='video' if document['request']['backend']=='mlx' else 'image'
    case,=[case for case in quant_art.cases() if case['name']==name]
    if prefix['case']!=name or any(run['prompt_token_ids']!=case['input_ids'] for run in (cold,warm,fresh)) or not equal_greedy(warm,fresh) or not equal_greedy(foreign,foreign_fresh):
        raise ValueError('native prefix warmed, fresh or changed request does not match exact ordered input/control')
    keys={label:prefix[label+'_key'] for label in ('cold','warm','fresh','foreign','foreign_fresh')}
    for key in keys.values():
        key_hash(key)
    if not keys['cold']==keys['warm']==keys['fresh'] or keys['foreign']!=keys['foreign_fresh']:
        raise ValueError('native actual cache keys changed across identical requests')
    if document['request']['backend']=='mlx':
        if (foreign['prompt_token_ids']!=case['input_ids'] or keys['cold']!=mlx_media_key(case,False) or keys['foreign']!=mlx_media_key(case,True)):
            raise ValueError('native media key does not reconstruct from independent RGB source and exact changed byte')
    else:
        if (foreign['prompt_token_ids']==case['input_ids'] or keys['cold']!=candle_lookup_key(case['input_ids'])
                or keys['foreign']!=candle_lookup_key(foreign['prompt_token_ids'])):
            raise ValueError('native pre-vision cache key does not match actual ordered rendered prefix')
    boundary=prefix_length(keys['cold'],keys['foreign'])
    active=prefix['active_adapter_key'];other=prefix['foreign_adapter_key']
    hits=warm['prefix_hit_tokens']
    # The key ends with the media delimiter, which no snapshot includes.
    warm_hits=hits==(len(keys['warm'])-1)//256*256 if tiled_snapshots(document) else 0<hits<=len(keys['warm'])
    if (prefix['foreign_identity']!=key_hash(keys['foreign']) or type(prefix['foreign_max_hit_tokens']) is not int or prefix['foreign_max_hit_tokens']!=boundary
            or keys['cold']==keys['foreign'] or not 0<=foreign['prefix_hit_tokens']<=boundary<foreign['prompt_tokens']
            or not warm_hits or any(run['prefix_hit_tokens']!=0 for run in (cold,fresh,foreign_fresh))
            or active!=document['request']['adapter_digest'] or other==active or not (other is None or isinstance(other,str) and other)
            or type(prefix['foreign_adapter_hit_tokens']) is not int or prefix['foreign_adapter_hit_tokens']!=0):
        raise ValueError('native cache reused unrelated source/media/adapter or supplied a false common prefix boundary')
    return warm['prefix_hit_tokens']


def verify_rollback(document,rollback,greedy,prefix_hits):
    if document['draft'] is None:
        if rollback is not None:
            raise ValueError('foreign rollback proof on no-draft run')
        return
    fields={'case','proposed','accepted','rejected','target_end','draft_end','draft_rows','cached_generated_ids','rejected_step',
            'restored_target_end','restored_draft_end','restored_draft_rows'}
    if not isinstance(rollback,dict) or set(rollback)!=fields:
        raise ValueError('missing actual pre/post committed native draft rollback evidence')
    matched=[entry['selected'] for entry in greedy if entry['case']==rollback['case']]
    if len(matched)!=1:
        raise ValueError('rollback must bind the actual rejected greedy run')
    run=matched[0];cached=rollback['cached_generated_ids'];end=rollback['target_end'];prompt=run['prompt_tokens']
    numeric=fields-{'case','cached_generated_ids','rejected_step'}
    if (any(type(rollback[k]) is not int or rollback[k]<0 for k in numeric) or not token_ids(cached)
            or rollback['proposed']!=run['proposed_tokens'] or rollback['accepted']!=run['accepted_tokens']
            or rollback['rejected']<=0 or rollback['proposed']-rollback['accepted']!=rollback['rejected']
            or end!=rollback['draft_end'] or end!=prompt+len(cached) or cached!=run['token_ids'][:len(cached)]
            or end not in (prompt+run['generated_tokens']-1,prompt+run['generated_tokens'])
            or rollback['draft_rows']!=min(end,draft_fmt.WINDOW-1)
            or rollback['restored_target_end']!=prefix_hits or rollback['restored_draft_end']!=prefix_hits
            or rollback['restored_draft_rows']!=min(prefix_hits,draft_fmt.WINDOW-1)):
        raise ValueError('native rollback final or restored cache positions do not equal actual committed token history')
    step=rollback['rejected_step'];fields={'target_before','draft_before','target_after','draft_after','proposed','accepted','committed_ids'}
    if not isinstance(step,dict) or set(step)!=fields or any(type(step[k]) is not int or step[k]<0 for k in fields-{'committed_ids'}):
        raise ValueError('missing actual rejected linear verification step')
    before=step['target_before'];after=step['target_after'];committed=step['committed_ids']
    if (before!=step['draft_before'] or after!=step['draft_after'] or not prompt<=before<after<=end
            or not 0<=step['accepted']<step['proposed']<=rollback['proposed'] or step['accepted']>rollback['accepted']
            or not token_ids(committed) or len(committed)!=1+step['accepted'] or after!=before+len(committed)
            or committed!=cached[before-prompt:after-prompt]):
        raise ValueError('native rejected step advanced target/draft by uncommitted proposal rows')


def processed(values,*,keep_ties):
    """The policy distribution of one raw row. MLX's device sampler cuts by weight: it keeps every
    token tied with the last one that top-k or top-p keeps. Candle's CUDA kernels and the host
    samplers cut by count and keep the tied tokens with the lowest ids (`keep_ties=False`)."""
    ordered=heapq.nlargest(SAMPLE_POLICY['top_k'],range(len(values)),key=lambda i:(values[i],-i))
    if keep_ties:
        kept=set(ordered)
        ordered+=[i for i,value in enumerate(values) if value==values[ordered[-1]] and i not in kept]
    weights=[math.exp(values[i]-values[ordered[0]]) for i in ordered]
    total=math.fsum(weights)
    # SamplingSupport stores the threshold as f32; the request serializes its
    # shortest round-trip spelling. Replay that precise stored threshold.
    top_p,=struct.unpack('<f',struct.pack('<f',SAMPLE_POLICY['top_p']))
    retained=[]
    cumulative=0.
    for index,weight in zip(ordered,weights,strict=True):
        if cumulative>=top_p*total and not (keep_ties and values[index]==values[retained[-1][0]]):
            break
        retained.append((index,weight))
        cumulative+=weight
    return {index:weight/cumulative for index,weight in retained}


def sampled_comparison(document,output,sampled):
    has_draft=document['draft'] is not None
    baseline=verify_run(sampled['baseline'],document,draft=False)
    selected=verify_run(sampled['selected'],document,draft=has_draft)
    ids=sampled['committed_token_ids'];prompt=sampled['prompt_token_ids']
    short,=[case for case in quant_art.cases() if case['name']=='short']
    if (sampled['policy']!=SAMPLE_POLICY or not token_ids(prompt) or not token_ids(ids) or type(sampled['rows']) is not int
            or prompt!=baseline['prompt_token_ids'] or prompt!=selected['prompt_token_ids'] or prompt!=short['input_ids']
            or ids!=selected['token_ids'] or sampled['rows']!=len(ids) or not 1<=len(ids)<=64
            or sampled['distribution_path'] not in (('actual_verify',) if has_draft else ('actual_ordinary','same_history_target_replay'))):
        raise ValueError('sampled native proof did not observe actual selected generation and exact conditioned prompt')
    rows=sampled['decision_rows'];baseline_rows=sampled['baseline_rows']
    if not isinstance(rows,list) or not isinstance(baseline_rows,list) or len(rows)!=len(ids) or len(baseline_rows)!=len(ids):
        raise ValueError('missing actual sampled decision row history and baseline replay rows')
    # The MLX proof refuses a row that its device sampler did not shape.
    keep_ties=document['request']['backend']=='mlx'
    worst=dict(js=0.,total_variation=0.,sampled_logprob_abs=0.,observed_logprob_abs=0.)
    actual_verify=0
    with (output/'sampled.baseline.f32le').open('rb') as plain,(output/'sampled.selected.f32le').open('rb') as accelerated:
        for i,(token,base,decision) in enumerate(zip(ids,baseline_rows,rows,strict=True)):
            p,q=(processed(quant_art.row(stream,draft_fmt.VOCAB),keep_ties=keep_ties) for stream in (plain,accelerated))
            if token not in p or token not in q:
                raise ValueError('actual sampled native token lies outside independently replayed target policy support')
            for entry,distribution,selected_row in ((base,p,False),(decision,q,True)):
                label=entry['source']
                if not selected_row:
                    valid_label=('ordinary_replay',)
                elif not has_draft:
                    valid_label=('ordinary','ordinary_replay')
                elif i==0:
                    valid_label=('initial_target','actual_verify')
                elif i==len(ids)-1 and len(ids)==64:
                    # A final one-token budget can use an actual ordinary target
                    # draw. No interior verifier row may be replaced by replay.
                    valid_label=('actual_verify','ordinary')
                else:
                    valid_label=('actual_verify',)
                if (set(entry)!={'position','history','token_id','processed_logprob','source'} or type(entry['position']) is not int
                        or entry['position']!=len(prompt)-1+i or not isinstance(entry['history'],list)
                        or any(type(token) is not int for token in entry['history']) or entry['history']!=ids[:i] or type(entry['token_id']) is not int or entry['token_id']!=token
                        or label not in valid_label or type(entry['processed_logprob']) not in (float,int) or not math.isfinite(entry['processed_logprob'])):
                    raise ValueError('actual sampled decision row identity, ordered history, position or verifier source differs')
                if selected_row and label=='actual_verify':
                    actual_verify+=1
                error=abs(entry['processed_logprob']-math.log(distribution[token]))
                worst['observed_logprob_abs']=max(worst['observed_logprob_abs'],error)
                if error>SAMPLE_LIMITS['observed_logprob_abs']:
                    raise ValueError('actual native processed token logprob differs from raw target policy')
            union=p.keys()|q.keys()
            tv=.5*math.fsum(abs(p.get(k,0.)-q.get(k,0.)) for k in union)
            js=.5*math.fsum(x*math.log(2*x/(p.get(k,0.)+q.get(k,0.))) for k in union for x in (p.get(k,0.),q.get(k,0.)) if x)
            error=abs(math.log(p[token])-math.log(q[token]))
            for key,value in (('js',js),('total_variation',tv),('sampled_logprob_abs',error)):
                worst[key]=max(worst[key],value)
                if value>SAMPLE_LIMITS[key]:
                    raise ValueError('sampled native target policy distribution exceeded frozen '+key)
    if has_draft and not actual_verify:
        raise ValueError('sampled draft proof contains no actual verifier decisions')
    return dict(errors=worst,limits=SAMPLE_LIMITS,distribution_path=sampled['distribution_path'],rows=len(ids),actual_verify_rows=actual_verify)


def verify_generation(document,output,generation):
    has_draft=document['draft'] is not None
    tiled=tiled_snapshots(document)
    if set(generation)!={'greedy','sampled','prefix','rollback','cancellation','fallback','speed'}|({'second_turn'} if tiled else set()):
        raise ValueError('incomplete native normal provider generation controls')
    records=generation['greedy']
    if [entry['case'] for entry in records]!=list(GREEDY_CASES):
        raise ValueError('native greedy evidence lacks exact text/media/tool/schema/long cases')
    frozen={case['name']:case for case in quant_art.cases()}
    target_forwards=0;actual_draft=0
    for entry in records:
        a=verify_run(entry['baseline'],document,draft=False)
        b=verify_run(entry['selected'],document,draft=has_draft)
        if not equal_greedy(a,b) or entry['case']!='tool' and b['prompt_token_ids']!=frozen[entry['case']]['input_ids']:
            raise ValueError('ordinary versus selected native greedy generation or ordered case input differs: '+entry['case'])
        if entry['case']=='long' and b['prompt_tokens']<16384:
            raise ValueError('native selected generation lacks long context')
        if entry['case']=='tool' and not b['tool_calls']:
            raise ValueError('native tool request produced no observed structured tool call')
        if entry['case']=='schema':
            value=json.loads(b['text'])
            if not isinstance(value,dict) or set(value)!={'value'} or not isinstance(value['value'],str):
                raise ValueError('native schema request did not produce constrained output')
        actual_draft+=b['accepted_tokens'];target_forwards+=b['target_forwards']
    if has_draft and actual_draft<=0:
        raise ValueError('no actual accepted native draft token across mandatory normal requests')
    sampled=sampled_comparison(document,output,generation['sampled'])
    prefix_hits=verify_prefix(document,generation['prefix'])
    if tiled:
        prefix_hits=verify_second_turn(document,generation['second_turn'])
    rollback=generation['rollback']
    verify_rollback(document,rollback,records,prefix_hits)
    cancel=generation['cancellation']
    if set(cancel)!={'status','done_events','recovered','recovered_fresh'} or cancel['status']!='cancelled' or type(cancel['done_events']) is not int or cancel['done_events'] not in (0,1):
        raise ValueError('missing actual typed native cancellation and fresh recovery control')
    recovered=verify_run(cancel['recovered'],document,draft=has_draft)
    recovered_fresh=verify_run(cancel['recovered_fresh'],document,draft=has_draft)
    if not equal_greedy(recovered,recovered_fresh) or recovered_fresh['prefix_hit_tokens']!=0:
        raise ValueError('native cancellation recovery differed from identical cold fresh execution')
    fallback=generation['fallback']
    if fallback['requested']!=('tree' if has_draft else 'block_draft') or fallback['actual'] not in ('linear','none','refused') or not isinstance(fallback['reason'],str) or not fallback['reason']:
        raise ValueError('missing intentional native unsupported-route fallback/refusal report')
    speed=generation['speed'];a=verify_run(speed['baseline'],document,draft=False);b=verify_run(speed['selected'],document,draft=has_draft)
    if not equal_greedy(a,b):
        raise ValueError('speed measurement compared different committed native outputs')
    p,q=(run['generated_tokens']*1e9/run['elapsed_ns'] for run in (a,b))
    return dict(greedy_cases=list(GREEDY_CASES),accepted_draft_tokens=actual_draft,target_forwards=target_forwards,
                sampled=sampled,prefix_hits=prefix_hits,rollback=rollback,speed=dict(baseline_tokens_per_second=p,selected_tokens_per_second=q,ratio=q/p,improved=q>p))


def verify_runtime(document,runtime,generation):
    request=document['request']
    short=generation['greedy'][0]['selected']
    long=generation['greedy'][-1]['selected']
    # Reuse native quant's common actual source, activation, KV, residency and
    # guarded memory observations. The summary derives from the raw runs below.
    common=dict(case='short',**{k:short[k] for k in ('token_ids','text','finish_reason','done_events','prompt_tokens','generated_tokens','target_forwards')},
                long_prompt_tokens=long['prompt_tokens'],long_generated_tokens=long['generated_tokens'],long_text=long['text'],long_finish_reason=long['finish_reason'])
    quant_native.verify_runtime(document,runtime,common)
    if request['policy'] in BF16_DRAFT_ROUTES:
        settled=runtime.get('settled_load_footprint_bytes')
        if type(settled) is not int or not 0 < settled <= BF16_DRAFT_SETTLED_MAX:
            raise ValueError('insufficient verified room after MLX BF16 draft load')
    verify_pair(document,runtime)


def verify_pair(document,runtime):
    request=document['request']
    expected=dict(draft_revision=document['draft']['revision'] if document['draft'] else None,
                  draft_sha256=document['draft']['sha256']['model.safetensors'] if document['draft'] else None,
                  draft_precision=request['draft_tier'],adapter_digest=request['adapter_digest'],adapter_origin=request['adapter_origin'],
                  adapter_base_revision=document['adapter']['base_revision'] if document['adapter'] else None)
    if any(runtime.get(k)!=v or k not in runtime for k,v in expected.items()):
        raise ValueError('native load observation does not bind exact selected draft and adapter identities')
    transfer='refused' if document['adapter'] and request['build'] in ('int4','nvfp4') else 'qualified' if document['adapter'] else None
    reason=runtime.get('adapter_transfer_refusal')
    if runtime.get('bf16_transfer')!=transfer or 'bf16_transfer' not in runtime or 'adapter_transfer_refusal' not in runtime or (
            (not isinstance(reason,str) or not reason) if transfer=='refused' else reason is not None):
        raise ValueError('missing actual exact-base / BF16-origin QAD transfer refusal')


def adapter_bound_failures(output,oracle,rows,receipt_sha):
    """Explain an already rejected comparison. Never use candidate rows to set limits."""
    receipt=oracle/'receipt.json'
    manifest=oracle/'manifest.json'
    if digest(receipt)!=receipt_sha or digest(manifest)!=quant_art.read_json(receipt)['manifest_sha256']:
        raise ValueError('adapter oracle changed before failure analysis')
    failures={}
    for case,record in zip(quant_art.cases(),quant_art.read_json(manifest)['cases'],strict=True):
        for key,(count,width) in quant_art.matrix_shapes(case).items():
            label=f'{case["name"]}.{key}'
            candidate=output/f'target.{label}.native.f32le'
            primary=oracle/f'{label}.primary.f32le'
            shadow=oracle/f'{label}.shadow.f32le'
            for path,expected in ((candidate,rows[candidate.name]['sha256']),
                                  (primary,record[key]['sha256']),(shadow,record[key]['shadow']['sha256'])):
                if (native.linked(path) or not path.is_file() or path.stat().st_size!=4*count*width
                        or digest(path)!=expected):
                    raise ValueError('matrix changed before failure analysis')
            # Same primary/shadow reduction as adapter_art.matrix_record. No
            # need to evaluate token rankings or cross-model fidelity again.
            limits,_,_,_=quant_art.analyze_matrix(primary,shadow,[count,width])
            with primary.open('rb') as reference,candidate.open('rb') as observed:
                for index in range(count):
                    values,_,_=quant_art.distances(quant_art.row(reference,width),quant_art.row(observed,width))
                    for name,value in zip(quant_art.METRICS,values,strict=True):
                        if value>limits[name]:
                            metric=failures.setdefault(label,{}).setdefault(name,dict(
                                first_row=index,first_observed=value,limit=limits[name],worst_row=index,worst_observed=value))
                            if value>metric['worst_observed']:
                                metric.update(worst_row=index,worst_observed=value)
    if not failures or len(json.dumps(failures,allow_nan=False,indent=2))>64*1024:
        raise ValueError('missing or oversized adapter numerical diagnostic')
    return failures


def adapter_witness_failure(output,oracle,rows,receipt_sha,target,plane,error):
    """Replay a rejected, single-row independent witness without publishing operands."""
    shape=adapter_fmt.witness_shapes()[target][plane]
    key='selector_hidden' if plane=='residual' else 'layer0_residual'
    prefix=f'native DFlash2 {key} exceeds frozen numerical acceptance: '
    text=str(error)
    if shape[0]!=1 or not text.startswith(prefix) or len(text)>512:
        raise ValueError('not a bounded independent adapter witness rejection')
    receipt=oracle/'receipt.json'
    manifest=oracle/'manifest.json'
    if digest(receipt)!=receipt_sha or digest(manifest)!=quant_art.read_json(receipt)['manifest_sha256']:
        raise ValueError('adapter oracle changed before witness failure analysis')
    name=adapter_art.witness_file(target,plane)
    record=quant_art.read_json(manifest)['witnesses'][target]['planes'][plane]
    observed=rows[name]
    reference,candidate=oracle/name,output/name
    if record['file']!=name or record['shape']!=shape or observed['shape']!=shape:
        raise ValueError('adapter witness identity changed before failure analysis')
    for path,expected in ((reference,record['sha256']),(candidate,observed['sha256'])):
        if (native.linked(path) or not path.is_file() or path.stat().st_nlink!=1
                or path.stat().st_size!=4*math.prod(shape) or digest(path)!=expected):
            raise ValueError('adapter witness bytes changed before failure analysis')
    # Preserve the independent comparator and its frozen decision. Its bounded
    # error exposes the three scalar metrics, which are exact for this single row.
    try:
        draft_art.compare_native_matrix(reference,candidate,shape,key)
    except ValueError as replay:
        if str(replay)!=text:
            raise ValueError('adapter witness rejection changed during replay') from replay
    else:
        raise ValueError('adapter witness rejection disappeared during replay')
    if digest(reference)!=record['sha256'] or digest(candidate)!=observed['sha256']:
        raise ValueError('adapter witness bytes changed during failure analysis')
    values=ast.literal_eval(text[len(prefix):])
    limits=draft_fmt.limits_for(key)
    if not isinstance(values,dict) or set(values)!=set(limits):
        raise ValueError('wrong adapter witness diagnostic metric names')
    metrics={}
    for metric,limit in limits.items():
        value=values[metric]
        if type(value) not in (int,float) or not math.isfinite(value) or value<0 or not math.isfinite(value/limit):
            raise ValueError('invalid adapter witness diagnostic metric')
        metrics[metric]=dict(observed=value,limit=limit,ratio=value/limit)
    if not any(entry['ratio']>1 for entry in metrics.values()):
        raise ValueError('adapter witness diagnosis lacks a rejected metric')
    return dict(target=target,plane=plane,row=0,shape=shape,metrics=metrics,
                reference_receipt_sha256=receipt_sha,reference_sha256=record['sha256'],native_sha256=observed['sha256'])


def limit_misses(document,output,roots,limits):
    """Every target, draft and adapter witness row beyond its limit."""
    request=document['request'];adapted=document['adapter'] is not None
    names,q8=('primary','shadow'),None
    if adapted:
        sealed=roots['adapter_reference']
        if roots['adapted_bf16_reference'] is not None:
            q8=(roots['adapted_bf16_reference'],'primary',True)
    elif request['build']=='bf16':
        sealed,names=roots['bf16_reference'],('bf16','fp32')
    else:
        sealed=roots['base_reference']
        if request['build'].endswith('_q8'):
            q8=(roots['bf16_reference'],'bf16',False)
    table=misses.forward(output,'target.',sealed,names,limits,taps=adapted or request['build']!='bf16',q8=q8)
    if adapted:
        for target,planes in adapter_fmt.witness_shapes().items():
            for plane,shape in planes.items():
                name=adapter_art.witness_file(target,plane)
                table+=misses.fixed(target,'witness.'+plane,sealed/name,output/name,shape,
                                    'selector_hidden' if plane=='residual' else 'layer0_residual')
    if document['draft'] is not None:
        table+=misses.draft_rows(roots['draft_reference'],output)
    return table


def verify_child(kind,document,output,roots,bindings,plan_sha,packet,*,draft_snapshot=None,diagnostics=None,limits=None,v3=None):
    pass_rules.require_bound(document['request'],v3)
    if document['request']['policy']==softmax.ADAPTER:
        raise ValueError('softmax diagnostics cannot qualify an adapter')
    if document['request']['policy']==image.POLICY:
        raise ValueError('image diagnostics cannot qualify an adapter')
    kernel_probe.refuse(document)
    if parity.active(document):
        raise ValueError('CUDA draft parity diagnostics cannot qualify a native proof')
    if components.FIELD in document:
        raise ValueError('NVFP4 draft component diagnostics cannot qualify a native proof')
    if draft_body.FIELD in document:
        raise ValueError('NVFP4 draft body diagnostics cannot qualify a native proof')
    if w8_adapter.FIELD in document or document.get('request',{}).get('policy')==w8_adapter.POLICY:
        raise ValueError('W8A16 PEFT diagnostic cannot qualify a native proof')
    lora_layers.refuse(document)
    if draft_same.FIELD in document:
        raise ValueError('NVFP4 draft same-input diagnostics cannot qualify a native proof')
    if mlx_parity.FIELD in document:
        raise ValueError('MLX Q8 parity diagnostics cannot qualify a native proof')
    value=quant_art.read_json(output/'native.json')
    expected=dict(schema=selection(kind)+'-child-v1',request=document['request'],source=document['source'],model=document['model'],
                  proof=document['proof'],plan_sha256=plan_sha,bindings=bindings)
    if (set(value)!=set(expected)|{'inputs','rows','runtime','generation'} or any(value.get(k)!=v for k,v in expected.items())
            or value['inputs']!=expected_inputs()):
        raise ValueError('native body receipt lacks exact selected source, input IDs, positions, media or reference seals')
    inventory=matrix_inventory(document,value['generation']['sampled']['rows'])
    if set(value['rows'])!=set(inventory) or {path.name for path in output.iterdir()}!=set(inventory)|{'native.json'}:
        raise ValueError('incomplete native raw target/draft/adapter matrix inventory')
    for name,shape in inventory.items():
        path=output/name
        if (native.linked(path) or not path.is_file() or path.stat().st_nlink!=1
                or value['rows'][name]!=dict(shape=shape,sha256=digest(path))
                or any(type(dim) is not int for dim in value['rows'][name]['shape'])):
            raise ValueError('wrong native raw witness path, shape or byte digest: '+name)
        if name.endswith(('.f32le','.i32le')) and path.stat().st_size!=4*math.prod(shape):
            raise ValueError('wrong native raw matrix payload extent: '+name)
        if name.endswith('.json') and path.stat().st_size>64*1024:
            raise ValueError('unbounded native selector axis witness')
    verify_runtime(document,value['runtime'],value['generation'])
    decided=pass_rules.mode(document['request'])
    if decided=='record':
        record_codebooks(document,output,roots,bindings,packet,draft_snapshot,v3)
        raise pass_rules.Recorded()
    graded=None
    try:
        if decided=='grade':
            # Grade first, so that a refusal anywhere still publishes every score (section 10.1 of pass_rules_v3.md).
            graded=grade_pass_rules(document,output,roots,bindings,packet,draft_snapshot,v3)
            if diagnostics is not None:
                diagnostics['pass_rules']=graded
            pass_rules.report(graded,None if diagnostics is None else document)
        generation=verify_generation(document,output,value['generation'])
        try:
            target=target_comparison(document,output,roots,diagnostics=diagnostics,rows=value['rows'],bindings=bindings,limits=limits,graded=graded)
        except ValueError as error:
            if (diagnostics is not None and document['adapter'] is not None
                    and str(error)=='native adapted numerical row exceeds independent bound'):
                try:
                    failures=adapter_bound_failures(output,roots['adapter_reference'],value['rows'],
                                                    bindings['adapter_reference_receipt_sha256'])
                    diagnostics['adapter_bound_failures']=failures
                    first=next(iter(failures))
                    error.add_note(f'{len(failures)} failed matrices. First {first} {json.dumps(failures[first],allow_nan=False)}')
                except Exception as diagnostic_error:
                    # A secondary diagnostic failure must never mask the original refusal.
                    error.add_note('Adapter numerical diagnostic unavailable: '+type(diagnostic_error).__name__)
            raise
        if graded is None:
            draft=compare_draft(document,output,roots,bindings,packet,draft_snapshot)
        else:
            pass_rules.require_accepted(graded)
            draft=[graded['draft']['status']] if 'draft' in graded else None
    except ValueError as error:
        misses.explain(error,lambda:limit_misses(document,output,roots,limits))
        raise
    return dict(runtime=value['runtime'],generation=generation,target=target,draft=draft,**({} if graded is None else dict(pass_rules=graded)))


def verify_loaded(document,assessment,paths,*,tiny=None,generated=None):
    path_type=PureWindowsPath if document['request']['backend']=='candle-cuda' else PurePosixPath
    if set(paths)!={'model','draft','adapter'} or not all(path is None or isinstance(path,str) and path_type(path).is_absolute() for path in paths.values()) or paths['model'] is None:
        raise ValueError('native proof reader paths must be the exact absolute component locations')
    model=path_type(paths['model'])
    expected={model/name for name in document['staged_model']['sha256'] if name.endswith('.safetensors')}
    if tiny is not None:
        if document['request']['policy']!=image.POLICY:
            raise ValueError('unexpected tiny reader on native qualification')
        expected.add(tiny/'model.safetensors')
    if generated is not None:
        expected.add(path_type(generated)/'adapter_model.safetensors')
    for component,name in [('draft','model.safetensors'),('adapter','adapter_model.safetensors')]:
        if document[component] is not None:
            if not isinstance(paths[component],str):
                raise ValueError('missing actual component reader path')
            expected.add(path_type(paths[component])/name)
        elif paths[component] is not None:
            raise ValueError('foreign native component source path')
    def used(role):
        found=set()
        for receipt in assessment['actual_inputs']:
            if receipt['role']!=role:
                continue
            for item in receipt['items']:
                packet=item['absolute_lexical_path']
                if bytes.fromhex(packet['os_encoded_hex']).decode('utf-8')!=packet['display']:
                    raise ValueError('native input reader path encoding differs')
                found.add(path_type(packet['display']))
        return found
    if used('model-weights')!=expected or used('tokenizer')!={model/'tokenizer.json'} or model/'config.json' not in used('artifact-input'):
        raise ValueError('actual native readers did not open exactly the selected target, draft and adapter source weights/tokenizer/config')


def verify_source_bytes(document,paths):
    hub=runner_hub_cache({}).resolve()
    quant_ctrl.verify_source_bytes(Path(paths['model']),document['staged_model'],hub)
    if document['draft'] is not None:
        quant_ctrl.verify_source_bytes(Path(paths['draft']),document['draft'],hub)
        draft_fmt.check_draft_headers(Path(paths['draft']),document['draft'])
    if document['adapter'] is not None:
        expected=adapter_fmt.binding(document['request']['build'],document['adapter']['origin'],document['adapter']['adapter_digest'],
                                     quant_art.read_json(ROOT/quant_ctrl.MODEL_FILES))
        if expected!=document['adapter'] or Path(paths['adapter'])!=adapter_fmt.DATA/'peft'/expected['origin']:
            raise ValueError('exact adapter fixture bytes or origin changed')


def acceptance(kind,document,result,run,attempt,execution):
    request=document['request']; model=document['model']; draft=document['draft']; adapter=document['adapter']
    # These are derived only after raw matrices, actual producer/reader observations,
    # generation controls, post-execution source identity and resource receipts pass.
    # A completed run of the layer-checked mode is not accepted alone. It names the check that decides.
    replaced=dict(whole_model_limits=whole_model(request)) if layer_checked(request) else {}
    value=dict(schema=f'glimmer-{kind}-receipt-v1',accepted=not replaced,**replaced,source_sha=document['source']['revision'],
               run_id=run,run_attempt=attempt,backend=request['backend'],build=request['build'],mode=request['mode'],
               adapter_digest=request['adapter_digest'],base_revision=model['revision'],base_config_sha256=model['sha256']['config.json'],
               draft_revision=draft['revision'] if draft else None,device=execution['actual_devices'][0],
               body_completed=execution['body_completed']==1,target_parity=not replaced,cache_isolation=True)
    if step_checked(request):
        # Only the release check can show target parity, with an accepted step receipt beside this one.
        value.update(quant_native.acceptance(request),target_parity=False)
    if draft is not None:
        value.update(draft_parity=result['draft'] is not None,rollback=result['generation']['rollback'] is not None)
    if adapter is not None:
        value.update(exact_base_reference=True,peft_parity=True,bf16_transfer=result['target']['bf16_transfer'],
                     transfer_parity=result['target']['transfer_parity'])
    if adapted_q8.selected(request):
        target=result['target']
        fidelity=target.get('adapter_decisions',{}).get('adapted_bf16_fidelity',{})
        reference_parity=target.get('reference_parity')
        if reference_parity is None:
            reference_parity=fidelity.get('reference_parity',{}).get('passed',True)
        native_fidelity=target.get('native_fidelity')
        if native_fidelity is None:
            native_fidelity=fidelity.get('native_fidelity',{}).get('passed')
        if native_fidelity is None:
            native_fidelity=bool(target.get('transfer_parity'))
        fidelity_status=target.get('fidelity_status') or (
            adapted_q8.NATIVE_FIDELITY if native_fidelity else adapted_q8.REFERENCE_PARITY_ONLY
        )
        value.update(q8_drift_limit=adapted_q8.LIMITED,reference_parity=bool(reference_parity),
                     native_fidelity=bool(native_fidelity),fidelity_status=fidelity_status)
    return value


def expected_names(document,child):
    inventory=matrix_inventory(document,child['generation']['sampled']['rows'])
    return BASE_OUTPUTS|{'rows/'+name for name in inventory}|({'selector-codebooks.json'} if document['draft'] else set())


def proof_files(out):
    files={}
    size=0
    for path in out.rglob('*'):
        if native.linked(path) or (path.is_dir() and path!=out/'rows') or (not path.is_dir() and (not path.is_file() or path.stat().st_nlink!=1)):
            raise ValueError('unsafe native archive member')
        if path.is_file():
            size+=path.stat().st_size
            if size>MAX_ARCHIVE:
                raise ValueError('native raw proof exceeds bounded artifact extent')
            if path!=out/'receipt.json':
                files[path.relative_to(out).as_posix()]=digest(path)
    return files


def cuda_environment(env):
    """Production defaults for a Candle test: no inherited switch may choose another kernel, device or path."""
    for key in [key for key in env if key.startswith('CANDLE_LLM_')]:
        env.pop(key)
    env.update(RUSTC_WRAPPER='',CANDLE_LLM_CUDA_STREAM='own')


def execute(kind,document):
    request,proof,policy=document['request'],document['proof'],document['policy']
    backend,source=request['backend'],request['source_sha']
    require_caller(kind,os.environ,request,source)
    run,attempt=require_checkout(kind,document,os.environ)
    if os.environ.get('GLIMMER_NATIVE_PLAN_SHA256')!=hashlib.sha256(canonical(document)).hexdigest() or plan(kind,request,source)!=document:
        raise ValueError('native Glimmer execution plan differs from hosted metadata')
    root=Path(os.environ['RUNNER_TEMP'])
    prefix=selection(kind)
    work=native.owned_output(root/f'{prefix}-work-{run}-{attempt}',root)
    out=native.owned_output(root/f'{prefix}-{run}-{attempt}',root)
    image_only=request['policy']==image.POLICY
    body_only=draft_body.FIELD in document
    window_only=w8_adapter.FIELD in document
    same_only=draft_same.FIELD in document or window_only
    q8_only=mlx_parity.FIELD in document
    layers_only=lora_layers.FIELD in document
    child=(work if image_only or body_only or same_only or q8_only or layers_only else out)/'rows';child.mkdir()
    diagnostic=root/f'{prefix}-diagnostic-{run}-{attempt}'/'unaccepted.json'
    diagnostics={'same_input_scratch_retained':True} if same_only else {}
    executable_sha=build_inputs=None
    try:
        prior=parity.check_prior(request) if parity.active(document) else None
        previous=components.authenticate_prior(request) if components.FIELD in document else None
        if body_only:
            draft_body.authenticate_prior()
        w8_prior=w8_adapter.authenticate_prior() if window_only else None
        same_prior=draft_same.authenticate_prior(request) if same_only and not window_only else None
        q8_prior=mlx_parity.authenticate_prior(document) if q8_only else None
        q8_previous=None
        if q8_only and 'geometry' in document[mlx_parity.FIELD]:
            q8_previous=mlx_parity.geometry.authenticate(document,q8_prior)
        roots,bindings=get_references(document,work,source)
        limits=fetch_limits(document,work,roots,bindings,source)
        v3=pass_rules.fetch_limits(request,work/'pass-rules',source)
        for name,item in (v3 or {}).items():
            pass_rules.check_coverage(name,item,roots[name+'_reference'])
        model=snapshots.stage(document['staged_model'])
        draft=quant_ctrl.stage(document['draft']) if document['draft'] else None
        adapter=adapter_fmt.DATA/'peft'/document['adapter']['origin'] if document['adapter'] else None
        paths=dict(model=str(model),draft=str(draft) if draft else None,adapter=str(adapter) if adapter else None)
        verify_source_bytes(document,paths)
        plan_path=out/'plan.json';plan_path.write_bytes(canonical(document));plan_sha=digest(plan_path)
        env=offline_environment()
        if q8_previous is not None and ('MLX_METAL_GPU_ARCH' in env or 'MLX_METAL_NO_NAX' in env):
            raise ValueError('unsupported Metal architecture override for Q8 geometry diagnostic')
        build.prepare(request,env)
        toolchain=native.verified_toolchain(env,root=ROOT)
        preparation=native.prepare_build(proof,env)
        app_build.require_prepared(proof,preparation)
        env.pop('MODEL_INFERENCE_CASE_FQN',None)
        env.pop('SCENEWORKS_METAL_EXECUTION_LOCK_FD',None)
        for key in list(env):
            if key.startswith('GLIMMER_NATIVE_'):
                env.pop(key)
        if backend=='candle-cuda':
            cuda_environment(env)
        metadata_policy=metadata_policy_payload(policy)
        write(work/'metadata-policy.json',metadata_policy)
        quant_native.prepare_event_streams(work)
        discovery_argv=native.command(proof,True)
        discovery=asdict(run_guarded(discovery_argv,cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=''),policy=load_policy(work/'metadata-policy.json'),
                         stdout_path=out/'discovery.stdout.log',stderr_path=out/'discovery.stderr.log',event_path=work/'discovery.events.jsonl',
                         require_gpu_sample=False,reap_metadata_descendants=backend=='candle-cuda'))
        quant_native.verify_process(discovery,metadata_policy)
        compiled=native.verify_discovery(proof,(out/'discovery.stdout.log').read_text(encoding='utf-8'))
        if not set(proof['cargo_features'])<=set(compiled['features']):
            raise ValueError('compiled native proof lacks exact Cargo features')
        executable=Path(compiled['executable']);slot=Path(env['CARGO_TARGET_DIR']).resolve(strict=True)
        if not executable.is_absolute() or not executable.is_file() or not executable.resolve(strict=True).is_relative_to(slot):
            raise ValueError('native executable outside selected dev-host build slot')
        executable_sha=digest(executable)
        build_inputs=build.record(request,discovery_argv,toolchain,(out/'discovery.stdout.log').read_text(encoding='utf-8'),ROOT,env)
        env.update(MODEL_INFERENCE_CASE_FQN=proof['fqn'],GLIMMER_NATIVE_PLAN=str(plan_path),GLIMMER_NATIVE_MODEL=str(model),
                   GLIMMER_NATIVE_OUTPUT=str(child),GLIMMER_NATIVE_PLAN_SHA256=plan_sha,GLIMMER_NATIVE_BINDINGS=canonical(bindings).decode().strip(),
                   GLIMMER_NATIVE_REFERENCE=str(roots[kind+'_reference']))
        for key,path in roots.items():
            if path is not None:
                env['GLIMMER_NATIVE_'+key.upper()]=str(path)
        for key,path in paths.items():
            if key!='model' and path is not None:
                env['GLIMMER_NATIVE_'+key.upper()]=path
        env.update(pass_rules.native_environment(request,v3))
        env.update(app_build.older_environment(app_build.requested(request)))
        generated=lora_layers.prepare(document,work,env)
        write(work/'policy.json',policy)
        argv=[compiled['executable'],proof['fqn'],'--exact','--ignored','--nocapture','--test-threads=1']
        supervision=guarded(argv,backend,load_policy(work/'policy.json'),work,env,label='body')
        quant_native.verify_supervision(document,supervision,argv)
        if same_only:
            diagnostics['same_input_scratch_retained']=False
        quant_native.copy_native_logs(work,out,policy)
        text=(out/'body.stdout.log').read_text(encoding='utf-8')+'\n'+(out/'body.stderr.log').read_text(encoding='utf-8')
        execution=native.verify_execution(proof,text)
        app_build.verify(proof,preparation,text,app_build.requested(request))
        inputs=assess_inputs(proof,text)
        verify_loaded(document,inputs,paths,tiny=roots['bf16_reference']/'tiny' if image_only else None,generated=generated)
        verify_source_bytes(document,paths)
        if reference_binding(document,roots)!=bindings or plan(kind,request,source)!=document or digest(executable)!=executable_sha:
            raise ValueError('native source, compiled test or paired reference changed during execution')
        if kernel_probe.active(document):
            kernel_probe.seal(out,document,run,attempt,bindings=bindings,plan_sha=plan_sha,paths=paths,compiled=compiled,
                              executable_sha256=executable_sha,toolchain=toolchain,build_preparation=preparation,
                              discovery=discovery,discovery_argv=discovery_argv,supervision=supervision,body_argv=argv,
                              execution=execution,input_assessment=inputs)
            return
        if prior is not None:
            parity.seal(out,document,roots,run,attempt,prior=prior,bindings=bindings,plan_sha=plan_sha,paths=paths,
                        compiled=compiled,executable_sha256=executable_sha,toolchain=toolchain,build_preparation=preparation,
                        discovery=discovery,discovery_argv=discovery_argv,supervision=supervision,body_argv=argv,
                        execution=execution,input_assessment=inputs)
            return
        if previous is not None:
            components.seal(out,document,roots,run,attempt,previous=previous,bindings=bindings,plan_sha=plan_sha,paths=paths,
                            compiled=compiled,executable_sha256=executable_sha,toolchain=toolchain,build_preparation=preparation,
                            discovery=discovery,discovery_argv=discovery_argv,supervision=supervision,body_argv=argv,
                            execution=execution,input_assessment=inputs)
            return
        if q8_only:
            mlx_parity.seal(out,child,document,run,attempt,prefixes=q8_prior,previous=q8_previous,bindings=bindings,plan_sha=plan_sha,paths=paths,
                            compiled=compiled,executable_sha256=executable_sha,toolchain=toolchain,discovery=discovery,
                            discovery_argv=discovery_argv,supervision=supervision,body_argv=argv,
                            execution=execution,input_assessment=inputs)
            shutil.rmtree(child)
            return
        if layers_only:
            lora_layers.seal(out,work,child,document,run,attempt,generated=generated,bindings=bindings,plan_sha=plan_sha,paths=paths,
                             compiled=compiled,executable_sha256=executable_sha,toolchain=toolchain,build_preparation=preparation,
                             discovery=discovery,discovery_argv=discovery_argv,supervision=supervision,body_argv=argv,
                             execution=execution,input_assessment=inputs)
            shutil.rmtree(child)
            return
        if window_only:
            w8_adapter.seal(out,work,child,document,roots,run,attempt,prior=w8_prior,bindings=bindings,plan_sha=plan_sha,paths=paths,
                            diagnostics=diagnostics,compiled=compiled,executable_sha256=executable_sha,toolchain=toolchain,
                            discovery=discovery,discovery_argv=discovery_argv,supervision=supervision,body_argv=argv,
                            execution=execution,input_assessment=inputs)
            shutil.rmtree(child)
            return
        if same_prior is not None:
            draft_same.seal(out,work,child,document,roots,run,attempt,bindings=bindings,plan_sha=plan_sha,paths=paths,prior=same_prior,
                            diagnostics=diagnostics,compiled=compiled,executable_sha256=executable_sha,toolchain=toolchain,
                            build_preparation=preparation,discovery=discovery,discovery_argv=discovery_argv,
                            supervision=supervision,body_argv=argv,execution=execution,input_assessment=inputs)
            return
        if body_only:
            draft_body.seal(out,child,document,roots,run,attempt,bindings=bindings,plan_sha=plan_sha,draft_snapshot=draft,
                            paths=paths,compiled=compiled,executable_sha256=executable_sha,toolchain=toolchain,
                            build_preparation=preparation,discovery=discovery,discovery_argv=discovery_argv,
                            supervision=supervision,body_argv=argv,execution=execution,input_assessment=inputs)
            shutil.rmtree(child)
            return
        if request['policy']==softmax.ADAPTER:
            softmax.seal(out, document, run, attempt, bindings=bindings, paths=paths,
                         compiled=compiled, executable_sha256=executable_sha, toolchain=toolchain,
                         discovery=discovery, discovery_argv=discovery_argv, supervision=supervision,
                         body_argv=argv, execution=execution, input_assessment=inputs)
            return
        if image_only:
            observed=quant_art.read_json(child/'runtime.json')
            quant_native.verify_identity(document,observed)
            verify_pair(document,observed)
            comparison=image.compare(document,roots,child)
            if reference_binding(document,roots)!=bindings or digest(plan_path)!=plan_sha:
                raise ValueError('image diagnostic inputs changed')
            write(out/'diagnostic.json',dict(schema=image.SCHEMA,accepted=False,source=document['source'],request=request,
                  proof=proof,run_id=run,run_attempt=attempt,plan_sha256=plan_sha,bindings=bindings,compiled=compiled,
                  executable_sha256=executable_sha,body_argv=argv,supervision=supervision,discovery=discovery,
                  runtime=observed,execution=execution,input_assessment=inputs,paths=paths,comparison=comparison))
            shutil.rmtree(child)
            print(json.dumps(dict(accepted=False,diagnostic=image.SCHEMA,source=source,run_id=run)))
            return
        result=verify_child(kind,document,child,roots,bindings,plan_sha,out/'selector-codebooks.json',draft_snapshot=draft,diagnostics=diagnostics,limits=limits,v3=v3)
        named={} if limits is None else dict(limits_receipt_sha256=limits['receipt_sha256'])
        files=proof_files(out)
        receipt=dict(**acceptance(kind,document,result,run,attempt,execution),source=document['source'],request=request,proof=proof,model=document['model'],
                     staged_model=document['staged_model'],draft=document['draft'],adapter=document['adapter'],policy=policy,plan_sha256=plan_sha,
                     bindings=bindings,compiled=compiled,executable_sha256=executable_sha,toolchain=toolchain,build_preparation=preparation,
                     paths=paths,discovery=discovery,discovery_argv=discovery_argv,body_argv=argv,supervision=supervision,execution=execution,
                     input_assessment=inputs,result=result,files=files,**named)
        write(out/'receipt.json',receipt)
        verify_directory(kind,out,document,roots,run,attempt,limits,v3)
        print(json.dumps(dict(accepted=receipt['accepted'],source=source,profile=prefix,run_id=run,run_attempt=attempt,backend=backend,build=request['build'],mode=request['mode'])))
    except Exception as error:
        (out/'receipt.json').unlink(missing_ok=True)
        if same_only and not diagnostics['same_input_scratch_retained'] and child.exists():
            try:
                shutil.rmtree(child)
            except OSError:
                diagnostics['same_input_scratch_retained']=True
                error.add_note('Owned same-input scratch cleanup failed')
        if same_only and diagnostics['same_input_scratch_retained']:
            error.add_note('Owned same-input scratch retained: native or teacher release/cleanup not verified')
        diagnostic.parent.mkdir(parents=True,exist_ok=True)
        if isinstance(error,SupervisionError):
            write_unaccepted_record(diagnostic,kind=prefix,coordinate=f'{source}/{run}/{attempt}',error=error)
            if same_only:
                try:
                    write(diagnostic.parent/'same-input-scratch-retention.json',dict(accepted=False,source_sha=source,run_id=run,run_attempt=attempt,
                          retained=diagnostics['same_input_scratch_retained'],raw_bytes_cap=w8_adapter.RAW_BYTES if window_only else draft_same.RAW_BYTES))
                except OSError:
                    error.add_note('Unable to record same-input scratch retention metadata')
        else:
            write(diagnostic,dict(accepted=False,kind=prefix,source_sha=source,run_id=run,run_attempt=attempt,failure=type(error).__name__,**diagnostics))
        if not q8_only and not window_only:
            quant_native.copy_diagnostics(work,out,diagnostic.parent,policy)
        packet=out/'selector-codebooks.json'
        misses.retain(error,diagnostic.parent,child,document,run,attempt,executable_sha256=executable_sha,
                      packet=packet if packet.exists() else None,build_inputs=build_inputs)
        raise


def replay_execution(out,document,receipt):
    proof=document['proof']
    compiled=native.verify_discovery(proof,(out/'discovery.stdout.log').read_text(encoding='utf-8'))
    argv=[compiled['executable'],proof['fqn'],'--exact','--ignored','--nocapture','--test-threads=1']
    if (compiled!=receipt['compiled'] or not set(proof['cargo_features'])<=set(compiled['features']) or receipt['discovery_argv']!=native.command(proof,True)
            or receipt['body_argv']!=argv or not re.fullmatch('[0-9a-f]{64}',receipt['executable_sha256'])
            or receipt['toolchain']['declaration_sha256']!=document['native_files']['rust-toolchain.toml']):
        raise ValueError('native proof did not run exact compiled test/source/feature set')
    quant_native.verify_event_streams(out,document['policy'])
    quant_native.verify_process(receipt['discovery'],metadata_policy_payload(document['policy']))
    quant_native.verify_supervision(document,receipt['supervision'],argv)
    text=(out/'body.stdout.log').read_text(encoding='utf-8')+'\n'+(out/'body.stderr.log').read_text(encoding='utf-8')
    execution=native.verify_execution(proof,text)
    app_build.verify(proof,receipt['build_preparation'],text,app_build.requested(document['request']))
    inputs=assess_inputs(proof,text)
    if receipt['execution']!=execution or receipt['input_assessment']!=inputs:
        raise ValueError('replayed native actual body/device/readers differ')
    return compiled,argv,execution,inputs


def verify_directory(kind,out,document,roots,run,attempt,limits=None,v3=None):
    variants.require_bound(document['request'],limits)
    kernel_probe.refuse(document)
    if parity.active(document):
        raise ValueError('CUDA draft parity diagnostics cannot qualify a native proof')
    if components.FIELD in document:
        raise ValueError('NVFP4 draft component diagnostics cannot qualify a native proof')
    if draft_body.FIELD in document:
        raise ValueError('NVFP4 draft body diagnostics cannot qualify a native proof')
    if w8_adapter.FIELD in document or document.get('request',{}).get('policy')==w8_adapter.POLICY:
        raise ValueError('W8A16 PEFT diagnostic cannot qualify a native proof')
    lora_layers.refuse(document)
    if draft_same.FIELD in document:
        raise ValueError('NVFP4 draft same-input diagnostics cannot qualify a native proof')
    if mlx_parity.FIELD in document:
        raise ValueError('MLX Q8 parity diagnostics cannot qualify a native proof')
    receipt=quant_art.read_json(out/'receipt.json')
    files=proof_files(out)
    names=expected_names(document,quant_art.read_json(out/'rows/native.json'))
    if set(files)!=names or files!=receipt['files'] or (out/'plan.json').read_bytes()!=canonical(document) or files['plan.json']!=receipt['plan_sha256']:
        raise ValueError('native artifact raw inventory, plan or bytes differ')
    proof=document['proof']
    compiled,argv,execution,inputs=replay_execution(out,document,receipt)
    verify_loaded(document,inputs,receipt['paths'])
    bindings=reference_binding(document,roots)
    if receipt['bindings']!=bindings:
        raise ValueError('replayed independent oracle receipt binding differs')
    result=verify_child(kind,document,out/'rows',roots,bindings,receipt['plan_sha256'],out/'selector-codebooks.json',limits=limits,v3=v3)
    pass_rules.recheck(v3)
    if not quant_art.equivalent(receipt['result'],result):
        raise ValueError('replayed native numerical and generation controls differ')
    summary=acceptance(kind,document,result,run,attempt,execution)
    expected=dict(**summary,source=document['source'],request=document['request'],proof=proof,model=document['model'],
                  staged_model=document['staged_model'],draft=document['draft'],adapter=document['adapter'],policy=document['policy'],
                  plan_sha256=files['plan.json'],bindings=bindings,compiled=compiled,body_argv=argv,execution=execution,input_assessment=inputs,
                  result=receipt['result'],files=files)
    if limits is not None:
        variants.recheck(limits)
        expected['limits_receipt_sha256']=limits['receipt_sha256']
    remaining={'executable_sha256','toolchain','build_preparation','paths','discovery','discovery_argv','supervision'}
    if set(receipt)!=set(expected)|remaining or any(receipt[k]!=v for k,v in expected.items()):
        raise ValueError('native qualification summary did not derive from replayed evidence')
    return receipt


def archive_bytes(aid, *, limit=MAX_ARCHIVE):
    # Native matrices can exceed the smaller independent reference transfer limit.
    # Use the same token handling as the reference artifact API and bounded read.
    import urllib.request
    if type(limit) is not int or not 1<=limit<=MAX_ARCHIVE:
        raise ValueError('invalid bounded native artifact transfer limit')
    request=urllib.request.Request(f'https://api.github.com/repos/SceneWorks/inference/actions/artifacts/{aid}/zip')
    request.add_unredirected_header('Authorization','Bearer '+os.environ['GH_TOKEN'])
    with urllib.request.urlopen(request,timeout=180) as response:
        data=response.read(limit+1)
    if len(data)>limit:
        raise ValueError('native artifact archive exceeds bounded transfer')
    return data


def fetch_verified_receipt(kind,coordinate,out):
    adapter_ctrl.validate_coordinate(coordinate)
    source,run,attempt,aid=(coordinate[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    current=git('rev-parse','HEAD')
    native.repository_identity(current)
    adapter_ctrl.verify_ancestor(source,current)
    actual=bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta=bf16_art.api(f'artifacts/{aid}')
    actual_kinds=[candidate for candidate in KINDS if meta.get('name')==f'glimmer-{candidate}-{source}-{run}-{attempt}']
    if len(actual_kinds)!=1:
        raise ValueError('native artifact does not name an exact dedicated producer profile')
    actual_kind=actual_kinds[0]
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            !=(run,attempt,source,'workflow_dispatch',CALLER,'completed','success')
            or actual['head_repository']['full_name'].lower()!='sceneworks/inference' or meta['id']!=aid or meta['expired'] is not False
            or meta['workflow_run']['id']!=run or meta['workflow_run']['head_sha']!=source
            or meta['digest']!='sha256:'+coordinate['artifact_sha256']):
        raise ValueError('native artifact is not from the exact successful registered manual run')
    data=archive_bytes(aid)
    if hashlib.sha256(data).hexdigest()!=coordinate['artifact_sha256']:
        raise ValueError('native archive digest mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist()
        if sum(entry.file_size for entry in entries)>MAX_ARCHIVE or len(entries)!=len(set(archive.namelist())):
            raise ValueError('unbounded or duplicate native archive members')
        if archive.getinfo('plan.json').file_size>8*1024**2 or archive.getinfo('rows/native.json').file_size>16*1024**2 or archive.getinfo('receipt.json').file_size>64*1024**2:
            raise ValueError('native plan or receipt exceeds bounded metadata extent')
        sealed_plan=json.loads(archive.read('plan.json'))
        request=sealed_plan['request']
        document=plan(actual_kind,request,source,replay=True)
        kernel_probe.refuse(document)
        if parity.active(document):
            raise ValueError('CUDA draft parity diagnostic cannot be replayed as a qualification')
        if components.FIELD in document:
            raise ValueError('NVFP4 draft component diagnostic cannot be replayed as a qualification')
        if draft_body.FIELD in document:
            raise ValueError('NVFP4 draft body diagnostic cannot be replayed as a qualification')
        if w8_adapter.FIELD in document or document.get('request',{}).get('policy')==w8_adapter.POLICY:
            raise ValueError('W8A16 PEFT diagnostic cannot qualify a native proof')
        lora_layers.refuse(document)
        if draft_same.FIELD in document:
            raise ValueError('NVFP4 draft same-input diagnostic cannot be replayed as a qualification')
        if mlx_parity.FIELD in document:
            raise ValueError('MLX Q8 parity diagnostics cannot qualify a native proof')
        if kind!=actual_kind and (document['draft'] is None or document['adapter'] is None):
            raise ValueError('standalone native proof cannot substitute for the other profile')
        if sealed_plan!=document:
            raise ValueError('native source closure or exact historical pairing changed after proof')
        child=json.loads(archive.read('rows/native.json'))
        names=expected_names(document,child)|{'receipt.json'}
        if set(archive.namelist())!=names:
            raise ValueError('unexpected native raw proof archive inventory')
        out.mkdir()
        (out/'rows').mkdir()
        for entry in entries:
            (out/entry.filename).write_bytes(archive.read(entry))
    # Authenticate independent artifacts separately and replay all raw native
    # witnesses. Never accept a native receipt or stored numerical summary alone.
    with tempfile.TemporaryDirectory(prefix='glimmer-native-replay-',dir=out.parent) as temporary:
        roots,bindings=get_references(document,Path(temporary),current)
        limits=fetch_limits(document,Path(temporary),roots,bindings,current)
        v3=pass_rules.fetch_limits(request,Path(temporary)/'pass-rules',current)
        for name,item in (v3 or {}).items():
            pass_rules.check_coverage(name,item,roots[name+'_reference'])
        receipt=verify_directory(actual_kind,out,document,roots,run,attempt,limits,v3)
        if kind!=actual_kind and not all(receipt.get(key) is True for key in ('draft_parity','rollback','exact_base_reference','peft_parity')):
            raise ValueError('shared composite receipt did not actually qualify both native components')
        return receipt


def cli(kind):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request-env',required=True,choices=['MODEL_PROOF_REQUEST'])
    parser.add_argument('--expected-sha',required=True)
    phase=parser.add_mutually_exclusive_group(required=True)
    phase.add_argument('--plan',action='store_true');phase.add_argument('--execute',action='store_true')
    args=parser.parse_args();request=json.loads(os.environ[args.request_env])
    require_caller(kind,os.environ,request,args.expected_sha)
    document=plan(kind,request,args.expected_sha)
    if args.plan:
        print(json.dumps(document,allow_nan=False))
    else:
        execute(kind,document)
