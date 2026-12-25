"""Plan, supervise and grade the native run of the NVFP4 LoRA layer check (SW-7687).

One job: the accumulation test of section 8, one native capture for each adapter, and the PyTorch grading of both captures.
It needs the committed lock file and the passed reference receipt of the same locked files. A result stands (section 11).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_model_snapshot as snapshots, glimmer_native as shared, glimmer_nvfp4_lora as tables
from scripts.ci import glimmer_nvfp4_lora_reference as reference, glimmer_quant_native as guard
from scripts.ci import glimmer_quant_reference as quant, glimmer_reference as bf16, glimmer_reference_artifact as actions
from scripts.ci import model_inference_proofs as native
from scripts.ci.glimmer_source_closure import SOURCE_CLOSURE_PATHS
from scripts.ci.model_proof_inputs import assess_inputs, validate_contract
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS, metadata_policy_payload
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, run_guarded, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = 'glimmer-nvfp4-lora-native'
SCHEMA = SELECTION + '-receipt-v1'
CALLER, FIELD = reference.CALLER, reference.FIELD
WORKFLOW = f'.github/workflows/{SELECTION}.yml'
REGISTRY = f'scripts/ci/{SELECTION}-proofs.json'
CHILD = 'scripts/ci/glimmer_nvfp4_lora_grade.py'
SOURCES = (WORKFLOW, REGISTRY, CHILD, 'scripts/ci/glimmer_nvfp4_lora_native.py', 'scripts/ci/model-inference-proofs.json')
FIELDS = {'selection', 'source_sha', 'gpu', 'download_missing', 'reference'}
FQN = 'provider::glimmer::tests::glimmer_nvfp4_lora_layers'
ROUNDING = 'gemv_and_cublaslt_errors_stay_inside_the_glimmer_bound'
ENVIRONMENT = 'GLIMMER_NVFP4_LORA_'
NATIVE_PLAN = 'glimmer-nvfp4-lora-native-plan-v1'  # The schema that the Rust test expects.
PRODUCT_PATHS = {False: ('ordinary', 'dense'), True: ('fixed-order', 'stored')}  # Prompt rows, one-token rows.
REFERENCE_FILES = {'receipt.json', 'report.json', 'places.jsonl', 'device.json'}
STAGES = ('rounding', *tables.ADAPTERS, 'grading')
LOGS = {f'{stage}.{stream}.log' for stage in STAGES for stream in ('stdout', 'stderr')}
OUTPUTS = LOGS | {'plan.json', 'rounding.json', 'fixture.runtime.json', 'full.runtime.json', 'graded.json', 'places.jsonl',
                  'report.json', 'device.json'}
MAX_FILE = 64 * 1024**2


# Request and plan


def exact_request(request, source):
    if (not isinstance(request, dict) or set(request) != FIELDS or request['selection'] != SELECTION
            or not isinstance(source, str) or not re.fullmatch('[0-9a-f]{40}', source) or request['source_sha'] != source
            or type(request['gpu']) is not int or request['gpu'] not in (0, 1) or request['download_missing'] is not True):
        raise ValueError('the native NVFP4 LoRA check requires an exact source, GPU and reference receipt')
    reference.adapter.validate_coordinate(request['reference'])
    uuid, = [card for card, index in REGISTERED_CUDA_CARDS.items() if index == request['gpu']]
    base = dict(bf16.POLICY, cudaDeviceUuid=uuid)
    small = dict(base, childFootprintCapBytes=16*1024**3, childGpuCapBytes=8*1024**3)
    return dict(rounding=small, fixture=base, full=base, grading=dict(base, deadlineSeconds=reference.DEADLINE))


def proofs(root=ROOT):
    """The registered capture test and the registered accumulation test."""
    document = json.loads((root / REGISTRY).read_bytes())
    row, = document['proofs']
    if (document['schema_version'], row['package'], row['fqn'], row['cargo_features'], row['expected_devices'], row['target_kind'],
            row['execution_role'], row['builds']) != (1, 'candle-llm', FQN, ['cuda', 'model-inference-proof'], ['candle-cuda'], 'lib',
                                                       'direct', [tables.BUILD]):
        raise ValueError('the registry differs from the native NVFP4 LoRA capture')
    rounding, = [item for item in json.loads((root / 'scripts/ci/model-inference-proofs.json').read_bytes())
                 if (item['package'], item['target'], item['fqn']) == ('candle-llm', 'nvfp4_gemv', ROUNDING)]
    for item in (row, rounding):
        validate_contract(item, required=True)
    return dict(layers=row, rounding=rounding)


def caller_route(text):
    """The registered queued manual caller, in its exact form."""
    dispatch = f"github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}'"
    profile = quant.mapping_block(text, '      profile:')
    options, = [line.strip() for line in profile if line.strip().startswith('options: [')]
    call, queue = quant.mapping_block(text, f'  {SELECTION}:'), quant.mapping_block(text, 'concurrency:')
    group = [f'        {dispatch} &&', "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    if (options[10:-1].split(', ').count(SELECTION) != 1 or queue.count(group[0]) != 1
            or queue[queue.index(group[0]):][:2] != group or '  cancel-in-progress: false' not in queue
            or call != [f'  {SELECTION}:', '    needs: validate-selection', f'    if: {dispatch}', '    permissions:',
                        '      contents: read', '      actions: read', f'    uses: ./{WORKFLOW}', '    with:',
                        f'      request: ${{{{ inputs.{FIELD} }}}}']):
        raise ValueError('the native NVFP4 LoRA check requires the registered queued manual caller')
    return dict(call=call, queue=group)


def plan_for_source(request, source):
    """`source` is a verified revision and tree. A release replay passes the identity that it has checked."""
    policies = exact_request(request, source['revision'])
    files = reference.closure()
    reference.require_lock(dict(rehearsal=False), files)
    actions.verify_ancestry(request['reference']['source_sha'], source['revision'])
    manifest, fmt = json.loads((ROOT / bf16.MODEL_FILES).read_bytes()), tables.fmt
    factors = fmt.binding(tables.BUILD, tables.BUILD, fmt.FIXTURE_DIGESTS[tables.BUILD], manifest)
    sources = {name: digest(ROOT / name) for name in SOURCES}
    sources.update({name + '#git-object': shared.git('ls-tree', 'HEAD', '--', name) for name in SOURCE_CLOSURE_PATHS})
    sources[f'{CALLER}#{SELECTION}'] = quant.plan_sha256(caller_route((ROOT / CALLER).read_text(encoding='utf-8')))
    return dict(schema=SELECTION + '-plan-v1', source=source, request=request, policies=policies, runner=native.RUNNERS['candle-cuda'],
                files=files, native_files=sources, proofs=proofs(), model=fmt.model_for(tables.BUILD, manifest),
                bf16_model=bf16.pinned_build(manifest), staged_model=snapshots.staged_model(tables.BUILD),
                adapter=factors['adapter_digest'], full_adapter=tables.FULL_DIGEST)


def plan(request, source):
    return plan_for_source(request, native.repository_identity(source))


def require_caller(env, request, source):
    ref = env.get('GITHUB_REF', '')
    if (env.get('GITHUB_ACTIONS') != 'true' or env.get('GITHUB_EVENT_NAME') != 'workflow_dispatch'
            or env.get('GITHUB_REPOSITORY', '').lower() != 'sceneworks/inference' or env.get('GITHUB_SHA') != source
            or env.get('GITHUB_WORKFLOW_SHA') != source or not ref.startswith(('refs/heads/', 'refs/tags/'))
            or env.get('GITHUB_WORKFLOW_REF') != f'SceneWorks/inference/{CALLER}@{ref}'):
        raise ValueError('the native NVFP4 LoRA check requires the exact registered manual caller')
    event = json.loads(Path(env['GITHUB_EVENT_PATH']).read_bytes())['inputs']
    if event.get('profile') != SELECTION or canonical(json.loads(event[FIELD])) != canonical(request):
        raise ValueError('the caller profile or request of the native NVFP4 LoRA check differs')


# The passed reference run


def download(coordinate, selection, expected, optional=()):
    """The authenticated members of one published artifact of a successful manual run."""
    source, run, attempt, aid = (coordinate[key] for key in ('source_sha', 'run_id', 'run_attempt', 'artifact_id'))
    actual, meta = actions.api(f'runs/{run}/attempts/{attempt}'), actions.api(f'artifacts/{aid}')
    if ((actual['id'], actual['run_attempt'], actual['head_sha'], actual['event'], actual['path'], actual['status'], actual['conclusion'])
            != (run, attempt, source, 'workflow_dispatch', CALLER, 'completed', 'success')
            or actual['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or meta['id'] != aid or meta['expired'] is not False or meta['name'] != f'{selection}-{source}-{run}-{attempt}'
            or meta['workflow_run']['id'] != run or meta['workflow_run']['head_sha'] != source
            or meta['digest'] != 'sha256:' + coordinate['artifact_sha256']):
        raise ValueError(f'not the exact successful {selection} artifact')
    data = actions.api(f'artifacts/{aid}/zip', archive=True)
    if hashlib.sha256(data).hexdigest() != coordinate['artifact_sha256']:
        raise ValueError(f'the {selection} archive digest differs')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        if (len(set(names)) != len(names) or not set(expected) <= set(names) <= {*expected, *optional}
                or any(entry.file_size > MAX_FILE for entry in archive.infolist())):
            raise ValueError(f'unexpected or oversized {selection} member')
        return {name: archive.read(name) for name in names}


def verify_reference(members, coordinate, files):
    """The one reference run of exactly these locked files passed. Returns the digest of its receipt."""
    receipt, report = json.loads(members['receipt.json']), json.loads(members['report.json'])
    document = receipt['plan']
    if ((receipt['schema'], receipt['accepted'], receipt['rehearsal'], receipt['run_id'], receipt['run_attempt'])
            != (tables.SCHEMA, True, False, coordinate['run_id'], coordinate['run_attempt'])
            or receipt['plan_sha256'] != quant.plan_sha256(document) or document['files'] != files
            or document['request']['rehearsal'] is not False or document['source']['revision'] != coordinate['source_sha']
            or receipt['report_sha256'] != hashlib.sha256(members['report.json']).hexdigest()
            or tables.verdict(report['places']) != ([], receipt['exempt']) or receipt['failures'] != []):
        raise ValueError('the reference run did not pass, or it belongs to other files')
    return hashlib.sha256(members['receipt.json']).hexdigest()


def fetch_reference(document):
    coordinate = document['request']['reference']
    return verify_reference(download(coordinate, reference.SELECTION, REFERENCE_FILES), coordinate, document['files'])


# The operands and the plan of the native test


def bf16_bytes(values):
    """Little-endian BF16. Every probe value is exact, so a value that would be rounded is an error."""
    out = bytearray()
    for value in values:
        single = struct.pack('<f', value)
        if single[:2] != b'\0\0':
            tables.fail('a probe operand is not a BF16 value')
        out += single[2:]
    return bytes(out)


def probe_operands(name):
    """The keys and values of check.probe_operands, which the grading child derives again with PyTorch."""
    count = tables.PROBE[name][1]*2*128
    data = hashlib.shake_256(f'glimmer-nvfp4-lora-probe-v1/{name}'.encode('utf-8')).digest(2*count)
    def value(byte):
        return byte % 255 - 127 if name.startswith('exact') else 1 + (byte % 128)/128
    # One table for the 256 bytes, because the longest probe has 8.8 million values.
    keys, values = ([bf16_bytes([make(byte)]) for byte in range(256)] for make in (lambda byte: (byte - 127.5)/64, value))
    return b''.join(keys[byte] for byte in data[:count]), b''.join(values[byte] for byte in data[count:])


def native_plan(document, adapter):
    return dict(schema=NATIVE_PLAN, policy=document['policies'][adapter], adapter=document['adapter'],
                full_adapter=document['full_adapter'], probe={name: [total, window or 0] for name, (_, total, window) in tables.PROBE.items()})


# What the native runs must show


def stage_document(document, stage):
    """The view of one capture that the shared guards of the packed native proofs read."""
    return dict(request=dict(backend='candle-cuda', build=tables.BUILD, mode=tables.MODE, policy=SELECTION, layer_residency='resident',
                             offload_policy='resident'),
                model=document['model'], staged_model=document['staged_model'], proof=document['proofs']['layers'],
                policy=document['policies'][stage], draft=None, adapter=document['adapter'])


def verify_paths(adapter, paths):
    """Prompt rows take the prompt path, and every later row takes the one-token path of production."""
    cases = tables.frozen(adapter)
    if not isinstance(paths, dict) or set(paths) != set(cases):
        raise ValueError('the native run does not name the path of every case')
    for name, case in cases.items():
        at, prompt, total = 0, tables.prompt(case), len(case['position_ids'])
        for forward in paths[name]:
            single = at >= prompt
            if (set(forward) != {'first', 'rows', 'products', 'attention'} or forward['first'] != at or type(forward['rows']) is not int
                    or forward['rows'] < 1 or (forward['rows'] != 1 if single else at + forward['rows'] > prompt)
                    or (forward['products'], forward['attention']) != PRODUCT_PATHS[single]):
                raise ValueError(f'{adapter} {name} row {at} did not take the production path')
            at += forward['rows']
        if at != total:
            raise ValueError(f'{adapter} {name} has rows without a path')


def verify_runtime(document, adapter, runtime):
    guard.verify_identity(stage_document(document, adapter), runtime)
    expected = document['adapter' if adapter == 'fixture' else 'full_adapter'], len(tables.targets(adapter)), False
    if (runtime['adapter_digest'], runtime['targets'], runtime['capture_changed_output']) != expected:
        raise ValueError('the native run used another adapter, or the capture changed its output')
    verify_paths(adapter, runtime['paths'])


def verify_rounding(table):
    if table['suite'] != 'glimmer_nvfp4_rounding' or table['failures'] != [] or not table['rows'] or any(row['inside'] is not True for row in table['rows']):
        raise ValueError('the accumulation test of section 8 failed, so nothing native is graded')


def verify_device(document, device):
    policy = document['policies']['grading']
    memory = [device['allocated_after_load_bytes'], device['peak_allocated_bytes'], device['peak_reserved_bytes'],
              min(policy['childGpuCapBytes'], device['total_bytes'])]
    if ([device[key] for key in ('uuid', 'ordinal', 'visible', 'torch', 'tensor_count')]
            != [policy['cudaDeviceUuid'], 0, 1, '2.11.0+cu130', document['model']['tensor_count']]
            or any(type(value) is not int for value in memory) or not 0 < memory[0] or memory != sorted(memory)):
        raise ValueError('grading lacks the exact device or allocator evidence')


def native_argv(executable, proof):
    return [executable, proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1']


def verify_stage(document, stage, record, text):
    """One native test ran as registered under its guard, on the GPU, and read exactly the pinned files."""
    proof = document['proofs']['rounding' if stage == 'rounding' else 'layers']
    if record['argv'] != native_argv(record['compiled']['executable'], proof) or not set(proof['cargo_features']) <= set(record['compiled']['features']):
        raise ValueError(f'the {stage} stage did not run its registered test')
    guard.verify_supervision(dict(policy=document['policies'][stage]), record['supervision'], record['argv'])
    execution, inputs = native.verify_execution(proof, text), assess_inputs(proof, text)
    if stage != 'rounding':
        shared.verify_loaded(stage_document(document, stage), inputs, dict(record['paths'], draft=None))
    return dict(execution=execution, input_assessment=inputs)


def judge(document, members):
    """Every conclusion that follows from the published files. The job and the release replay share it."""
    def read(name):
        return json.loads(members[name])
    verify_rounding(read('rounding.json'))
    for adapter in tables.ADAPTERS:
        verify_runtime(document, adapter, read(f'{adapter}.runtime.json'))
    verify_device(document, read('device.json'))
    report, captured = read('report.json'), {adapter: set(tables.sizes(adapter)) for adapter in tables.ADAPTERS}
    captured['probe'] = {f'{name}.{rows}' for name in tables.PROBE for rows in tables.PROBE_ROWS}
    if report['schema'] != tables.SCHEMA or any(
            set(report['files'][adapter]) != names or not all(re.fullmatch('[0-9a-f]{64}', value) for value in report['files'][adapter].values())
            for adapter, names in captured.items()):
        raise ValueError('the report does not name every captured file')
    found, exempt = tables.verdict(report['places'])
    return json.loads(canonical(dict(accepted=not found, failures=found, exempt=exempt, exempt_places=tables.exemptions(exempt),
                                     captured_files=report['files'])))


def verify_receipt(document, members, run, attempt, reference_sha):
    """Replay everything that a published receipt states, except the captured operands, which are too large to publish."""
    receipt = json.loads(members['receipt.json'])
    files = {name: hashlib.sha256(data).hexdigest() for name, data in members.items() if name != 'receipt.json'}
    expected = dict(schema=SCHEMA, plan=document, plan_sha256=quant.plan_sha256(document), run_id=run, run_attempt=attempt,
                    reference_receipt_sha256=reference_sha, files=files, **judge(document, members))
    if (set(receipt) != {*expected, 'toolchain', 'discovery', 'stages', 'grading'} or any(receipt[key] != value for key, value in expected.items())
            or members['plan.json'] != canonical(document) or set(receipt['stages']) != set(STAGES[:-1])
            or json.loads(members['graded.json']) != dict(source=document['source']['revision'], run_id=run, run_attempt=attempt)
            or receipt['toolchain']['declaration_sha256'] != digest(ROOT / 'rust-toolchain.toml')):
        raise ValueError('the native receipt does not follow from its published files')
    for stage, record in receipt['stages'].items():
        text = '\n'.join(members[f'{stage}.{stream}.log'].decode('utf-8') for stream in ('stdout', 'stderr'))
        if any(record[key] != value for key, value in verify_stage(document, stage, record, text).items()):
            raise ValueError(f'the {stage} log does not support its receipt')
    for process in receipt['discovery'].values():
        guard.verify_process(process, metadata_policy_payload(document['policies']['fixture']))
    guard.verify_supervision(dict(policy=document['policies']['grading']), receipt['grading']['supervision'], receipt['grading']['argv'])
    return receipt


def fetch_verified_receipt(coordinate, request, source):
    """For the release gate: `source` is the identity that it has checked against the current checkout."""
    reference.adapter.validate_coordinate(coordinate)
    document = plan_for_source(request, source)
    if coordinate['source_sha'] != source['revision']:
        raise ValueError('the native receipt has another source')
    members = download(coordinate, SELECTION, OUTPUTS | {'receipt.json'})
    return verify_receipt(document, members, coordinate['run_id'], coordinate['run_attempt'], fetch_reference(document)), \
        hashlib.sha256(members['receipt.json']).hexdigest()


# The job


def checkout(env, root, cwd):
    run, attempt = env.get('GITHUB_RUN_ID', ''), env.get('GITHUB_RUN_ATTEMPT', '')
    name = f'{SELECTION}-src-{run}-{attempt}'
    expected = Path(env['GITHUB_WORKSPACE']).resolve(strict=True) / name
    if (not all(re.fullmatch('[1-9][0-9]*', value) for value in (run, attempt))
            or env.get('MODEL_PROOF_RUNNER_ENVIRONMENT') != 'self-hosted' or env.get('GLIMMER_NVFP4_LORA_CWD') != name
            or expected.resolve(strict=True) != expected or root.resolve() != expected or cwd.resolve() != expected):
        raise ValueError('the native NVFP4 LoRA check requires an isolated self-hosted run-attempt checkout')
    return int(run), int(attempt)


def grading_environment():
    env = offline_environment()
    for key in ('HF_TOKEN_PATH', 'HF_HOME', 'HF_MODULES_CACHE', 'HF_HUB_CACHE', 'PYTORCH_NO_CUDA_MEMORY_CACHING',
                'PYTORCH_CUDA_ALLOC_CONF', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
        env.pop(key, None)
    env.update(PYTORCH_ALLOC_CONF='backend:native', CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0')
    return env


def build(document, work, env):
    """Compile both tests without a GPU. Returns {proof: compiled target} and the supervision records."""
    policy = metadata_policy_payload(document['policies']['fixture'])
    write(work / 'metadata-policy.json', policy)
    compiled, records = {}, {}
    for key, proof in document['proofs'].items():
        stdout = work / f'{key}-discovery.stdout.log'
        records[key] = asdict(run_guarded(
            native.command(proof, True), cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=''), policy=load_policy(work / 'metadata-policy.json'),
            stdout_path=stdout, stderr_path=work / f'{key}-discovery.stderr.log', event_path=work / f'{key}-discovery.events.jsonl',
            require_gpu_sample=False, reap_metadata_descendants=True))
        guard.verify_process(records[key], policy)
        compiled[key] = native.verify_discovery(proof, stdout.read_text(encoding='utf-8'))
        executable = Path(compiled[key]['executable'])
        if not executable.is_absolute() or not executable.resolve(strict=True).is_relative_to(Path(env['CARGO_TARGET_DIR']).resolve(strict=True)):
            raise ValueError('the native test is outside the selected build slot')
    return compiled, records


def keep_refused(found, captures, out):
    """The operands of every place where native code was refused, so that its bound can be computed again."""
    for line in found:
        side, adapter, case, place = line.replace(':', '').split()[:4]
        if side != 'native':
            continue
        stems = {place: [f'{case}.{place}']} if adapter == 'probe' else {'embedding': [f'{case}.0.input'], 'head': [f'{case}.head.', f'{case}.logits', f'{case}.{tables.DECODER_LAYERS-1}.tap']}
        for path in captures[adapter].iterdir():
            if path.name.startswith(tuple(stems.get(place, [f'{case}.{place}.']))):
                target = out / 'refused' / adapter / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copyfile(path, target)


def marker_path(ledger, document):
    """The record that this source has a result for these locked files."""
    return ledger / f"nvfp4-lora-native-{quant.plan_sha256(document['files'])}-{document['source']['revision']}.json"


def unused(marker):
    if marker.exists():
        raise ValueError('this source already has a native result, and running it again does not change it (section 11)')


def has_result(out):
    """The run graded a value, the accumulation test failed, or a kind had no required place.

    Any other run may be repeated.
    """
    table = out / 'rounding.json'
    return any((out / name).exists() for name in ('graded.json', 'missing.json')) or table.exists() and json.loads(table.read_bytes())['failures'] != []


def repeat(out, marker, run, stage):
    if has_result(out) and not marker.exists():
        write(marker, run)
    return dict(stage=stage, graded=(out / 'graded.json').exists(), kinds_missing=(out / 'missing.json').exists(),
                marker_created=reference.used_up(marker, run), may_repeat=not marker.exists())


def summary(result):
    lines = [f"## Native NVFP4 LoRA layer check: {'passed' if result['accepted'] else 'refused'}", '',
             f"{len(result['failures'])} failures, {len(result['exempt'])} exempt places.", '',
             'The component also needs an ordinary native adapter run of this source commit (section 11).', '',
             '| Adapter | Broken version | Places that must refuse | Exempt, refused anyway | Exempt, accepted |', '| --- | --- | --- | --- | --- |']
    lines += [f"| {adapter} | {name} | {' | '.join(map(str, row))} |"
              for adapter, rows in result['exempt_places'].items() for name, row in rows.items()]
    return '\n'.join([*lines, '', *(f'- {line}' for line in result['failures'][:50]), ''])


def execute(document):
    request, source = document['request'], document['source']['revision']
    require_caller(os.environ, request, source)
    run_id, attempt = checkout(os.environ, ROOT, Path.cwd())
    if os.name != 'nt' or os.environ.get('GLIMMER_NVFP4_LORA_PLAN_SHA256') != quant.plan_sha256(document):
        raise ValueError('the Windows CUDA plan differs from the hosted metadata plan')
    native.require_host('candle-cuda', os.environ, route='hosted')
    temp = Path(os.environ['RUNNER_TEMP'])
    work = native.owned_output(temp / f'{SELECTION}-work-{run_id}-{attempt}', temp)
    out = native.owned_output(temp / f'{SELECTION}-{run_id}-{attempt}', temp)
    run, stage, captures = dict(source=source, run_id=run_id, run_attempt=attempt), 'preparation', {}
    policies = {name: work / f'{name}-policy-input.json' for name in STAGES}
    marker = marker_path(reference.custody.parent(os.environ), document)

    def keep(name):
        for stream in ('stdout', 'stderr'):
            shutil.copyfile(work / f'{name}.{stream}.log', out / f'{name}.{stream}.log')

    def supervise(name, argv, env):
        write(policies[name], document['policies'][name])
        try:
            result = guarded(argv, 'candle-cuda', load_policy(policies[name]), work, env, label=name)
        finally:
            if (work / f'{name}.stderr.log').is_file():
                keep(name)
        guard.verify_supervision(dict(policy=document['policies'][name]), result, argv)
        return result

    try:
        unused(marker)
        reference_sha = fetch_reference(document)
        write_bytes(out / 'plan.json', canonical(document))
        snapshot = snapshots.stage(document['staged_model'])
        adapters = dict(fixture=tables.fmt.DATA / 'peft' / tables.BUILD, full=work / 'full-adapter')
        if tables.generate(adapters['full']) != tables.FULL_DIGEST:
            raise ValueError('the generated adapter differs from its registered digest')
        probe = work / 'probe-operands'
        probe.mkdir()
        for name in tables.PROBE:
            for key, data in zip('kv', probe_operands(name)):
                write_bytes(probe / f'{name}.{key}', data)
        env = offline_environment()
        for key in [key for key in env if key.startswith(ENVIRONMENT)] + ['MODEL_INFERENCE_CASE_FQN']:
            env.pop(key, None)
        shared.cuda_environment(env)
        stage = 'build'
        toolchain = native.verified_toolchain(env, root=ROOT)
        compiled, discovery = build(document, work, env)
        binaries, stages = {key: digest(Path(value['executable'])) for key, value in compiled.items()}, {}

        def test(name, extra, paths):
            key = 'rounding' if name == 'rounding' else 'layers'
            proof = document['proofs'][key]
            argv = native_argv(compiled[key]['executable'], proof)
            result = supervise(name, argv, dict(env, MODEL_INFERENCE_CASE_FQN=proof['fqn'], **extra))
            text = '\n'.join((out / f'{name}.{stream}.log').read_text(encoding='utf-8') for stream in ('stdout', 'stderr'))
            stages[name] = dict(compiled=compiled[key], executable_sha256=binaries[key], argv=argv, supervision=result, paths=paths)
            stages[name].update(verify_stage(document, name, stages[name], text))
        stage = 'rounding'
        test('rounding', dict(GLIMMER_NVFP4_ROUNDING_OUTPUT=str(out / 'rounding.json')), None)
        verify_rounding(json.loads((out / 'rounding.json').read_bytes()))
        for stage in tables.ADAPTERS:
            output, native_file = work / stage, work / f'{stage}-native-plan.json'
            output.mkdir()
            write(native_file, native_plan(document, stage))
            values = dict(PLAN=native_file, ADAPTER=stage, MODEL=snapshot, ADAPTER_PATH=adapters[stage], OUTPUT=output, PROBE=probe)
            captures[stage] = output / 'capture'
            test(stage, {ENVIRONMENT + key: str(value) for key, value in values.items()}, dict(model=str(snapshot), adapter=str(adapters[stage])))
            shutil.copyfile(output / 'runtime.json', out / f'{stage}.runtime.json')
            verify_runtime(document, stage, json.loads((out / f'{stage}.runtime.json').read_bytes()))
        stage = 'grading'
        captures['probe'] = work / 'fixture/probe'
        write(work / 'paths.json', dict(snapshot=str(snapshot), adapters={key: str(value) for key, value in adapters.items()},
                                        captures={key: str(value) for key, value in captures.items()}, marker=str(marker), run=run))
        argv = [sys.executable, '-I', str(ROOT / CHILD), str(out / 'plan.json'), str(work / 'paths.json'), str(out)]
        supervision = supervise('grading', argv, grading_environment())
        reference.require_every_kind(out)
        if not reference.used_up(marker, run):
            raise ValueError('the child graded values without its marker')
        quant.verify_source_bytes(snapshot, document['staged_model'], runner_hub_cache({}).resolve())
        tables.verify_full(adapters['full'])
        if plan(request, source) != document or any(digest(Path(value['executable'])) != binaries[key] for key, value in compiled.items()):
            raise ValueError('the source or a compiled test changed during execution')
        members = {name: (out / name).read_bytes() for name in OUTPUTS}
        result = judge(document, members)
        write(out / 'receipt.json', dict(
            schema=SCHEMA, plan=document, plan_sha256=quant.plan_sha256(document), run_id=run_id, run_attempt=attempt,
            reference_receipt_sha256=reference_sha, files={name: hashlib.sha256(data).hexdigest() for name, data in members.items()}, **result,
            toolchain=toolchain, discovery=discovery, stages=stages, grading=dict(argv=argv, supervision=supervision)))
        keep_refused(result['failures'], captures, out)
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            stream.write(summary(result))
        members['receipt.json'] = (out / 'receipt.json').read_bytes()
        verify_receipt(document, members, run_id, attempt, reference_sha)
        if result['failures']:
            raise ValueError(f"the check refused native code {len(result['failures'])} times: {result['failures'][0]}")
    except Exception as error:
        failure, coordinate = out / 'unaccepted.json', f'{source}/{run_id}/{attempt}'
        if isinstance(error, SupervisionError):
            write_unaccepted_record(failure, kind=SELECTION, coordinate=coordinate, error=error)
        else:
            write(failure, dict(accepted=False, kind=SELECTION, coordinate=coordinate, failure=type(error).__name__, message=str(error)[:2000]))
        # Section 11: a result stands. A run that stopped before it had one may be repeated, with the cause recorded.
        write(out / 'repeat.json', repeat(out, marker, run, stage))
        raise
    finally:
        for path in [*captures.values(), work / 'full-adapter', work / 'probe-operands']:
            shutil.rmtree(path, ignore_errors=True)
        for path in sorted(work.glob('*.log')):
            print(path.name, path.read_text(encoding='utf-8', errors='replace')[-4000:], sep='\n')


def write_bytes(path, data):
    with path.open('xb') as stream:
        stream.write(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request-env', required=True, choices=['MODEL_PROOF_REQUEST'])
    parser.add_argument('--expected-sha', required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument('--plan', action='store_true')
    phase.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    requested = json.loads(os.environ[args.request_env])
    require_caller(os.environ, requested, args.expected_sha)
    document = plan(requested, args.expected_sha)
    if args.plan:
        print(json.dumps(document, allow_nan=False))
    else:
        execute(document)
