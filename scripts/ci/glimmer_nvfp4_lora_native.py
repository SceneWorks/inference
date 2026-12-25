"""Plan, supervise and grade the native run of the NVFP4 LoRA layer check (SW-7687).

One job: the accumulation test of section 8, one native capture for each adapter, and the PyTorch grading of both captures.
It needs the passed reference receipt of the locked files. A result stands (section 11).

glimmer_nvfp4_lora_method.py runs apart with the files of the commit that locked the method. The planning facts, the reference
check, the grading and the layer verdict come from it, so the shared helpers of this checkout may change after the lock.
This controller runs the processes. Its device, identity, accumulation and supervision checks use this checkout.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapter_reference as adapter_ctrl, glimmer_model_snapshot as snapshots, glimmer_native as shared
from scripts.ci import glimmer_pass_rules_rows as custody, glimmer_quant_native as guard, glimmer_quant_reference as quant
from scripts.ci import glimmer_reference_artifact as actions
from scripts.ci import model_inference_proofs as native
from scripts.ci.glimmer_source_closure import SOURCE_CLOSURE_PATHS
from scripts.ci.model_proof_inputs import assess_inputs, validate_contract
from scripts.ci.model_proof_resources import metadata_policy_payload
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, run_guarded, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = 'glimmer-nvfp4-lora-native'
SCHEMA = SELECTION + '-receipt-v1'
CALLER, FIELD = quant.CALLER_WORKFLOW, 'glimmer_qualification_request'
WORKFLOW = f'.github/workflows/{SELECTION}.yml'
REGISTRY = 'scripts/ci/model-inference-proofs.json'
METHOD = 'scripts/ci/glimmer_nvfp4_lora_method.py'
SOURCES = (WORKFLOW, REGISTRY, METHOD, 'scripts/ci/glimmer_nvfp4_lora_grade.py', 'scripts/ci/glimmer_nvfp4_lora_native.py')
# The commit that locked the document and its code. The reference run has this source.
LOCK_COMMIT = '39d086c158b2f76e0980d1268c0c233850c9ff10'
LOCK = 'crates/llm/testdata/glimmer/nvfp4_lora_layers_v1.lock.json'
REQUIREMENTS = '.github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt'
ARITHMETIC = {f'scripts/ci/glimmer_nvfp4_lora{part}.py' for part in ('', '_steps', '_model')}
REFERENCE = 'glimmer-nvfp4-lora-reference'
BUILD, MODE, ADAPTERS = 'nvfp4', 'mixed-bf16kv', ('fixture', 'full')
FQN = 'provider::glimmer::tests::glimmer_nvfp4_lora_layers'
ROUNDING = 'gemv_and_cublaslt_errors_stay_inside_the_glimmer_bound'
ENVIRONMENT = 'GLIMMER_NVFP4_LORA_'
REFERENCE_FILES = {'receipt.json', 'report.json', 'places.jsonl', 'device.json'}
STAGES = ('rounding', *ADAPTERS, 'grading')
LOGS = {f'{stage}.{stream}.log' for stage in STAGES for stream in ('stdout', 'stderr')}
OUTPUTS = LOGS | {'plan.json', 'rounding.json', 'fixture.runtime.json', 'full.runtime.json', 'graded.json', 'places.jsonl',
                  'report.json', 'device.json'}
MAX_FILE = 64 * 1024**2


# The locked files


def object_bytes(command, data=b''):
    return subprocess.run(['git', *command], cwd=ROOT, input=data, capture_output=True, check=True).stdout


def locked_tree(tree):
    """Write the locked files and the Python helpers of their commit to the new folder `tree`.

    Git objects do not depend on the line-ending settings of this host. A batch file is checked out with CRLF everywhere,
    and the lock has the digest of that form. A checkout without the commit fetches it, and its ID authenticates it.
    """
    lock = (ROOT / LOCK).read_bytes()
    files = {name: value for name, value in json.loads(lock)['files'].items() if '#' not in name}
    if subprocess.run(['git', 'cat-file', '-e', LOCK_COMMIT + '^{tree}'], cwd=ROOT, capture_output=True).returncode:
        # Only a checkout of one commit stays shallow. In another repository a depth would cut the history of this commit.
        single = object_bytes(['rev-list', '--count', '--max-count=2', 'HEAD']).strip() == b'1'
        object_bytes(['fetch', '--quiet', '--no-tags', *(['--depth=1'] if single else []), 'origin', LOCK_COMMIT])
    entries = {}
    for entry in object_bytes(['ls-tree', '-r', '-z', LOCK_COMMIT]).decode('utf-8').split('\0')[:-1]:
        (mode, _, blob), name = entry.split('\t')[0].split(), entry.split('\t')[1]
        if name in files or name in (LOCK, CALLER) or name.startswith('scripts/') and name.endswith('.py'):
            if mode not in ('100644', '100755'):
                raise ValueError(f'{name} is not a regular file of the locked commit')
            entries[name] = blob
    data, at = object_bytes(['cat-file', '--batch'], '\n'.join([*entries.values(), '']).encode('ascii')), 0
    for name, blob in entries.items():
        end = data.index(b'\n', at)
        found, kind, size = data[at:end].decode('ascii').split()
        content, at = data[end+1:end+1+int(size)], end + int(size) + 2
        if name.endswith('.cmd'):
            content = content.replace(b'\n', b'\r\n')
        if ((found, kind) != (blob, 'blob') or name in files and hashlib.sha256(content).hexdigest() != files[name]
                or name == LOCK and content != lock):
            raise ValueError(f'{name} of the locked commit differs from the lock')
        target = tree / name
        target.parent.mkdir(parents=True, exist_ok=True)
        write_bytes(target, content)
    if not {*files, LOCK, CALLER} <= set(entries):
        raise ValueError('the locked commit lacks a locked file')
    return tree


def require_unchanged():
    """The native tests, their inputs, the document, the arithmetic and the installed packages are still the locked ones.

    Shared helpers may differ.
    """
    files = json.loads((ROOT / LOCK).read_bytes())['files']
    for name in sorted(name for name in files if name.startswith('crates/') or name in {*ARITHMETIC, REQUIREMENTS}):
        if not (ROOT / name).is_file() or digest(ROOT / name) != files[name]:
            raise ValueError(f'{name} changed after the lock')


def method(tree, command, **values):
    """One conclusion from the locked files, in a process that cannot import a module of this checkout."""
    result = subprocess.run([sys.executable, '-I', str(ROOT / METHOD), str(tree), command], input=json.dumps(values).encode('ascii'),
                            env={key: value for key, value in os.environ.items() if key != 'GH_TOKEN'}, capture_output=True)
    if result.returncode:
        lines = result.stderr.decode('utf-8', 'replace').strip().splitlines() or ['no message']
        raise ValueError(f'{command}: ' + lines[-1].removeprefix('ValueError: '))
    return json.loads(result.stdout)


# Request and plan


def proofs(root=ROOT):
    """The registered capture test and the registered accumulation test."""
    rows = json.loads((root / REGISTRY).read_bytes())
    row, = [item for item in rows if (item['package'], item['fqn']) == ('candle-llm', FQN)]
    rounding, = [item for item in rows if (item['package'], item['target'], item['fqn']) == ('candle-llm', 'nvfp4_gemv', ROUNDING)]
    if (row['cargo_features'], row['expected_devices'], row['target_kind'], row['execution_role']) != (
            ['cuda', 'model-inference-proof'], ['candle-cuda'], 'lib', 'direct'):
        raise ValueError('the registry differs from the native NVFP4 LoRA capture')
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


def plan_for_source(request, source, tree):
    """`source` is a verified revision and tree. A release replay passes the identity that it has checked."""
    require_unchanged()
    facts = method(tree, 'describe', request=request, source=source['revision'])
    if request['reference']['source_sha'] != LOCK_COMMIT:
        raise ValueError('the reference run has another source than the locked commit')
    sources = {name: digest(ROOT / name) for name in SOURCES}
    sources.update({name + '#git-object': shared.git('ls-tree', 'HEAD', '--', name) for name in SOURCE_CLOSURE_PATHS})
    sources[f'{CALLER}#{SELECTION}'] = quant.plan_sha256(caller_route((ROOT / CALLER).read_text(encoding='utf-8')))
    return dict(schema=SELECTION + '-plan-v1', source=source, request=request, runner=native.RUNNERS['candle-cuda'], locked_commit=LOCK_COMMIT,
                native_files=sources, proofs=proofs(), staged_model=snapshots.staged_model(BUILD), **facts)


def plan(request, source):
    with tempfile.TemporaryDirectory() as folder:
        return plan_for_source(request, native.repository_identity(source), locked_tree(Path(folder)))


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


@contextmanager
def published(members):
    """The members of a verified artifact as files."""
    with tempfile.TemporaryDirectory() as folder:
        for name, data in members.items():
            write_bytes(Path(folder) / name, data)
        yield Path(folder)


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


def fetch_reference(document, tree):
    coordinate = document['request']['reference']
    with published(download(coordinate, REFERENCE, REFERENCE_FILES)) as folder:
        return method(tree, 'verify_reference', folder=str(folder), coordinate=coordinate, files=document['files'])


# What the native runs must show


def stage_document(document, stage):
    """The view of one capture that the shared guards of the packed native proofs read."""
    return dict(request=dict(backend='candle-cuda', build=BUILD, mode=MODE, policy=SELECTION, layer_residency='resident',
                             offload_policy='resident'),
                model=document['model'], staged_model=document['staged_model'], proof=document['proofs']['layers'],
                policy=document['policies'][stage], draft=None, adapter=document['adapter'])


def verify_runtime(document, adapter, folder, tree):
    guard.verify_identity(stage_document(document, adapter), json.loads((folder / f'{adapter}.runtime.json').read_bytes()))
    method(tree, 'verify_runtime', document=document, adapter=adapter, folder=str(folder))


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


def grading_argv(python, script, tree, plan, paths, out):
    return [python, '-I', script, tree, 'grade', plan, paths, out]


def verify_grading(document, record):
    """The grading child ran isolated through the process of the locked files. Its paths are those of the Windows runner."""
    argv = record['argv']
    if (len(argv) != 8 or argv != grading_argv(argv[0], *argv[2:4], *argv[5:])
            or not PureWindowsPath(argv[2]).as_posix().endswith('/' + METHOD)):
        raise ValueError('the grading child did not run through the locked files')
    guard.verify_supervision(dict(policy=document['policies']['grading']), record['supervision'], argv)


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


def judge(document, folder, tree):
    """Every conclusion that follows from the published files. The job and the release replay share it."""
    verify_rounding(json.loads((folder / 'rounding.json').read_bytes()))
    for adapter in ADAPTERS:
        verify_runtime(document, adapter, folder, tree)
    verify_device(document, json.loads((folder / 'device.json').read_bytes()))
    return method(tree, 'judge', folder=str(folder))


def verify_receipt(document, members, run, attempt, reference_sha, tree):
    """Replay everything that a published receipt states, except the captured operands, which are too large to publish."""
    receipt = json.loads(members['receipt.json'])
    files = {name: hashlib.sha256(data).hexdigest() for name, data in members.items() if name != 'receipt.json'}
    with published(members) as folder:
        result = judge(document, folder, tree)
    expected = dict(schema=SCHEMA, plan=document, plan_sha256=quant.plan_sha256(document), run_id=run, run_attempt=attempt,
                    reference_receipt_sha256=reference_sha, files=files, **result)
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
    verify_grading(document, receipt['grading'])
    return receipt


def fetch_verified_receipt(coordinate, request, source):
    """For the release gate: `source` is the identity that it has checked against the current checkout."""
    adapter_ctrl.validate_coordinate(coordinate)
    with tempfile.TemporaryDirectory() as folder:
        tree = locked_tree(Path(folder))
        document = plan_for_source(request, source, tree)
        if coordinate['source_sha'] != source['revision']:
            raise ValueError('the native receipt has another source')
        members = download(coordinate, SELECTION, OUTPUTS | {'receipt.json'})
        receipt = verify_receipt(document, members, coordinate['run_id'], coordinate['run_attempt'], fetch_reference(document, tree), tree)
    return receipt, hashlib.sha256(members['receipt.json']).hexdigest()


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


def marker_path(ledger, document):
    """The record that this source has a result for these locked files."""
    return ledger / f"nvfp4-lora-native-{quant.plan_sha256(document['files'])}-{document['source']['revision']}.json"


def used_up(marker, run):
    """Whether this run created the marker. Another run may have created it first."""
    return marker.exists() and json.loads(marker.read_bytes()) == run


def unused(marker):
    if marker.exists():
        raise ValueError('this source already has a native result, and running it again does not change it (section 11)')


def has_result(out):
    """The run graded a value, the accumulation test failed, or a kind had no required place.

    Any other run may be repeated, also one that left no readable table of the accumulation test.
    """
    if any((out / name).exists() for name in ('graded.json', 'missing.json')):
        return True
    try:
        return json.loads((out / 'rounding.json').read_bytes())['failures'] != []
    except (OSError, ValueError, KeyError, TypeError):
        return False


def repeat(out, marker, run, stage):
    if has_result(out) and not marker.exists():
        write(marker, run)
    return dict(stage=stage, graded=(out / 'graded.json').exists(), kinds_missing=(out / 'missing.json').exists(),
                marker_created=used_up(marker, run), may_repeat=not marker.exists())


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
    marker = marker_path(custody.parent(os.environ), document)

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
        tree = locked_tree(work / 'locked')
        reference_sha = fetch_reference(document, tree)
        write_bytes(out / 'plan.json', canonical(document))
        snapshot = snapshots.stage(document['staged_model'])
        probe = work / 'probe-operands'
        ready = method(tree, 'prepare', document=document, full=str(work / 'full-adapter'), probe=str(probe))
        adapters = ready['adapters']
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
        for stage in ADAPTERS:
            output, native_file = work / stage, work / f'{stage}-native-plan.json'
            output.mkdir()
            write(native_file, ready['plans'][stage])
            values = dict(PLAN=native_file, ADAPTER=stage, MODEL=snapshot, ADAPTER_PATH=adapters[stage], OUTPUT=output, PROBE=probe)
            captures[stage] = output / 'capture'
            test(stage, {ENVIRONMENT + key: str(value) for key, value in values.items()}, dict(model=str(snapshot), adapter=adapters[stage]))
            shutil.copyfile(output / 'runtime.json', out / f'{stage}.runtime.json')
            verify_runtime(document, stage, out, tree)
        stage = 'grading'
        captures['probe'] = work / 'fixture/probe'
        write(work / 'paths.json', dict(snapshot=str(snapshot), adapters=adapters,
                                        captures={key: str(value) for key, value in captures.items()}, marker=str(marker), run=run))
        argv = grading_argv(sys.executable, *map(str, (ROOT / METHOD, tree, out / 'plan.json', work / 'paths.json', out)))
        supervision = supervise('grading', argv, grading_environment())
        if (out / 'missing.json').exists():
            raise ValueError('no required place, nothing was graded: ' + '; '.join(json.loads((out / 'missing.json').read_bytes())))
        if not used_up(marker, run):
            raise ValueError('the child graded values without its marker')
        quant.verify_source_bytes(snapshot, document['staged_model'], runner_hub_cache({}).resolve())
        method(tree, 'verify_full', full=adapters['full'])
        if plan(request, source) != document or any(digest(Path(value['executable'])) != binaries[key] for key, value in compiled.items()):
            raise ValueError('the source or a compiled test changed during execution')
        members = {name: (out / name).read_bytes() for name in OUTPUTS}
        result = judge(document, out, tree)
        write(out / 'receipt.json', dict(
            schema=SCHEMA, plan=document, plan_sha256=quant.plan_sha256(document), run_id=run_id, run_attempt=attempt,
            reference_receipt_sha256=reference_sha, files={name: hashlib.sha256(data).hexdigest() for name, data in members.items()}, **result,
            toolchain=toolchain, discovery=discovery, stages=stages, grading=dict(argv=argv, supervision=supervision)))
        method(tree, 'keep_refused', failures=result['failures'], captures={key: str(value) for key, value in captures.items()}, out=str(out))
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            stream.write(summary(result))
        members['receipt.json'] = (out / 'receipt.json').read_bytes()
        verify_receipt(document, members, run_id, attempt, reference_sha, tree)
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
        for path in [*captures.values(), work / 'full-adapter', work / 'probe-operands', work / 'locked']:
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
