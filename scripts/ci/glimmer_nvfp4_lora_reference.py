"""Plan and supervise the one reference run of the NVFP4 LoRA layer check, or its rehearsal (SW-7687).

A rehearsal runs the same code on random weights. The reference run needs the committed lock file and a passed rehearsal of
the same files, and it happens once for each version of the document.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapter_reference as adapter, glimmer_nvfp4_lora as tables
from scripts.ci import glimmer_pass_rules_rows as custody, glimmer_quant_native as guard
from scripts.ci import glimmer_quant_reference as quant, glimmer_reference as bf16
from scripts.ci.model_inference_proofs import RUNNERS, owned_output, repository_identity
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = 'glimmer-nvfp4-lora-reference'
CALLER, FIELD = quant.CALLER_WORKFLOW, 'glimmer_qualification_request'
WORKFLOW = f'.github/workflows/{SELECTION}.yml'
CHILD = 'scripts/ci/glimmer_nvfp4_lora_model.py'
OWN = (tables.DOCUMENT, WORKFLOW, CHILD, 'scripts/ci/glimmer_nvfp4_lora.py', 'scripts/ci/glimmer_nvfp4_lora_steps.py',
       'scripts/ci/glimmer_nvfp4_lora_reference.py', 'scripts/tests/test_glimmer_nvfp4_lora.py',
       'crates/llm/candle-llm/tests/nvfp4_gemv.rs')
# Everything the job computes with, reads or is guarded by. A test compares this with the imports and the files it opens.
CLOSURE = tuple(dict.fromkeys((
    *OWN, *(f'scripts/ci/{name}.py' for name in (
        'glimmer_w4a8_steps', 'glimmer_w4a8_components', 'glimmer_quant_native', 'glimmer_pass_rules_rows',
        'model_proof_inputs')),
    'scripts/ci/model-input-readers.json', bf16.MODEL_FILES, *adapter.CLOSURE, *quant.CLOSURE, *bf16.CLOSURE)))
LOCK = ROOT / 'crates/llm/testdata/glimmer/nvfp4_lora_layers_v1.lock.json'
FIELDS = {'selection', 'source_sha', 'gpu', 'download_missing', 'rehearsal'}
DEADLINE = 7200


def exact_request(request, source):
    if (not isinstance(request, dict) or set(request) != FIELDS or request['selection'] != SELECTION
            or not isinstance(source, str) or not re.fullmatch('[0-9a-f]{40}', source) or request['source_sha'] != source
            or type(request['gpu']) is not int or request['gpu'] not in (0, 1) or request['download_missing'] is not True
            or type(request['rehearsal']) is not bool):
        raise ValueError('an NVFP4 LoRA reference requires an exact source, GPU and rehearsal flag')
    uuid, = [card for card, index in REGISTERED_CUDA_CARDS.items() if index == request['gpu']]
    return dict(bf16.POLICY, cudaDeviceUuid=uuid, deadlineSeconds=DEADLINE)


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
        raise ValueError('an NVFP4 LoRA reference requires the registered queued manual caller')
    return dict(call=call, queue=group, field=quant.mapping_block(text, f'      {FIELD}:'))


def closure():
    files = {name: digest(ROOT / name) for name in CLOSURE}
    files.update({f'{quant.DATA}peft/nvfp4/{name}': digest(ROOT / quant.DATA / 'peft/nvfp4' / name) for name in tables.fmt.FILES})
    files[f'{CALLER}#{SELECTION}'] = quant.plan_sha256(caller_route((ROOT / CALLER).read_text(encoding='utf-8')))
    return files


def require_lock(request, files):
    """The document and the code were reviewed and locked together. A rehearsal judges nothing and needs no lock."""
    if request['rehearsal']:
        return
    if not LOCK.is_file() or json.loads(LOCK.read_bytes()) != dict(files=files):
        raise ValueError('the document and its code are not locked in this form')


def marker_path(ledger, files):
    return ledger / f'nvfp4-lora-reference-{files[tables.DOCUMENT]}.json'


def rehearsal_path(ledger, files):
    return ledger / f'nvfp4-lora-rehearsal-{quant.plan_sha256(files)}.json'


def unused(request, ledger, files, work):
    """The marker that the child creates before it grades the first model value. A rehearsal uses a throwaway one."""
    if request['rehearsal']:
        return work / 'marker.json'
    marker = marker_path(ledger, files)
    if marker.exists():
        raise ValueError('the one reference run of this document is used up')
    return marker


def used_up(marker, run):
    """Whether this run created the marker. Another run may have created it first."""
    return marker is not None and marker.exists() and json.loads(marker.read_bytes()) == run


def require_every_kind(out):
    """Stop if the child found a kind of broken version without a required place. It then graded nothing."""
    path = out / 'missing.json'
    if path.exists():
        raise ValueError('no required place, nothing was graded: ' + '; '.join(json.loads(path.read_bytes())))


def repeat(request, out, ledger, files, marker, run):
    """Section 9: whether this run may be repeated. The same operands leave the same kinds without a required place.

    The marker of another run forbids it too, whether that run ended before this one started or won the race.
    """
    kinds, spent = (out / 'missing.json').exists(), marker_path(ledger, files).exists()
    return dict(rehearsal=request['rehearsal'], marker_created=used_up(marker, run), marker_exists=spent, kinds_missing=kinds,
                may_repeat=request['rehearsal'] or not (spent or kinds))


def plan(request, source):
    policy = exact_request(request, source)
    files = closure()
    require_lock(request, files)
    manifest = json.loads((ROOT / bf16.MODEL_FILES).read_bytes())
    fmt = tables.fmt
    factors = fmt.binding(tables.BUILD, tables.BUILD, fmt.FIXTURE_DIGESTS[tables.BUILD], manifest)
    quant.validate_inputs()
    return dict(schema=SELECTION + '-plan-v1', source=repository_identity(source), request=request, policy=policy,
                runner=RUNNERS['candle-cuda'], files=files, model=fmt.model_for(tables.BUILD, manifest),
                bf16_model=bf16.pinned_build(manifest), adapter=factors['adapter_digest'], full_adapter=tables.FULL_DIGEST)


def require_caller(env, request, source):
    ref = env.get('GITHUB_REF', '')
    if (env.get('GITHUB_ACTIONS') != 'true' or env.get('GITHUB_EVENT_NAME') != 'workflow_dispatch'
            or env.get('GITHUB_REPOSITORY', '').lower() != 'sceneworks/inference' or env.get('GITHUB_SHA') != source
            or env.get('GITHUB_WORKFLOW_SHA') != source or not ref.startswith(('refs/heads/', 'refs/tags/'))
            or env.get('GITHUB_WORKFLOW_REF') != f'SceneWorks/inference/{CALLER}@{ref}'):
        raise ValueError('an NVFP4 LoRA reference requires the exact registered manual caller')
    event = json.loads(Path(env['GITHUB_EVENT_PATH']).read_bytes())['inputs']
    if event.get('profile') != SELECTION or canonical(json.loads(event[FIELD])) != canonical(request):
        raise ValueError('NVFP4 LoRA caller profile or request differs')


def checkout(env, root, cwd):
    run, attempt = env.get('GITHUB_RUN_ID', ''), env.get('GITHUB_RUN_ATTEMPT', '')
    name = f'glimmer-nvfp4-lora-src-{run}-{attempt}'
    expected = Path(env['GITHUB_WORKSPACE']).resolve(strict=True) / name
    if (not all(re.fullmatch('[1-9][0-9]*', value) for value in (run, attempt))
            or env.get('MODEL_PROOF_RUNNER_ENVIRONMENT') != 'self-hosted' or env.get('GLIMMER_NVFP4_LORA_CWD') != name
            or expected.resolve(strict=True) != expected or root.resolve() != expected or cwd.resolve() != expected):
        raise ValueError('an NVFP4 LoRA reference requires an isolated self-hosted run-attempt checkout')
    return int(run), int(attempt)


def verify_execution(document, device, supervision, argv):
    guard.verify_supervision(document, supervision, argv)
    policy, passes = document['policy'], 2*sum(len(tables.frozen(name)) for name in tables.ADAPTERS)
    memory = [device['allocated_after_load_bytes'], device['peak_allocated_bytes'], device['peak_reserved_bytes'],
              min(policy['childGpuCapBytes'], device['total_bytes'])]
    if ([device[key] for key in ('uuid', 'ordinal', 'visible', 'torch', 'passes')]
            != [policy['cudaDeviceUuid'], 0, 1, '2.11.0+cu130', passes]
            or not document['request']['rehearsal'] and device['tensor_count'] != document['model']['tensor_count']
            or any(type(value) is not int for value in memory) or not 0 < memory[0] or memory != sorted(memory)):
        raise ValueError('the NVFP4 LoRA reference lacks the exact device, pass count or allocator evidence')


def blockers(request, found):
    """Random weights may hide a broken version, so only a refused correct step fails a rehearsal."""
    return [line for line in found if line.startswith(('native ', 'reference '))] if request['rehearsal'] else found


def summary(request, found, exempt):
    title = 'REHEARSAL on random weights' if request['rehearsal'] else 'Reference run'
    lines = [f"## {title}: {'rejected' if blockers(request, found) else 'passed'}", '', f'{len(found)} failures, {len(exempt)} exempt places.', '']
    lines += ['| Adapter | Broken version | Places that must refuse | Exempt, refused anyway | Exempt, accepted |', '| --- | --- | --- | --- | --- |']
    lines += [f"| {adapter} | {name} | {' | '.join(map(str, row))} |"
              for adapter, rows in tables.exemptions(exempt).items() for name, row in rows.items()]
    return '\n'.join([*lines, '', *(f'- {line}' for line in found[:50]), ''])


def execute(document):
    request, source = document['request'], document['source']['revision']
    require_caller(os.environ, request, source)
    run_id, attempt = checkout(os.environ, ROOT, Path.cwd())
    if os.name != 'nt' or os.environ.get('GLIMMER_NVFP4_LORA_PLAN_SHA256') != quant.plan_sha256(document):
        raise ValueError('Windows CUDA plan differs from the hosted metadata plan')
    temp = Path(os.environ['RUNNER_TEMP'])
    work = owned_output(temp / f'glimmer-nvfp4-lora-work-{run_id}-{attempt}', temp)
    out = owned_output(temp / f'{SELECTION}-{run_id}-{attempt}', temp)
    ledger, files, marker = custody.parent(os.environ), document['files'], None
    rehearsed = rehearsal_path(ledger, files)
    run = dict(source=source, run_id=run_id, run_attempt=attempt)
    try:
        marker = unused(request, ledger, files, work)
        if request['rehearsal']:
            rehearsed.unlink(missing_ok=True)
        elif not rehearsed.exists():
            raise ValueError('the reference run needs a passed rehearsal of the same files')
        snapshot = None if request['rehearsal'] else quant.stage(document['model'])
        write(work / 'plan.json', document)
        write(work / 'policy.json', document['policy'])
        write(work / 'paths.json', dict(snapshot=snapshot and str(snapshot), marker=str(marker), run=run))
        env = offline_environment()
        for key in ('HF_TOKEN_PATH', 'HF_HOME', 'HF_MODULES_CACHE', 'HF_HUB_CACHE', 'PYTORCH_NO_CUDA_MEMORY_CACHING',
                    'PYTORCH_CUDA_ALLOC_CONF', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
            env.pop(key, None)
        env.update(PYTORCH_ALLOC_CONF='backend:native', CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0')
        argv = [sys.executable, '-I', str(ROOT / CHILD), str(work / 'plan.json'), str(work / 'paths.json'), str(out)]
        supervision = guarded(argv, 'candle-cuda', load_policy(work / 'policy.json'), work, env, label='nvfp4-lora')
        require_every_kind(out)
        device, report = (json.loads((out / name).read_bytes()) for name in ('device.json', 'report.json'))
        verify_execution(document, device, supervision, argv)
        if not used_up(marker, run):
            raise ValueError('the child graded values without its marker')
        if snapshot is not None:
            quant.verify_source_bytes(snapshot, document['model'], runner_hub_cache({}).resolve())
        if plan(request, source) != document:
            raise ValueError('the NVFP4 LoRA source changed during execution')
        found, exempt = tables.verdict(report['places'])
        if [line for line in found if line.startswith(tables.UNMET)] != [tables.UNMET + kind for kind in report['missing']]:
            raise ValueError('the operands and the verdict disagree about the required places')
        write(out / 'receipt.json', dict(
            schema=tables.SCHEMA, plan=document, plan_sha256=quant.plan_sha256(document), run_id=run_id, run_attempt=attempt,
            rehearsal=request['rehearsal'], accepted=not blockers(request, found), failures=found, exempt=exempt,
            exempt_places=tables.exemptions(exempt), device=device, supervision=supervision,
            argv=argv, report_sha256=digest(out / 'report.json')))
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            stream.write(summary(request, found, exempt))
        if wrong := blockers(request, found):
            raise ValueError(f'the check failed {len(wrong)} times: {wrong[0]}')
        if request['rehearsal']:
            write(rehearsed, run)
    except Exception as error:
        failure = out / 'unaccepted.json'
        coordinate = f'{source}/{run_id}/{attempt}'
        if isinstance(error, SupervisionError):
            write_unaccepted_record(failure, kind=SELECTION, coordinate=coordinate, error=error)
        else:
            write(failure, dict(accepted=False, kind=SELECTION, coordinate=coordinate, failure=type(error).__name__, message=str(error)[:2000]))
        write(out / 'repeat.json', repeat(request, out, ledger, files, marker, run))
        raise
    finally:
        for name in ('capture', 'full-adapter'):
            shutil.rmtree(out / name, ignore_errors=True)
        for path in work.glob('nvfp4-lora.*.log'):
            print(path.read_text(encoding='utf-8', errors='replace')[-8000:])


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
