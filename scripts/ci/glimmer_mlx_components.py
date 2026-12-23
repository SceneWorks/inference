"""Guarded MLX tool predictor diagnostics. No model or raw hidden states are published."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci import glimmer_reference_artifact as bf16, model_inference_proofs as native
from scripts.ci import glimmer_w4a8_components as shared
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-w4a8-components-mlx-v1'
SCHEMA = 'glimmer-mlx-w4a8-tool-components-v1'
SCRIPT = 'scripts/ci/glimmer_mlx_components.py'
SOURCES = (SCRIPT, shared.SCRIPT, 'crates/layers/mlx-layers/src/glimmer_int4.rs',
           'crates/llm/mlx-llm/src/models/llama.rs',
           'crates/llm/mlx-llm/src/models/llama/glimmer_components.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/packed.rs')
TAP = 'tool.tap37.native.f32le'
WIDTH = shared.WIDTHS['tap']
ROWS = 6
RESIDUALS = ('input', 'post_attn', 'residual', 'post_ff')
ADDS = 'residuals.f32le'
METRICS = {k: v for k, v in shared.WIDTHS.items() if k not in ('input', 'codes', 'scale')}
for output, (_, src) in shared.PROJECTIONS.items():
    METRICS[output + '.codes'] = shared.WIDTHS[src]
    METRICS[output + '.scale'] = 1


def diagnostic_archive(plan, earlier, size, profile):
    """Authenticate a previous diagnostic-only result and its original plan."""
    if earlier['run_attempt'] != 1:
        raise ValueError('wrong previous MLX diagnostic attempt')
    from scripts.ci import glimmer_quant_native as n, glimmer_native as g
    source, rid, aid = (earlier[k] for k in ('source_sha', 'run_id', 'artifact_id'))
    run = n.bf16.api(f'runs/{rid}/attempts/1')
    job = n.bf16.api(f'jobs/{earlier["job_id"]}')
    item = n.bf16.api(f'artifacts/{aid}')
    if (run['id'] != rid or run['event'] != 'workflow_dispatch' or run['path'] != n.CALLER
            or run['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or any((a['head_sha'], a['run_attempt'], a['status'], a['conclusion']) != (source, 1, 'completed', 'success')
                   for a in (run, job)) or job['id'] != earlier['job_id'] or job['run_id'] != rid
            or job['labels'] != plan['runner'] or item['id'] != aid or item['expired'] is not False
            or item['name'] != f'{profile}-{source}-{rid}-1'
            or item['workflow_run']['id'] != rid or item['workflow_run']['head_sha'] != source
            or item['size_in_bytes'] != size or item['digest'] != 'sha256:' + earlier['artifact_sha256']):
        raise ValueError('wrong prior MLX diagnostic job or artifact')
    raw = g.archive_bytes(aid, limit=size)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != earlier['artifact_sha256']:
        raise ValueError('wrong prior MLX archive')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if (sorted(z.namelist()) != ['diagnostic.json', 'plan.json']
                or sum(f.file_size for f in z.infolist()) > 2 << 20):
            raise ValueError('wrong MLX archive inventory')
        body, original = z.read('diagnostic.json'), z.read('plan.json')
    if (hashlib.sha256(body).hexdigest() != earlier['diagnostic_sha256']
            or hashlib.sha256(original).hexdigest() != earlier['plan_sha256']):
        raise ValueError('wrong prior MLX bytes')
    return json.loads(body), json.loads(original)


def failed_archive(plan, earlier, size, profile, *, sidecar=False):
    """The failed run published logs only. Authenticate the failure, never use it as an oracle."""
    if earlier['run_attempt'] != 1:
        raise ValueError('wrong original native attempt')
    run, job, item = (bf16.api(f'runs/{earlier["run_id"]}/attempts/1'),
                      bf16.api(f'jobs/{earlier["job_id"]}'), bf16.api(f'artifacts/{earlier["artifact_id"]}'))
    rid, source = earlier['run_id'], earlier['source_sha']
    if (run['id'] != rid or run['event'] != 'workflow_dispatch' or run['path'] != '.github/workflows/real-weights.yml'
            or run['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or any((s['head_sha'], s['run_attempt'], s['status'], s['conclusion']) != (source, 1, 'completed', 'failure')
                   for s in (run, job)) or job['id'] != earlier['job_id'] or job['run_id'] != rid
            or job['labels'] != plan['runner'] or item['id'] != earlier['artifact_id'] or item['expired'] is not False
            or item['name'] != f'{profile}-diagnostic-{source}-{rid}-1'
            or item['workflow_run']['id'] != rid or item['workflow_run']['head_sha'] != source
            or item['size_in_bytes'] != size or item['digest'] != 'sha256:' + earlier['artifact_sha256']):
        raise ValueError('wrong original failed native MLX job or artifact')
    raw = bf16.api(f'artifacts/{item["id"]}/zip', archive=True)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != earlier['artifact_sha256']:
        raise ValueError('original MLX diagnostic changed')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        expected = {'unaccepted.json'} | {stage + '.' + suffix for stage in ('discovery', 'body')
                                          for suffix in ('stdout.log', 'stderr.log', 'events.jsonl')}
        if sidecar:
            expected.add('unaccepted.json.sha256')
        if (set(archive.namelist()) != expected or len(archive.infolist()) != len(expected)
                or sum(item.file_size for item in archive.infolist()) > 4 * 1024**2):
            raise ValueError('wrong prior native log inventory')
        raw = archive.read('unaccepted.json')
        if sidecar and archive.read('unaccepted.json.sha256') != (hashlib.sha256(raw).hexdigest()+'  unaccepted.json\n').encode():
            raise ValueError('wrong prior native refusal hash')
        text = (archive.read('body.stdout.log') + b'\n' + archive.read('body.stderr.log')).decode()
    return job, json.loads(raw), text


def verify_failed_run(plan, earlier, size, matrix):
    job, prior, text = failed_archive(plan, earlier, size, 'glimmer-quant-native')
    refusal = dict(accepted=False, failure='ValueError', kind='glimmer-quant-native',
                   run_attempt=1, run_id=earlier['run_id'], source_sha=earlier['source_sha'])
    if canonical(prior) != canonical(refusal):
        raise ValueError('wrong original refusal')
    native.verify_execution(plan['proof'], text)
    mark = f"ValueError: {matrix} native row 0: max_abs {earlier['max_abs']} > {earlier['limit']}"
    logs = bf16.api(f'jobs/{job["id"]}/logs', archive=True)
    if logs.count(mark.encode()) != 1:
        raise ValueError('wrong original native error or limit')
    return job, text, logs


def validate_request(request):
    if (request['policy'] != POLICY or request['backend'] != 'mlx' or request['build'] != 'int4'
            or request['mode'] != 'w4a8-bf16kv' or request['layer_residency'] != 'resident'
            or request['offload_policy'] != 'resident'):
        raise ValueError('MLX tool diagnostic requires resident INT4 W4A8 BF16KV')


def case():
    frozen = shared.cases()['tool']
    if (len(frozen['input_ids']) != 724 or len(frozen['forced_ids']) != ROWS - 1 or frozen['media']
            or frozen['position_ids'] != list(range(729))):
        raise ValueError('unexpected frozen tool geometry')
    return frozen


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)


def verify_scratch(root):
    sizes = {'runtime.json': 16384, 'components.json': 65536, TAP: ROWS * WIDTH * 4, ADDS: 4 * WIDTH * 4}
    if (linked(root) or not root.is_dir() or {p.name for p in root.iterdir()} != sizes.keys()
            or any(linked(p) or not p.is_file() or p.stat().st_nlink != 1 or not 0 < p.stat().st_size <= sizes[p.name]
                   for p in root.iterdir()) or any((root / name).stat().st_size != sizes[name] for name in (TAP, ADDS))):
        raise ValueError('wrong MLX tool diagnostic scratch inventory')
    verify_runtime_fields(root)
    return verify_trace(root, TAP, ('tool', 37, 723, 724), METRICS)


def verify_arm_files(root, files, arms, cap):
    names = {'runtime.json'} | {name.split('/')[0] for name in files}
    for folder in ('', *arms):
        path = root / folder
        expected = names if not folder else {n.split('/')[1] for n in files if n.startswith(folder + '/')}
        if linked(path) or not path.is_dir() or {p.name for p in path.iterdir()} != expected:
            raise ValueError('wrong MLX diagnostic inventory')
    for name, size in (files | {'runtime.json': None}).items():
        p = root / name
        if (linked(p) or not p.is_file() or p.stat().st_nlink != 1
                or not (0 < p.stat().st_size <= 16384 if size is None else p.stat().st_size == size)):
            raise ValueError('wrong MLX diagnostic file or size')
    if sum(files.values()) + 16384 > cap:
        raise ValueError('MLX diagnostic scratch exceeds cap')


def verify_runtime_fields(root):
    runtime = artifact.read_json(root / 'runtime.json')
    if set(runtime) != {'build', 'mode', 'repo', 'revision', 'load_required_bytes', 'working_room_bytes',
                        'peak_allocated_bytes', 'config_sha256', 'device', 'local_kv', 'global_kv',
                        'activation', 'layer_residency', 'offload_policy'}:
        raise ValueError('unexpected MLX diagnostic runtime fields')


def verify_trace(root, tap, geometry, metrics):
    data = artifact.read_json(root / 'components.json')
    if (set(data) != {'case', 'layer', 'position', 'kv_rows', 'input_sha256', 'key_sha256', 'value_sha256', 'metrics'}
            or (data['case'], data['layer'], data['position'], data['kv_rows']) != geometry
            or not all(digest(data[k]) for k in ('input_sha256', 'key_sha256', 'value_sha256'))
            or data['metrics'].keys() != metrics.keys()):
        raise ValueError('unexpected MLX tool cache, layer or metric inventory')
    for key, width in metrics.items():
        row = data['metrics'][key]
        if (set(row) != {'elements', 'channel', 'different', 'max_abs', 'rmse', 'actual', 'host',
                        'actual_sha256', 'host_sha256'}
                or not all(type(row[k]) is int for k in ('elements', 'channel', 'different'))
                or row['elements'] != width or not 0 <= row['channel'] < width or not 0 <= row['different'] <= width
                or not all(digest(row[k]) for k in ('actual_sha256', 'host_sha256'))
                or not all(type(row[k]) in (int, float) and math.isfinite(row[k])
                           for k in ('max_abs', 'rmse', 'actual', 'host'))
                or not 0 <= row['rmse'] <= row['max_abs']
                or (row['different'] == 0) != (row['max_abs'] == 0)
                or abs(row['actual'] - row['host']) != row['max_abs']):
            raise ValueError('invalid MLX tool component metrics: ' + key)
    if hashlib.sha256((root / tap).read_bytes()[:4 * WIDTH]).hexdigest() != data['metrics']['tap']['actual_sha256']:
        raise ValueError('observed block output differs from native tool predictor tap')
    with (root / ADDS).open('rb') as stream:
        for name in RESIDUALS:
            expected = data['input_sha256'] if name == 'input' else data['metrics'][name]['actual_sha256']
            if hashlib.sha256(stream.read(WIDTH * 4)).hexdigest() != expected:
                raise ValueError('wrong MLX residual witness: ' + name)
    return data


def comparison(plan, plan_sha, quant_root, scratch):
    validate_request(plan['request'])
    data = verify_scratch(scratch)
    frozen = case()
    record = artifact.matrix_record(quant_root, frozen, 'tap37', [ROWS, WIDTH], None)
    primary = quant_root / record['file']
    with (scratch / TAP).open('rb') as a, primary.open('rb') as b:
        values, reference = artifact.row(a, WIDTH), artifact.row(b, WIDTH)
    errors = dict(zip(artifact.METRICS, artifact.distances(reference, values)[0], strict=True))
    index = max(range(WIDTH), key=lambda i: abs(reference[i] - values[i]))
    with (scratch / ADDS).open('rb') as stream:
        residual = {name: artifact.row(stream, WIDTH)[index] for name in RESIDUALS}
    return dict(schema=SCHEMA, residual=residual, accepted=False, plan_sha256=plan_sha, comparator='scalar-f32-same-input',
                case_sha256=hashlib.sha256(canonical(frozen)).hexdigest(),
                tap_sha256=artifact.file_digest(scratch / TAP), reference_sha256=record['sha256'],
                errors=errors, limits=record['limits'], channel=index, actual=values[index], expected=reference[index],
                observed=data)


def verify_report(plan, report, plan_sha, quant_root, scratch):
    if canonical(report) != canonical(comparison(plan, plan_sha, quant_root, scratch)):
        raise ValueError('MLX tool diagnostic differs from sealed predictor and scratch')


def guarded_comparison(plan_path, snapshot, quant_root, scratch, report_path, compare):
    from scripts.ci import glimmer_quant_native as native
    plan = artifact.read_json(plan_path)
    req = plan['request']
    source = req['source_sha']
    native.require_caller(os.environ, req, source)
    run, attempt = native.require_checkout(plan, os.environ)
    root = Path(os.environ['RUNNER_TEMP'])
    work = root / f'glimmer-quant-native-work-{run}-{attempt}'
    plan_sha = hashlib.sha256(canonical(plan)).hexdigest()
    if (sys.platform != 'darwin' or plan != native.plan(req, source)
            or plan_sha != os.environ['GLIMMER_QUANT_NATIVE_PLAN_SHA256']
            or plan_path != root / f'glimmer-quant-native-{run}-{attempt}' / 'plan.json'
            or (quant_root, scratch, report_path) != (work / 'quant-reference', work / 'rows', work / 'comparison.json')):
        raise ValueError('wrong MLX diagnostic source, request or owner')
    # The registered controller re-verifies the snapshot, both reference digests
    # and the guarded binary before and after this bounded comparison.
    result = compare(plan, plan_sha, quant_root, scratch)
    with report_path.open('xb') as out:
        out.write(canonical(result))


def main(plan_path, snapshot, quant_root, scratch, report_path):
    guarded_comparison(plan_path, snapshot, quant_root, scratch, report_path, comparison)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
