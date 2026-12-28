"""Manual W4A16 projection controls on a frozen tool prompt; never qualifies a model."""
from __future__ import annotations

from array import array
import hashlib
import io
import math
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci import glimmer_reference_artifact as actions
from scripts.ci import glimmer_w4a8_components as shared
from scripts.ci.model_inference_proofs import linked
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-w4a16-components-v1'
SCRIPT = 'scripts/ci/glimmer_w4a16_components.py'
SOURCES = tuple(dict.fromkeys((*shared.SOURCES, SCRIPT,
    'crates/layers/candle-layers/src/glimmer_int4.rs',
    'crates/contracts/core-llm/src/glimmer/int4.rs',
    'crates/llm/candle-llm/src/models/llama.rs',
    'crates/llm/candle-llm/src/models/glimmer_source.rs',
    'crates/llm/candle-llm/src/models/llama/glimmer_rms.rs',
    'crates/llm/candle-llm/src/device.rs',
    'crates/media/candle-gen/vendor/candle-core/src/cuda_backend/mod.rs',
    'crates/llm/candle-llm/src/primitives/attention.rs',
    'crates/llm/candle-llm/src/primitives/rope.rs',
    'crates/llm/candle-llm/src/primitives/kv_cache.rs',
    'crates/layers/candle-layers/src/attention.rs')))
POLICY = 'glimmer-w4a16-components-gpu0-v1'
POLICIES = {POLICY: shared.POLICIES['glimmer-w4a8-components-gpu0-v1']}
ARMS = ('stock', 'f32-native-tiles', 'f32-reference-tiles')
HIDDEN, VOCAB, LAYERS, PREDICTORS = 6656, 202048, 52, 6
TILE = (4 * 1024 * 1024) // HIDDEN
WITNESSES = {'gate0': 'model.language_model.layers.0.mlp.gate_proj',
             'q13': 'model.language_model.layers.13.self_attn.q_proj'}
MAX_SCRATCH = 48 << 20
MAX_REPORT = 2 << 20
PRIOR = dict(run_id=51380485257, run_attempt=1, artifact_id=17686592939,
             artifact_sha256='017acf22e9cf0a5ba99626d9723b5e9fcab0f5f7dcfb7fce48eb9f858a2baef7',
             source_sha='31d4c63314ec3805638a58a6a3c802c3b33647d3')
PRIOR_JOB = 158749896441
MISS = 'tool.tap13 native row 1: max_abs 1.0 > 0.6930999755859375'
PRIOR_PLAN_SHA256 = '702b304b805268e27e086384a3fde307f6793223c7989d40752dccf9fad06925'
PRIOR_JOB_LOG_BYTES = 116478
PRIOR_JOB_LOG_SHA256 = 'e16c06a36e9de6d88a5f6a9071de15fe5d4685649f276200edb16baa6e59be43'
PRIOR_ASSERTION = dict(job_id=PRIOR_JOB, plan_sha256=PRIOR_PLAN_SHA256,
                       log_bytes=PRIOR_JOB_LOG_BYTES, log_sha256=PRIOR_JOB_LOG_SHA256,
                       assertion_sha256=hashlib.sha256(('ValueError: '+MISS).encode()).hexdigest())
REFERENCES = {
    'bf16_reference': dict(run_id=51218531251, run_attempt=1, artifact_id=17614912489,
                           artifact_sha256='514acfe85f7710fb7de0cff2d810ecc099db6842194e04c2994722734c5ecfe5',
                           source_sha='b8025f7f5ead38930859bd1f0ae575ce833af110'),
    'quant_reference': dict(run_id=51236022362, run_attempt=1, artifact_id=17624956830,
                            artifact_sha256='ceea8b4703dd1df44b89ed81ab0e679243eb4eb285fedbd102ad33b5f3491af0',
                            source_sha='a4e510aa24d74e8b14cc9a9db7ab29c5624908ef'),
}


def request(source):
    return dict(selection='glimmer-quant-native', source_sha=source, backend='candle-cuda', policy=POLICY,
                build='int4', mode='w4a16-bf16kv', download_missing=True,
                layer_residency='resident', offload_policy='resident', **REFERENCES)


def validate_request(value):
    if value != request(value['source_sha']):
        raise ValueError('W4A16 diagnostic requires the frozen resident GPU0 INT4 reference pair')


def case():
    value, = [item for item in artifact.cases() if item['name'] == 'tool']
    if (len(value['input_ids']) != 724 or len(value['forced_ids']) != 5 or value['media']
            or value['position_ids'] != list(range(729))):
        raise ValueError('tool fixture geometry changed')
    return value


def inventory():
    files = {f'{arm}/predictor.{i}': 2 * PREDICTORS * HIDDEN for arm in ARMS for i in range(LAYERS)}
    files.update({f'{arm}/{key}.f32le': 4 * math.prod(shape)
                  for arm in ARMS for key, shape in artifact.matrix_shapes(case()).items()})
    for name in WITNESSES:
        files.update({f'stock/{name}.{key}': size for key, size in
                      [('input', HIDDEN * 2), ('weight', TILE * HIDDEN * 2),
                       ('stock', TILE * 2), ('candidate', TILE * 2)]})
    if sum(files.values()) + 16384 > MAX_SCRATCH:
        raise ValueError('W4A16 component scratch exceeds cap')
    return files


def verify_scratch(root):
    verify_scratch_for(root, inventory(), ARMS)


def verify_scratch_for(root, expected, arms):
    if linked(root) or {p.name for p in root.iterdir()} != {*arms, 'runtime.json'}:
        raise ValueError('wrong W4A16 scratch root')
    runtime = root / 'runtime.json'
    if linked(runtime) or not runtime.is_file() or runtime.stat().st_nlink != 1 or not 0 < runtime.stat().st_size <= 16384:
        raise ValueError('invalid W4A16 runtime receipt')
    for arm in arms:
        folder = root / arm
        if linked(folder) or not folder.is_dir() or {p.relative_to(root).as_posix() for p in folder.iterdir()} != {k for k in expected if k.startswith(arm+'/')}:
            raise ValueError('wrong W4A16 arm files')
    for name, size in expected.items():
        path = root / name
        if linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size != size:
            raise ValueError('wrong W4A16 scratch tensor size or identity')


def verify_job_log(raw):
    verify_job_log_for(raw, PRIOR, 18911, PRIOR_JOB_LOG_BYTES, PRIOR_JOB_LOG_SHA256, PRIOR_PLAN_SHA256, MISS)


def verify_job_log_for(raw, prior, archive_size, log_size, log_sha, plan_sha, miss):
    mark = ('ValueError: '+miss).encode()
    markers = (mark, f'GLIMMER_QUANT_NATIVE_PLAN_SHA256: {plan_sha}'.encode(),
               f"SHA256 digest of uploaded artifact is {prior['artifact_sha256']}".encode(),
               f"Final size is {archive_size} bytes. Artifact ID is {prior['artifact_id']}".encode())
    if (len(raw) != log_size or hashlib.sha256(raw).hexdigest() != log_sha
            or any(raw.count(value) != 1 for value in markers)
            or sum(line.endswith(mark) for line in raw.splitlines()) != 1):
        raise ValueError('prior W4A16 job log does not bind the original assertion, plan and upload')


def prior_job_log(job_id=PRIOR_JOB, log_size=PRIOR_JOB_LOG_BYTES):
    # The exact completed job has a known small log. Bound the transfer before
    # reading its body, and keep the Actions token off the signed redirect.
    request = urllib.request.Request(f'https://api.github.com/repos/SceneWorks/inference/actions/jobs/{job_id}/logs')
    request.add_unredirected_header('Authorization', 'Bearer '+os.environ['GH_TOKEN'])
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read(log_size+1)


def verify_prior(plan):
    verify_prior_for(plan, PRIOR, PRIOR_JOB, 18911, PRIOR_JOB_LOG_BYTES, PRIOR_JOB_LOG_SHA256, PRIOR_PLAN_SHA256, MISS)


def verify_prior_for(plan, p, job_id, archive_size, log_size, log_sha, plan_sha, miss):
    from scripts.ci import glimmer_quant_native as native

    run = actions.api(f"runs/{p['run_id']}/attempts/{p['run_attempt']}")
    meta = actions.api(f"artifacts/{p['artifact_id']}")
    job = actions.api(f'jobs/{job_id}')
    if ((run['id'], run['run_attempt'], run['head_sha'], run['event'], run['path'], run['status'], run['conclusion'])
            != (p['run_id'], p['run_attempt'], p['source_sha'], 'workflow_dispatch', native.CALLER, 'completed', 'failure')
            or run['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or (job['id'], job['run_id'], job['run_attempt'], job['head_sha'], job['status'], job['conclusion'])
            != (job_id, p['run_id'], p['run_attempt'], p['source_sha'], 'completed', 'failure')
            or job['labels'] != plan['runner']
            or meta['id'] != p['artifact_id'] or meta['size_in_bytes'] != archive_size
            or meta['expired'] is not False or meta['workflow_run']['id'] != p['run_id']
            or meta['workflow_run']['head_sha'] != p['source_sha'] or meta['digest'] != 'sha256:'+p['artifact_sha256']
            or meta['name'] != f"glimmer-quant-native-diagnostic-{p['source_sha']}-{p['run_id']}-{p['run_attempt']}"):
        raise ValueError('prior W4A16 failure identity differs')
    steps = {step['name']: step['conclusion'] for step in job['steps']}
    if (steps.get('Execute exact Candle CUDA proof with independent oracle') != 'failure'
            or steps.get('Retain separate unaccepted native diagnostics') != 'success'):
        raise ValueError('prior W4A16 execution or diagnostic upload differs')
    verify_job_log_for(prior_job_log(job_id, log_size), p, archive_size, log_size, log_sha, plan_sha, miss)
    data = actions.api(f"artifacts/{p['artifact_id']}/zip", archive=True)
    if len(data) != archive_size or len(data) > 1 << 20 or hashlib.sha256(data).hexdigest() != p['artifact_sha256']:
        raise ValueError('wrong prior W4A16 archive')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries = z.infolist()
        names = {'unaccepted.json', 'body.stdout.log', 'body.stderr.log', 'body.events.jsonl',
                 'discovery.stdout.log', 'discovery.stderr.log', 'discovery.events.jsonl'}
        if set(z.namelist()) != names or len(entries) != len(names) or sum(i.file_size for i in entries) > 1 << 20:
            raise ValueError('wrong prior W4A16 diagnostic archive inventory')
        import json
        expected = dict(accepted=False, source_sha=p['source_sha'], run_id=p['run_id'],
                        run_attempt=p['run_attempt'], kind=native.SELECTION, failure='ValueError')
        if json.loads(z.read('unaccepted.json')) != expected:
            raise ValueError('prior failure was not the sealed unaccepted result')
        native.native.verify_discovery(plan['proof'], z.read('discovery.stdout.log').decode())
        text = z.read('body.stdout.log').decode() + '\n' + z.read('body.stderr.log').decode()
        native.native.verify_execution(plan['proof'], text)
        assessment = native.assess_inputs(plan['proof'], text)
        snapshots = {PureWindowsPath(item['absolute_lexical_path']['display']).parent
                     for receipt in assessment['actual_inputs'] if receipt['role'] == 'tokenizer'
                     for item in receipt['items']}
        snapshot, = snapshots
        native.verify_loaded_shards(plan, assessment, str(snapshot))


def compare(torch, got, expected):
    if got.shape != expected.shape or not bool(torch.isfinite(got).all()) or not bool(torch.isfinite(expected).all()):
        raise ValueError('invalid W4A16 diagnostic operand')
    delta = got.float() - expected.float()
    return dict(elements=got.numel(), differing=int((delta != 0).sum()),
                max_abs=float(delta.abs().max()), rmse=float(delta.square().mean().sqrt()))


def report_rows(scratch, quant_root, frozen=None, arms=ARMS, miss=MISS):
    frozen = case() if frozen is None else frozen
    name = frozen['name']
    base = quant_root.parent / 'bf16-reference'
    result = {}
    for arm in arms:
        rows = result[arm] = {}
        for key, shape in artifact.matrix_shapes(frozen).items():
            native = scratch / arm / f'{key}.f32le'
            expected = artifact.matrix_record(quant_root, frozen, key, shape, base)
            metrics = []
            with native.open('rb') as a, (quant_root/f'{name}.{key}.primary.f32le').open('rb') as b:
                for i in range(shape[0]):
                    actual, primary = artifact.row(a, shape[1]), artifact.row(b, shape[1])
                    item = dict(zip(artifact.METRICS, artifact.distances(primary, actual)[0], strict=True))
                    if key == 'logits':
                        required = expected['margins'][i] > 2 * expected['limits']['max_abs']
                        best = max(range(shape[1]), key=lambda j: (actual[j], -j))
                        item['stable_top_id_passed'] = not required or best == expected['top_ids'][i]
                    metrics.append(item)
            try:
                verification = artifact.verify_native_rows(native, quant_root, frozen, key, shape, base)
            except ValueError as err:
                rows[key] = dict(rows=metrics, limits=expected['limits'], error=str(err))
                if key == 'logits':
                    _, _, _, fidelity = artifact.analyze_matrix(native, quant_root/f'{name}.logits.shadow.f32le', shape,
                                                                base/f'{name}.logits.bf16.f32le', frozen['forced_ids'])
                    rows[key]['bf16_fidelity'] = fidelity
            else:
                rows[key] = dict(rows=metrics, limits=expected['limits'], result=verification)
    failures = [entry['error'] for entry in result['stock'].values() if 'error' in entry]
    if not failures or failures[0] != miss:
        raise ValueError('stock W4A16 tool did not reproduce the original first rejection')
    return result


def predictor_digest(path):
    bits = array('H')
    bits.frombytes(path.read_bytes())
    if sys.byteorder != 'little':
        bits.byteswap()
    widened = array('I', (word << 16 for word in bits))
    if sys.byteorder != 'little':
        widened.byteswap()
    return hashlib.sha256(widened.tobytes()).hexdigest()


def verify_metrics(value, count):
    if (set(value) != {'elements', 'differing', 'max_abs', 'rmse'} or value['elements'] != count
            or type(value['differing']) is not int or not 0 <= value['differing'] <= count
            or any(type(value[key]) not in (int, float) or not math.isfinite(value[key]) or value[key] < 0 for key in ('max_abs', 'rmse'))
            or (value['rmse'] > value['max_abs'] and not math.isclose(value['rmse'], value['max_abs'], rel_tol=1e-6))):
        raise ValueError('invalid W4A16 comparison metrics')


def compare_predictors(q, ref, frozen, quant_root, scratch, arms):
    torch = q.torch
    _, predictors, observed = shared.capture_teacher(q, ref, frozen, ())
    for key in artifact.matrix_shapes(frozen):
        if observed[key].tobytes() != (quant_root/f'{frozen["name"]}.{key}.primary.f32le').read_bytes():
            raise ValueError('instrumented independent teacher differs from frozen case rows')
    results = {}
    expected_hashes = {}
    for layer in range(LAYERS):
        expected = predictors[layer]
        expected_hashes[str(layer)] = hashlib.sha256(expected.float().cpu().numpy().tobytes()).hexdigest()
        for arm in arms:
            actual = torch.frombuffer(bytearray((scratch/arm/f'predictor.{layer}').read_bytes()), dtype=torch.bfloat16).reshape(PREDICTORS, HIDDEN).to(q.DEVICE)
            raw = actual.float().cpu().numpy().tobytes()
            if layer in (1, 13, 25, 37, 49) and raw != (scratch/arm/f'tap{layer}.f32le').read_bytes():
                raise ValueError('native traced predictor differs from ordinary tapped output')
            results.setdefault(arm, {})[str(layer)] = dict(sha256=hashlib.sha256(raw).hexdigest(), **compare(torch, actual, expected))
    return results, expected_hashes


def main(plan_path, snapshot, quant_root, scratch, report_path):
    plan, plan_sha, q, uuid, checkpoint = shared.guarded_reference(
        plan_path, snapshot, scratch, POLICIES, validate_request, verify_scratch)
    torch = q.torch
    cfg, weights, scalars, _, _ = checkpoint
    ref = q.QuantReference(cfg, weights, torch.bfloat16, 'int4', 'w4a16-bf16kv', scalars)
    frozen = case()
    with torch.inference_mode():
        results, expected_hashes = compare_predictors(q, ref, frozen, quant_root, scratch, ARMS)
        witnesses = {}
        for name, module in WITNESSES.items():
            def read(key, shape):
                return torch.frombuffer(bytearray((scratch/'stock'/f'{name}.{key}').read_bytes()), dtype=torch.bfloat16).reshape(shape).to(q.DEVICE)
            x = read('input', (1, HIDDEN))
            w = read('weight', (TILE, HIDDEN))
            stock = read('stock', (1, TILE))
            candidate = read('candidate', (1, TILE))
            independent = ref.matrix(module, slice(0, TILE))
            if not torch.equal(w.float(), independent):
                raise ValueError('actual decoded W4A16 weight differs from official source equation')
            exact = q.F.linear(x.float(), independent).bfloat16()
            tiled = q.F.linear(x.float(), ref.matrix(module, slice(0, 1024))).bfloat16()[:, :TILE]
            witnesses[name] = dict(stock_to_source=compare(torch, stock, exact), candidate_to_source=compare(torch, candidate, exact),
                                   stock_to_candidate=compare(torch, stock, candidate), source_native_tile_to_reference_tile=compare(torch, exact, tiled))
    torch.cuda.synchronize()
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, prior=PRIOR, prior_assertion=PRIOR_ASSERTION, first_stock_failure=MISS,
                  device_uuid=uuid, torch=str(torch.__version__), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(), predictor_reference_sha256=expected_hashes,
                  predictors=results, projections=witnesses, original_tool_gates=report_rows(scratch, quant_root),
                  scratch={name: digest(scratch/name) for name in inventory()})
    if len(canonical(report)) > MAX_REPORT:
        raise ValueError('W4A16 comparison report exceeds cap')
    write(report_path, report)


def verify_compact(plan, report, plan_sha, quant_root):
    """Replay the nonqualifying report after the owned private rows are discarded."""
    fields = {'schema', 'accepted', 'plan_sha256', 'prior', 'prior_assertion', 'first_stock_failure', 'device_uuid', 'torch',
              'peak_allocated_bytes', 'peak_reserved_bytes', 'predictor_reference_sha256',
              'predictors', 'projections', 'original_tool_gates', 'scratch'}
    if set(report) != fields or report['accepted'] is not False:
        raise ValueError('wrong W4A16 diagnostic report fields')
    if report['prior_assertion'] != PRIOR_ASSERTION or plan['w4a16_control']['prior_assertion'] != PRIOR_ASSERTION:
        raise ValueError('wrong W4A16 sanitized prior assertion identity')
    if (report['schema'], report['accepted'], report['plan_sha256'], report['prior'], report['first_stock_failure'], report['device_uuid'], report['torch']) != (
            SCHEMA, False, plan_sha, PRIOR, MISS, plan['policy']['cudaDeviceUuid'], '2.11.0+cu130'):
        raise ValueError('wrong W4A16 report identity')
    def sha(value):
        return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None
    if (len(canonical(report)) > MAX_REPORT or set(report['scratch']) != set(inventory())
            or not all(sha(value) for value in report['scratch'].values())):
        raise ValueError('wrong W4A16 report size or scratch digest inventory')
    if (any(type(report[key]) is not int for key in ('peak_allocated_bytes', 'peak_reserved_bytes'))
            or not 0 < report['peak_allocated_bytes'] <= report['peak_reserved_bytes'] <= plan['policy']['childGpuCapBytes']):
        raise ValueError('wrong W4A16 independent memory evidence')
    if set(report['predictors']) != set(ARMS) or set(report['projections']) != set(WITNESSES):
        raise ValueError('incomplete W4A16 diagnostic arms or witnesses')
    verify_predictor_report(report, quant_root, case(), ARMS)
    for item in report['projections'].values():
        if set(item) != {'stock_to_source', 'candidate_to_source', 'stock_to_candidate', 'source_native_tile_to_reference_tile'}:
            raise ValueError('incomplete W4A16 same-input comparison')
        for value in item.values():
            verify_metrics(value, TILE)
    verify_gate_rows(report['original_tool_gates'], quant_root, case(), ARMS, MISS)


def verify_predictor_report(report, quant_root, frozen, arms):
    def sha(value):
        return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None
    if set(report['predictors']) != set(arms):
        raise ValueError('incomplete W4A16 diagnostic predictor arms')
    layers = {str(i) for i in range(LAYERS)}
    if (set(report['predictor_reference_sha256']) != layers or not all(sha(v) for v in report['predictor_reference_sha256'].values())
            or any(set(rows) != layers for rows in report['predictors'].values())):
        raise ValueError('incomplete W4A16 predictor digest inventory')
    for rows in report['predictors'].values():
        for item in rows.values():
            if not sha(item['sha256']):
                raise ValueError('invalid W4A16 predictor digest')
            verify_metrics({key: value for key, value in item.items() if key != 'sha256'}, PREDICTORS * HIDDEN)
    for layer in (1, 13, 25, 37, 49):
        if report['predictor_reference_sha256'][str(layer)] != digest(quant_root/f'{frozen["name"]}.tap{layer}.primary.f32le'):
            raise ValueError('W4A16 independent predictor digest differs from sealed reference')
        for arm in arms:
            if report['predictors'][arm][str(layer)]['sha256'] != report['scratch'][f'{arm}/tap{layer}.f32le']:
                raise ValueError('W4A16 actual predictor digest differs from tapped output')


def verify_gate_rows(gates, quant_root, frozen, arms, miss):
    name = frozen['name']
    shapes = artifact.matrix_shapes(frozen)
    if set(gates) != set(arms) or any(set(value) != set(shapes) for value in gates.values()):
        raise ValueError('missing W4A16 original tool gates')
    for arm in arms:
        failures = []
        for key, shape in shapes.items():
            entry = gates[arm][key]
            limits = artifact.matrix_record(quant_root, frozen, key, shape, quant_root.parent/'bf16-reference')['limits']
            if not artifact.equivalent(entry['limits'], limits) or len(entry['rows']) != PREDICTORS:
                raise ValueError('changed W4A16 tool limits or row count')
            first = None
            for i, row in enumerate(entry['rows']):
                if set(row) != set(artifact.METRICS) | ({'stable_top_id_passed'} if key == 'logits' else set()):
                    raise ValueError('wrong W4A16 row metrics')
                for metric in artifact.METRICS:
                    value = row[metric]
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError('nonfinite W4A16 row metrics')
                    if first is None and value > limits[metric]:
                        first = f'{name}.{key} native row {i}: {metric} {value} > {limits[metric]}'
                if key == 'logits':
                    if type(row['stable_top_id_passed']) is not bool:
                        raise ValueError('wrong W4A16 stable top ID verdict')
                    if first is None and not row['stable_top_id_passed']:
                        first = f'{name} native stable top ID mismatch on row {i}'
            if first is not None:
                if entry.get('error') != first or 'result' in entry:
                    raise ValueError('W4A16 original failure verdict changed')
                failures.append(first)
            elif 'error' in entry or not artifact.equivalent(entry['result']['errors'], {metric: max(r[metric] for r in entry['rows']) for metric in artifact.METRICS}):
                raise ValueError('W4A16 original passing verdict changed')
        if arm == 'stock' and (not failures or failures[0] != miss):
            raise ValueError('W4A16 original first stock rejection changed')


def verify_report(plan, report, plan_sha, quant_root, scratch):
    verify_scratch(scratch)
    verify_compact(plan, report, plan_sha, quant_root)
    if report['scratch'] != {name: digest(scratch/name) for name in inventory()}:
        raise ValueError('W4A16 scratch changed')
    if not artifact.equivalent(report['original_tool_gates'], report_rows(scratch, quant_root)):
        raise ValueError('W4A16 original tool gates changed before sealing')
    for arm, rows in report['predictors'].items():
        for layer, item in rows.items():
            if item['sha256'] != predictor_digest(scratch/arm/f'predictor.{layer}'):
                raise ValueError('W4A16 actual predictor digest changed')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
