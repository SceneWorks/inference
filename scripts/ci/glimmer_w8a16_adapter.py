"""Manual window-only PEFT arithmetic controls. No qualification or raw publication."""
import hashlib
import io
import json
import math
import zipfile

from scripts.ci import glimmer_nvfp4_draft_parity as parity, glimmer_nvfp4_draft_same_input as shared
from scripts.ci import glimmer_quant_reference_artifact as raw, glimmer_adapter_reference_artifact as peft
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

FIELD = 'w8a16_adapter_window'
POLICY = 'glimmer-adapter-native-w8a16-window-gpu0-v1'
SCHEMA = 'glimmer-w8a16-adapter-window-v1'
SCRIPT = 'scripts/ci/glimmer_w8a16_adapter_model.py'
MARKER = b'Glimmer W8A16 adapter window teacher completed'
SOURCES = (SCRIPT, shared.REQUIREMENTS, 'scripts/ci/glimmer_w8a16_adapter.py',
           'scripts/ci/glimmer_nvfp4_draft_same_input.py', 'scripts/ci/glimmer_nvfp4_draft_parity.py',
           'scripts/ci/glimmer_adapter_reference_model.py', 'crates/llm/candle-llm/src/glimmer_witness/w8_adapter.rs',
           'crates/llm/candle-llm/src/primitives/lora.rs', 'crates/llm/candle-llm/src/provider/glimmer/tests/native.rs')
PRIOR = parity.coordinate('31d4c63314ec3805638a58a6a3c802c3b33647d3', 51380369443, 17687214414,
                          '2a4220a3a6e5c43aced13558a4c1d9a27ab09b69982c8611d606a943265d16fe')
PLAIN = parity.coordinate('62ee26b06359d212f3eb1d8ccaae576a186e3a29', 51374272634, 17680713899,
                          '32538e303654354a8726ea2bef20cd7bdb9beb06d2da14c3779c2788a8a30376')
PLAIN_RECEIPT = 'b8a664d51c38b0b778ab06ebc667feef24b5a73e7e16a60c5e986bf8d83620e5'
MISS = dict(first_observed=1.5, first_row=5, limit=1.272735595703125, worst_observed=1.5, worst_row=5)
N = 2367
CHUNKS = [256]*9 + [57] + [1]*6
ORACLE = [1024, 1024, 319]
ARMS = ('stock', 'view', 'scheduled', 'scheduled-view')
SITES = dict(q=4096, k=256, gate=4096)
EXTRA_BYTES = 512 << 20
RAW_BYTES = 416 << 20
REPORT_BYTES = 4 << 20
NUMERIC_FAILURE = 'native adapted numerical row exceeds independent bound'
FIDELITY_FAILURE = 'native adapted Q8 fidelity to same adapted BF16 failed'


def geometry():
    return dict(case='window', rows=N, raw_bytes=RAW_BYTES, extra_bytes=EXTRA_BYTES)


def request(source):
    return dict(selection='glimmer-adapter-native', policy=POLICY, backend='candle-cuda',
                source_sha=source, layer_residency='resident', offload_policy='resident', download_missing=True,
                build='candle_q8', mode='w8a16-bf16kv', adapter_origin='bf16', adapter_digest=peft.fmt.FIXTURE_DIGESTS['bf16'],
                draft_reference=None, draft_tier=None, bf16_reference=parity.BF16,
                base_reference=parity.POLICIES[parity.W8_POLICY]['base_reference'],
                adapted_bf16_reference=parity.coordinate(parity.DRAFT_SOURCE, 51250596694, 17628636202,
                    'a3888a3fc9ed9d3116c324e786e5b6b6bc59af034ce898153a4333a92cfa4fbe'),
                adapter_reference=parity.coordinate(parity.W8_SOURCE, 51311637970, 17654098348,
                    'c1a4f1a520a4d914623e2c9de59058efed333848fb66a5419198163b52c5a00b'))


def route(kind, req):
    if req['policy'] != POLICY:
        return None
    if kind != 'adapter' or canonical(req) != canonical(request(req['source_sha'])):
        raise ValueError('W8A16 PEFT control requires the exact original pairing and placement')
    return geometry()


def prior_archive(coord, stem, status, cap):
    from scripts.ci import glimmer_native as g
    run, aid, source = (coord[k] for k in ('run_id', 'artifact_id', 'source_sha'))
    attempt = coord['run_attempt']
    actual = g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta = g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'], actual['run_attempt'], actual['head_sha'], actual['event'], actual['path'], actual['status'], actual['conclusion'])
            != (run, attempt, source, 'workflow_dispatch', g.CALLER, 'completed', status)
            or actual['head_repository']['full_name'].lower() != 'sceneworks/inference' or meta['id'] != aid
            or meta['expired'] is not False or meta['workflow_run']['id'] != run or meta['workflow_run']['head_sha'] != source
            or meta['name'] != f'{stem}-{source}-{run}-{attempt}' or meta['digest'] != 'sha256:' + coord['artifact_sha256']
            or not parity.integer(meta['size_in_bytes'], 1, cap)):
        raise ValueError('wrong W8A16 control provenance')
    data = g.archive_bytes(aid, limit=cap)
    if len(data) > cap or hashlib.sha256(data).hexdigest() != coord['artifact_sha256']:
        raise ValueError('changed W8A16 control archive')
    return zipfile.ZipFile(io.BytesIO(data))


def window():
    case, = [c for c in raw.cases() if c['name'] == 'window']
    return case


def plain_rows(archive, rows, receipt):
    case, = [c for c in receipt['result']['cases'] if c['name'] == 'window']
    names = archive.namelist()
    verified = {}
    for key, shape in raw.matrix_shapes(window()).items():
        name = f'window.{key}.native.f32le'
        member = 'rows/' + name
        size = 4 * math.prod(shape)
        if names.count(member) != 1 or archive.getinfo(member).file_size != size:
            raise ValueError('missing, duplicate or wrong-sized prior matrix')
        data = archive.read(member)
        sha = hashlib.sha256(data).hexdigest()
        if (len(data) != size or canonical(rows.get(name)) != canonical(dict(shape=shape, sha256=sha))
                or receipt['files'].get(member) != sha):
            raise ValueError('prior matrix disagrees with child or receipt')
        verified[key] = sha, case[key]
    return verified


def authenticate_prior():
    with prior_archive(PRIOR, 'glimmer-adapter-native-diagnostic', 'failure', REPORT_BYTES) as archive:
        if archive.getinfo('unaccepted.json').file_size > 4096:
            raise ValueError('oversized failure metadata')
        expected = dict(accepted=False, failure='ValueError', kind='glimmer-adapter-native',
                        source_sha=PRIOR['source_sha'], run_id=PRIOR['run_id'], run_attempt=1,
                        adapter_bound_failures={'window.tap25': dict(max_abs=MISS)})
        if canonical(json.loads(archive.read('unaccepted.json'))) != canonical(expected):
            raise ValueError('different original adapted window failure')
    with prior_archive(PLAIN, 'glimmer-quant-native', 'success', 64 << 20) as archive:
        if sum(m.file_size for m in archive.infolist()) > 64 << 20:
            raise ValueError('oversized prior plain archive')
        content = archive.read('receipt.json')
        receipt = json.loads(content)
        if hashlib.sha256(content).hexdigest() != PLAIN_RECEIPT or receipt['accepted'] is not True:
            raise ValueError('wrong original plain W8A16 receipt')
        child = archive.read('rows/native.json')
        if hashlib.sha256(child).hexdigest() != receipt['files']['rows/native.json']:
            raise ValueError('plain W8A16 child changed')
        return plain_rows(archive, json.loads(child)['rows'], receipt)


def inventory():
    sizes = {'x.bf16': N * 6656 * 2}
    for key, width in SITES.items():
        sizes[f'{key}.base.bf16'] = N * width * 2
        for arm in ARMS:
            sizes[f'{arm}.{key}.f32le'] = N * width * 4
            sizes[f'{arm}.{key}.sha256'] = 32
    for key, shape in raw.matrix_shapes(window()).items():
        for arm in ('plain', *ARMS):
            sizes[f'{arm}.{key}.f32le'] = math.prod(shape) * 4
    return sizes


def files(folder):
    sizes = inventory()
    if native.linked(folder) or {p.name for p in folder.iterdir()} != set(sizes) | {'runtime.json'}:
        raise ValueError('unexpected W8A16 PEFT scratch inventory')
    for path in folder.iterdir():
        if (native.linked(path) or not path.is_file() or path.stat().st_nlink != 1
                or (not 0 < path.stat().st_size <= 16384 if path.name == 'runtime.json' else path.stat().st_size != sizes[path.name])):
            raise ValueError('unsafe or wrong-size W8A16 operand')
    if sum(sizes.values()) + 16384 + REPORT_BYTES > RAW_BYTES:
        raise ValueError('W8A16 private scratch exceeds control cap')
    return {p.name: (p.read_bytes().hex() if p.suffix == '.sha256' else digest(p)) for p in folder.iterdir()}


def verify_stock(failures):
    if failures != [('tap25', 5, 'max_abs', MISS['first_observed'], MISS['limit'])]:
        raise ValueError('original window rejection not reproduced exactly')


def compare(folder, roots, hashes, plain):
    case = window()
    base, oracle, adapted = (roots[k] for k in ('base_reference', 'adapter_reference', 'adapted_bf16_reference'))
    req = raw.read_json(oracle/'receipt.json')['request']
    matrices = {}
    for arm in ('plain', *ARMS):
        failures, results = [], {}
        for key, shape in raw.matrix_shapes(case).items():
            path = folder / f'{arm}.{key}.f32le'
            if arm == 'plain':
                if hashes[path.name] != plain[key][0]:
                    raise ValueError('ordinary adapter-free window differs from the accepted source')
                observed = raw.verify_native_rows(path, base, case, key, shape, roots['bf16_reference'])
                results[key] = {k: v for k, v in observed.items() if v is not None}
                continue
            primary = oracle / f'window.{key}.primary.f32le'
            shadow = oracle / f'window.{key}.shadow.f32le'
            limits = raw.analyze_matrix(primary, shadow, shape)[0]
            rows = []
            with primary.open('rb') as ref, path.open('rb') as observed:
                for i in range(shape[0]):
                    errors = raw.distances(raw.row(ref, shape[1]), raw.row(observed, shape[1]))[0]
                    rows.append(dict(zip(raw.METRICS, errors, strict=True)))
                    failures.extend((key, i, k, v, limits[k]) for k, v in rows[-1].items() if v > limits[k])
            try:
                gate = peft.verify_native_rows(path, oracle, req, case, key, shape, base, adapted)
            except ValueError as error:
                # Stable top IDs have margin > 2 * max_abs. A flip after
                # passing the row bound contradicts the calibrated gate.
                if str(error) not in (NUMERIC_FAILURE, FIDELITY_FAILURE):
                    raise
                forced = case['forced_ids'] if key == 'logits' else None
                cross = raw.analyze_matrix(path, shadow, shape, adapted/primary.name, forced)[3]
                gate = dict(failure=str(error), limits=limits, adapted_bf16_fidelity=cross)
            results[key] = dict(rows=rows, gate=gate)
        if arm == 'stock':
            verify_stock(failures)
        if arm == 'plain' and any(v > raw.fmt.Q8_FIDELITY[k] for k, v in results['logits']['bf16_fidelity'].items()
                                  if k in raw.fmt.Q8_FIDELITY):
            raise ValueError('unadapted control outside its original BF16 fidelity')
        matrices[arm] = results
    return matrices


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check_delta(d, width, identical):
    parity.exact_keys(d, ('changed', 'max_abs', 'first_row', 'predictor_changed', 'predictor_max_abs'), 'operand errors')
    n, tail, first = d['changed'], d['predictor_changed'], d['first_row']
    if (not parity.integer(n, 0, width*N) or (n == 0) != identical
            or not parity.integer(tail, 0, min(n, 7*width))
            or not nonnegative(d['max_abs']) or not nonnegative(d['predictor_max_abs'])
            or d['predictor_max_abs'] > d['max_abs'] or not tail and d['predictor_max_abs']
            or not n and (first is not None or d['max_abs'])
            or n and (not parity.integer(first, 0, N-1) or (first >= N-7) != (tail == n)
                      or n-tail > max(0, N-7-first)*width)):
        raise ValueError('inconsistent PEFT row and bitwise mismatch evidence')


def verify_teacher(document, report, hashes, plan_sha):
    parity.exact_keys(report, ('plan_sha256', 'files', 'device', 'results'), 'teacher')
    if report['plan_sha256'] != plan_sha or report['files'] != hashes:
        raise ValueError('teacher read other operands or plan')
    obs = report['device']
    loaded = sum(4*math.prod(shape) for _, shape in peft.fmt.expected_header().values())
    expected = dict(torch='2.11.0+cu130', uuid=document['policy']['cudaDeviceUuid'], ordinal=0, tf32=False,
                    reduced_bf16=False, deterministic=True, loaded_bytes=loaded)
    peak, reserved = obs['peak_allocated_bytes'], obs['peak_reserved_bytes']
    if (not parity.integer(peak, loaded + 2*N*6656, EXTRA_BYTES) or not parity.integer(reserved, peak, EXTRA_BYTES)
            or canonical(obs) != canonical(dict(expected, peak_allocated_bytes=peak, peak_reserved_bytes=reserved))):
        raise ValueError('wrong teacher precision, factor size, device or memory')
    parity.exact_keys(report['results'], SITES, 'layer-zero projections')
    for key, width in SITES.items():
        pairs = report['results'][key]
        parity.exact_keys(pairs, ARMS, 'Torch controls')
        for label, pair in pairs.items():
            parity.exact_keys(pair, ('residual', 'adapted', 'comparisons'), 'Torch output')
            parity.exact_keys(pair['comparisons'], ARMS if label == 'scheduled-view' else [label], 'matched controls')
            for arm, measured in pair['comparisons'].items():
                parity.exact_keys(measured, ('residual', 'adapted'), 'operand')
                for what, suffix in (('residual', 'f32le'), ('adapted', 'sha256')):
                    if not parity.sha(pair[what]):
                        raise ValueError('invalid teacher witness')
                    check_delta(measured[what], width, hashes[f'{arm}.{key}.{suffix}'] == pair[what])


def verify_runtime(document, runtime):
    from scripts.ci import glimmer_native as g
    parity.exact_keys(runtime, ('build mode repo revision config_sha256 device local_kv global_kv cuda_ordinal '
                      'cuda_visibility host_required_bytes device_required_bytes activation layer_residency '
                      'offload_policy draft_revision draft_sha256 draft_precision adapter_digest bf16_transfer '
                      'adapter_transfer_refusal adapter_origin adapter_base_revision window_extra_bytes workspace_bytes').split(),
                      'W8A16 adapter runtime')
    g.quant_native.verify_identity(document, runtime)
    g.verify_pair(document, runtime)
    if (runtime['window_extra_bytes'] != EXTRA_BYTES or runtime['workspace_bytes'] != 32 << 20
            or runtime['host_required_bytes'] + EXTRA_BYTES > document['policy']['childFootprintCapBytes']
            or runtime['device_required_bytes'] + EXTRA_BYTES > document['policy']['childGpuCapBytes']):
        raise ValueError('missing workspace or insufficient extra adapter comparison allowance')


def verify_delta(values, logits):
    keys = {'max_relative_rmse', 'max_relative_abs', 'max_cosine_distance'}
    if logits:
        keys.update(('max_case_mean_kl_nats', 'max_case_mean_js_nats', 'mean_top5_overlap',
                     'max_case_mean_nll_increase_nats'))
    parity.exact_keys(values, keys, 'comparison with reference')
    for k, v in values.items():
        if type(v) is not float or not math.isfinite(v) or (v < 0 and k != 'max_case_mean_nll_increase_nats'):
            raise ValueError('invalid adapted comparison metric')
    if (values['max_cosine_distance'] > 2 or logits and
            (values['mean_top5_overlap'] > 1 or values['max_case_mean_js_nats'] > math.log(2) + 1e-12)):
        raise ValueError('out-of-range adapted comparison metric')


def verify_gate(gate, limits, worst, margins):
    # The shared verifier checks numerical rows before the BF16 fidelity
    # comparison. A numeric miss can therefore coexist with a fidelity miss.
    if not isinstance(gate, dict):
        raise ValueError('missing typed adapter comparison')
    fields = {'limits', 'adapted_bf16_fidelity'}
    fields.update(('failure',) if 'failure' in gate else ('errors', 'stable_top_ids', 'unadapted_delta'))
    parity.exact_keys(gate, fields, 'adapted comparison')
    observed = gate['limits']
    if not raw.equivalent(observed, limits) or not all(type(x) is float and nonnegative(x) for x in observed.values()):
        raise ValueError('incorrect frozen gate')
    fidelity = gate['adapted_bf16_fidelity']
    verify_delta(fidelity, bool(margins))
    if any(worst[k] > limits[k] for k in limits):
        failure = NUMERIC_FAILURE
    elif any(v > peft.fmt.Q8_FIDELITY[k] for k, v in fidelity.items() if k in peft.fmt.Q8_FIDELITY):
        failure = FIDELITY_FAILURE
    else:
        failure = None
    if failure is not None:
        if gate.get('failure') != failure:
            raise ValueError('wrong adapted failure reason')
        return
    stable = sum(margin > 2*limits['max_abs'] for margin in margins)
    if ('failure' in gate or canonical(gate['errors']) != canonical(worst)
            or not parity.integer(gate['stable_top_ids'], stable, stable)):
        raise ValueError('inconsistent adapted gate outcome')
    verify_delta(gate['unadapted_delta'], bool(margins))


def verify_matrices(matrices, roots):
    case = window()
    shapes = raw.matrix_shapes(case)
    oracle = roots['adapter_reference']
    gates = {key: raw.analyze_matrix(oracle / f'window.{key}.primary.f32le', oracle / f'window.{key}.shadow.f32le',
                                     shape, forced=case['forced_ids'] if key == 'logits' else None)
             for key, shape in shapes.items()}
    parity.exact_keys(matrices, ('plain', *ARMS), 'window arms')
    for arm, results in matrices.items():
        parity.exact_keys(results, shapes, 'window matrices')
        if arm == 'plain':
            continue
        failures = []
        for key, shape in shapes.items():
            record = results[key]
            parity.exact_keys(record, ('rows', 'gate'), 'observed rows')
            gate, rows = record['gate'], record['rows']
            limits, _, margins, _ = gates[key]
            if not isinstance(rows, list) or len(rows) != shape[0]:
                raise ValueError('incorrect frozen predictors')
            for i, row in enumerate(rows):
                parity.exact_keys(row, raw.METRICS, 'row distances')
                if not all(type(error) is float and nonnegative(error) for error in row.values()) or row['cosine_distance'] > 2:
                    raise ValueError('invalid adapted numerical metrics')
                failures.extend((key, i, k, v, limits[k]) for k, v in row.items() if v > limits[k])
            worst = {k: max(row[k] for row in rows) for k in limits}
            verify_gate(gate, limits, worst, margins)
        if arm == 'stock':
            verify_stock(failures)


def validate(document, result, roots, prior, plan_sha, run, attempt):
    from scripts.ci import glimmer_native as g
    fixed = dict(schema=SCHEMA, accepted=False, run_id=run, run_attempt=attempt, plan_sha256=plan_sha,
                 prior=PRIOR, plain=PLAIN, bindings=g.reference_binding(document, roots))
    fields = ('paths runtime files teacher matrices compiled executable_sha256 toolchain discovery discovery_argv '
              'supervision body_argv execution input_assessment').split()
    parity.exact_keys(result, (*fixed, *fields), 'window report')
    if (document.get(FIELD) != geometry() or route('adapter', document['request']) != geometry()
            or canonical({k: result[k] for k in fixed}) != canonical(fixed)):
        raise ValueError('wrong nonqualifying W8A16 control or reference identity')
    hashes = result['files']
    parity.exact_keys(hashes, (*inventory(), 'runtime.json'), 'private operand hashes')
    if (not all(parity.sha(v) for v in hashes.values())
            or any(hashes[f'plain.{k}.f32le'] != prior[k][0] for k in raw.matrix_shapes(window()))
            or not raw.equivalent(result['matrices']['plain'], {k: v[1] for k, v in prior.items()})):
        raise ValueError('invalid observed operand hash or prior plain comparison')
    verify_runtime(document, result['runtime'])
    verify_matrices(result['matrices'], roots)
    proof, compiled = document['proof'], result['compiled']
    if (not parity.sha(result['executable_sha256']) or not set(proof['cargo_features']) <= set(compiled['features'])
            or result['toolchain']['declaration_sha256'] != document['native_files']['rust-toolchain.toml']
            or result['discovery_argv'] != native.command(proof, True)
            or result['body_argv'] != [compiled['executable'], proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1']):
        raise ValueError('wrong W8A16 probe binary or source')
    g.quant_native.verify_process(result['discovery'], g.metadata_policy_payload(document['policy']))
    g.quant_native.verify_supervision(document, result['supervision'], result['body_argv'])
    if result['execution'] != dict(successful_libtest_summaries=1, body_completed=1, parent_completed=None,
                                   actual_devices=['candle-cuda']):
        raise ValueError('missing exact completed native body')
    g.verify_loaded(document, result['input_assessment'], result['paths'])
    teacher = result['teacher']
    parity.exact_keys(teacher, ('argv', 'supervision', 'report', 'completion_sha256'), 'teacher control')
    if teacher['completion_sha256'] not in {hashlib.sha256(MARKER + e).hexdigest() for e in (b'\n', b'\r\n')}:
        raise ValueError('wrong teacher completion')
    shared.validate_teacher_command(document, teacher['argv'], run, attempt, result['paths'], kind='adapter', script_name=SCRIPT)
    g.quant_native.verify_supervision(document, teacher['supervision'], teacher['argv'])
    verify_teacher(document, teacher['report'], hashes, plan_sha)


def seal(out, work, child, document, roots, run, attempt, *, bindings, prior, plan_sha, paths, diagnostics, **execution):
    from scripts.ci import glimmer_native as g
    # Verify native execution while logs and private rows still exist. Only
    # the plan and typed metadata/metrics leave this job, never model tensors.
    g.replay_execution(out, document, execution)
    hashes = files(child)
    runtime = raw.read_json(child/'runtime.json')
    verify_runtime(document, runtime)
    matrices = compare(child, roots, hashes, prior)
    teacher = shared.guarded_teacher(out, work, child, document, run, attempt, paths, diagnostics,
                                     kind='adapter', script_name=SCRIPT, marker_text=MARKER)
    if (files(child) != hashes or (out/'plan.json').read_bytes() != canonical(document)
            or digest(out/'plan.json') != plan_sha or (out/'receipt.json').exists()):
        raise ValueError('changed native observations or diagnostic plan')
    g.verify_source_bytes(document, paths)
    result = dict(schema=SCHEMA, accepted=False, run_id=run, run_attempt=attempt, plan_sha256=plan_sha, bindings=bindings,
                  prior=PRIOR, plain=PLAIN, paths=paths, runtime=runtime, files=hashes, matrices=matrices, teacher=teacher, **execution)
    validate(document, result, roots, prior, plan_sha, run, attempt)
    write(out/'diagnostic.json', result)
    if (out/'diagnostic.json').stat().st_size + (out/'plan.json').stat().st_size > REPORT_BYTES:
        raise ValueError('oversized W8A16 diagnostic metadata')
    print(canonical(dict(accepted=False, diagnostic=SCHEMA, run_id=run, reproduced=True)).decode().strip())


def fetch(coordinate, out, document, roots):
    from scripts.ci import glimmer_native as g
    g.adapter_ctrl.validate_coordinate(coordinate)
    source, run, attempt = (coordinate[k] for k in ('source_sha', 'run_id', 'run_attempt'))
    if document != g.plan('adapter', request(source), source):
        raise ValueError('wrong exact adapted W8A16 diagnostic source')
    with prior_archive(coordinate, 'glimmer-w8a16-adapter-window', 'success', REPORT_BYTES) as archive:
        if (sorted(archive.namelist()) != ['diagnostic.json', 'plan.json']
                or sum(item.file_size for item in archive.infolist()) > REPORT_BYTES
                or archive.read('plan.json') != canonical(document)):
            raise ValueError('foreign or oversized W8A16 diagnostic evidence')
        out.mkdir()
        for name in archive.namelist():
            with (out/name).open('xb') as stream:
                stream.write(archive.read(name))
    report = raw.read_json(out/'diagnostic.json')
    validate(document, report, roots, authenticate_prior(), digest(out/'plan.json'), run, attempt)
    return report
