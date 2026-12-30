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
DIAGNOSTIC_CONTROL = parity.coordinate('cc792f8c17cacd7d7676a05b19df3c77bcf356b2', 51401845366, 17705717101,
                                       'fb91f12d6c309b2e7c156c9de3e10859ee7d7d6918262ffe5d1c513bbbdd40bf')
LATER_RUNS = (
    dict(label='adapter_draft',
         **parity.coordinate('475a622e2467207a26d0cc82eb72754157706222', 52250440617, 18032851907,
                             'ed5a0a815b1210fa964312f51f80060cb80b9ea8d29f514c3cc1c90ee57b028e'),
         receipt_sha256='8ab057593a4d9d7d71779bb5be977885954f2f1129a7520a8499026dd5df9835',
         cuda_device_uuid='GPU-e4b79931-7be6-f216-460a-f5405cfafffe', draft_precision='bf16'),
    dict(label='adapter_only',
         **parity.coordinate('475a622e2467207a26d0cc82eb72754157706222', 52277902811, 18044057231,
                             '7c0d2eacfdc45e03d652ae6431e7f02cd958c08cf9af861350056ac0f21b52b0'),
         receipt_sha256='012a881b433526e4214ecb561dc2247764823c10dbbe6fd09b1bb50eed8137c6',
         cuda_device_uuid='GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0', draft_precision=None),
)
EVIDENCE_SCHEMA = 'glimmer-cuda-q8-lora-window-regression-v1'
EVIDENCE_PATH = 'docs/evidence/glimmer/cuda_q8_lora_window_regression.json'
COMPARABLE_TARGET_ROWS = 294
COMPARABLE_TARGET_MATRICES = 44
LATER_WINDOW_TAP25_ROW5_MAX_ABS = 0.75
V1_WINDOW_TAP25_LIMITS = dict(max_abs=1.272735595703125, rmse=0.07154647030986237,
                              cosine_distance=0.0002375122010671582)
V2_WINDOW_TAP25_LIMITS = dict(max_abs=2.1259613037109375, rmse=0.08371617852143032,
                              cosine_distance=0.0003240766771182404)
LAYER_ORDER = ('tap1', 'tap13', 'tap25', 'tap37', 'tap49', 'logits')
KERNEL_SETTINGS_KEYS = ('fixed_order_decode', 'prefill_projection', 'decode_projection',
                        'decode_attention', 'qk_norm_rope', 'direct_softmax',
                        'prefill_chunk_size', 'workspace_bytes')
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


def verify_kernel_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('kernel_settings must be an object')
    parity.exact_keys(settings, KERNEL_SETTINGS_KEYS, 'W8A16 kernel settings')
    if (type(settings['fixed_order_decode']) is not bool or type(settings['direct_softmax']) is not bool
            or not all(isinstance(settings[k], str) and settings[k]
                       for k in ('prefill_projection', 'decode_projection', 'decode_attention', 'qk_norm_rope'))
            or not parity.integer(settings['prefill_chunk_size'], 1, N)
            or settings['workspace_bytes'] != (32 << 20)):
        raise ValueError('invalid W8A16 kernel settings')


def verify_runtime(document, runtime):
    from scripts.ci import glimmer_native as g
    base_keys = ('build mode repo revision config_sha256 device local_kv global_kv cuda_ordinal '
                 'cuda_visibility host_required_bytes device_required_bytes activation layer_residency '
                 'offload_policy draft_revision draft_sha256 draft_precision adapter_digest bf16_transfer '
                 'adapter_transfer_refusal adapter_origin adapter_base_revision window_extra_bytes workspace_bytes').split()
    expected_keys = (*base_keys, 'kernel_settings') if 'kernel_settings' in runtime else base_keys
    parity.exact_keys(runtime, expected_keys, 'W8A16 adapter runtime')
    if 'kernel_settings' in runtime:
        verify_kernel_settings(runtime['kernel_settings'])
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


def original_limit_verdict(observed, v1_limits, v2_limits=None):
    """Evaluate the original v1 three-metric bound independently of any newer rule."""
    if not isinstance(observed, dict) or not isinstance(v1_limits, dict):
        raise ValueError('observed metrics and v1_limits must be dicts')
    failures = []
    for metric in raw.METRICS:
        if metric not in observed:
            continue
        if metric not in v1_limits:
            raise ValueError(f'missing original v1 limit for {metric}')
        value, limit = observed[metric], v1_limits[metric]
        if not nonnegative(value) or not nonnegative(limit):
            raise ValueError(f'invalid metric or limit for {metric}')
        if value > limit:
            failures.append(dict(metric=metric, observed=float(value), limit=float(limit)))
    if not any(metric in observed for metric in raw.METRICS):
        raise ValueError('no comparable metrics supplied')
    v1_passed = not failures
    newer_passed = None
    if v2_limits is not None:
        newer_passed = True
        for metric in raw.METRICS:
            if metric not in observed:
                continue
            if metric not in v2_limits or not nonnegative(v2_limits[metric]):
                raise ValueError(f'invalid newer limit for {metric}')
            if observed[metric] > v2_limits[metric]:
                newer_passed = False
    return dict(
        original_v1_passed=v1_passed,
        original_v1_failures=failures,
        newer_rule_passed=newer_passed,
        masked_by_newer_rule=(not v1_passed) and (newer_passed is True),
    )


def first_diverging_site(baseline_matrices, candidate_matrices):
    """Locate the earliest chronological forward row/layer where candidate diverges from baseline."""
    row_count = None
    prefill_row0_identical = True
    for matrix in LAYER_ORDER:
        if matrix not in baseline_matrices or matrix not in candidate_matrices:
            raise ValueError(f'missing window matrix {matrix} for divergence scan')
        base_rows = baseline_matrices[matrix]['rows']
        cand_rows = candidate_matrices[matrix]['rows']
        if len(base_rows) != len(cand_rows) or not base_rows:
            raise ValueError(f'mismatched row counts for {matrix}')
        if row_count is None:
            row_count = len(base_rows)
        elif len(base_rows) != row_count:
            raise ValueError(f'mismatched row counts for {matrix}')
        if base_rows[0] != cand_rows[0]:
            prefill_row0_identical = False
    first = None
    for idx in range(row_count):
        for matrix in LAYER_ORDER:
            b_row = baseline_matrices[matrix]['rows'][idx]
            c_row = candidate_matrices[matrix]['rows'][idx]
            if b_row != c_row:
                delta = max(abs(float(c_row[m]) - float(b_row[m])) for m in raw.METRICS)
                first = dict(matrix=matrix, row=idx, baseline=dict(b_row), candidate=dict(c_row),
                             max_metric_delta=delta)
                break
        if first is not None:
            break
    return dict(prefill_row0_identical=prefill_row0_identical, first_diverging=first)


def build_recurrence_capture(matrices, file_hashes, runtime, *, baseline_matrices=None, v2_limits=None):
    """Capture failing rows, operands, first diverging site, and kernel settings on recurrence."""
    failing_rows = []
    for matrix in LAYER_ORDER:
        record = matrices[matrix]
        limits = record['gate']['limits']
        v2 = v2_limits.get(matrix) if v2_limits else None
        for idx, row in enumerate(record['rows']):
            verdict = original_limit_verdict(row, limits, v2)
            for item in verdict['original_v1_failures']:
                failing_rows.append(dict(
                    matrix=matrix, row=idx, metric=item['metric'],
                    observed=item['observed'], v1_limit=item['limit'],
                    v2_limit=v2[item['metric']] if v2 else None,
                    masked_by_newer_rule=verdict['masked_by_newer_rule'],
                ))
    operand_keys = ('x.bf16', 'q.base.bf16', 'k.base.bf16', 'gate.base.bf16',
                    'stock.q.f32le', 'stock.k.f32le', 'stock.gate.f32le',
                    'stock.q.sha256', 'stock.k.sha256', 'stock.gate.sha256')
    operands = dict(
        weights_repo=runtime['repo'],
        weights_revision=runtime['revision'],
        weights_config_sha256=runtime['config_sha256'],
        adapter_digest=runtime['adapter_digest'],
        adapter_origin=runtime['adapter_origin'],
        adapter_base_revision=runtime['adapter_base_revision'],
        prompt_case='window',
        prompt_tokens=N,
        prefill_chunks=list(CHUNKS),
        oracle_tiles=list(ORACLE),
        local_kv=runtime['local_kv'],
        global_kv=runtime['global_kv'],
        layer_residency=runtime['layer_residency'],
        offload_policy=runtime['offload_policy'],
        cuda_device_uuid=runtime['cuda_visibility'],
        cuda_ordinal=runtime['cuda_ordinal'],
        l0_operand_sha256={k: file_hashes[k] for k in operand_keys if k in file_hashes},
    )
    if 'kernel_settings' in runtime:
        verify_kernel_settings(runtime['kernel_settings'])
        kernel_settings = dict(recorded=True, **runtime['kernel_settings'])
    else:
        kernel_settings = dict(recorded=False, reason='historical_pre_sw7711_run')
    return dict(
        original_v1_passed=not failing_rows,
        failing_rows=failing_rows,
        operands=operands,
        first_diverging_site=(first_diverging_site(baseline_matrices, matrices)
                              if baseline_matrices is not None else None),
        kernel_settings=kernel_settings,
    )


def verify_retained_evidence(evidence):
    """Validate the SW-7711 retained-runs evidence record (AC1 & AC2)."""
    if not isinstance(evidence, dict) or evidence.get('schema') != EVIDENCE_SCHEMA:
        raise ValueError('wrong CUDA Q8 LoRA window regression evidence schema')
    if (evidence.get('item') != 'SW-7711' or evidence.get('extends') != 'SW-7685'
            or evidence.get('comparable_target_rows') != COMPARABLE_TARGET_ROWS
            or evidence.get('comparable_target_matrices') != COMPARABLE_TARGET_MATRICES):
        raise ValueError('wrong SW-7711 evidence identity or row count')
    v1_limits = evidence['original_v1_window_tap25_limits']
    v2_limits = evidence['newer_v2_window_tap25_limits']
    if v1_limits != V1_WINDOW_TAP25_LIMITS or v2_limits != V2_WINDOW_TAP25_LIMITS:
        raise ValueError('altered window.tap25 v1/v2 limits')

    diag = evidence['diagnostic_evidence']
    if diag.get('evidence_role') != 'diagnostic' or diag.get('qualifying') is not False:
        raise ValueError('earlier 1.5 evidence must be labeled as non-qualifying diagnostic evidence')
    prior = diag['prior_failure']
    for key in ('run_id', 'run_attempt', 'artifact_id', 'source_sha', 'artifact_sha256'):
        if prior.get(key) != PRIOR[key]:
            raise ValueError(f'prior failure provenance mismatch on {key}')
    if prior.get('window_tap25_row5_max_abs') != MISS['first_observed']:
        raise ValueError('prior failure max_abs mismatch')
    expected_prior_verdict = original_limit_verdict({'max_abs': prior['window_tap25_row5_max_abs']},
                                                    v1_limits, v2_limits)
    if (prior.get('original_v1_verdict') != expected_prior_verdict
            or expected_prior_verdict['original_v1_passed'] is not False
            or expected_prior_verdict['masked_by_newer_rule'] is not True):
        raise ValueError('prior diagnostic 1.5 must fail v1 even when v2 passes')

    ctrl = diag['sw7685_control']
    for key in ('run_id', 'run_attempt', 'artifact_id', 'source_sha', 'artifact_sha256'):
        if ctrl.get(key) != DIAGNOSTIC_CONTROL[key]:
            raise ValueError(f'SW-7685 control provenance mismatch on {key}')
    if ctrl.get('arms') != list(ARMS) or ctrl.get('all_arms_byte_identical') is not True:
        raise ValueError('SW-7685 control arms mismatch')
    ctrl_verdict = original_limit_verdict(ctrl['window_tap25_row5'], v1_limits, v2_limits)
    if (ctrl.get('original_v1_verdict') != ctrl_verdict
            or ctrl['window_tap25_row5']['max_abs'] != MISS['first_observed']
            or ctrl_verdict['original_v1_passed'] is not False
            or ctrl_verdict['masked_by_newer_rule'] is not True):
        raise ValueError('SW-7685 diagnostic 1.5 must fail v1 even when v2 passes')

    later = evidence['later_retained_runs']
    if len(later) != len(LATER_RUNS):
        raise ValueError('expected both later retained runs')
    later_hashes = []
    for actual, expected in zip(later, LATER_RUNS, strict=True):
        for key in ('label', 'run_id', 'run_attempt', 'artifact_id', 'source_sha',
                    'artifact_sha256', 'receipt_sha256', 'cuda_device_uuid', 'draft_precision'):
            if actual.get(key) != expected[key]:
                raise ValueError(f'later run provenance mismatch on {key}')
        if (actual.get('comparable_target_rows') != COMPARABLE_TARGET_ROWS
                or actual.get('comparable_target_matrices') != COMPARABLE_TARGET_MATRICES
                or actual.get('v1_rejected_rows') != 0
                or actual.get('v1_passed_all_rows') is not True
                or actual['window_tap25_row5']['max_abs'] != LATER_WINDOW_TAP25_ROW5_MAX_ABS):
            raise ValueError('later run failed to reproduce 0.75 or pass all 294 rows under v1')
        verdict = original_limit_verdict(actual['window_tap25_row5'], v1_limits, v2_limits)
        if actual.get('original_v1_verdict') != verdict or verdict['original_v1_passed'] is not True:
            raise ValueError('later run original v1 verdict mismatch')
        later_hashes.append(actual['window_matrix_sha256'])
    if later_hashes[0] != later_hashes[1] or evidence.get('later_runs_all_44_target_matrices_identical') is not True:
        raise ValueError('later retained runs must match across all window and target matrices')

    loc = evidence['old_vs_new_localization']
    if (loc.get('prefill_row0_identical_all_six_matrices') is not True
            or loc['first_diverging_site'].get('matrix') != 'tap1'
            or loc['first_diverging_site'].get('row') != 1
            or loc.get('decode_rows_changed') != [1, 2, 3, 4, 5, 6]):
        raise ValueError('unexpected old-vs-new localization')

    uncertainty = evidence['bounded_residual_uncertainty']
    if (uncertainty.get('cause_status') != 'unknown_bounded'
            or uncertainty.get('historical_cause_identified') is not False
            or not uncertainty.get('ruled_out_causes')
            or not uncertainty.get('candidate_decode_path_commits')):
        raise ValueError('historical cause must remain explicitly bounded and unknown without controlled ablation')
