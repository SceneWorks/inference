"""Guarded NVFP4 DFlash2 arithmetic alternatives, never a qualification.

Each arm executes the full original synthetic draft-body fixture. Only the
selected arithmetic operation changes; weights, frozen targets and numerical
limits are unchanged. Floating point witnesses remain in owned runner scratch.
"""
import hashlib
import io
import json
import math
import zipfile

from scripts.ci import glimmer_nvfp4_draft_body as body
from scripts.ci import glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_nvfp4_draft_same_input as same
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

FIELD = 'nvfp4_draft_arithmetic'
SCHEMA = 'glimmer-nvfp4-draft-arithmetic-diagnostic-v1'
POLICY = 'glimmer-draft-native-nvfp4-arithmetic-gpu1-v1'
ARMS = ('stock', 'dense', 'packed', 'attention')
COUNTS = (0, 10, 46, 5)
RAW_BYTES = 4 * body.RAW_BYTES
EXTRA_BYTES = 1 << 30
REPORT_BYTES = 16 * 1024**2
STOCK_DIGEST = '4b3c6d44b402b473d35249f658d5db227689cf04b8975507fda2f9e4412ec7cf'
SHORT_DIGEST = 'c95482eaaa4a2400c0e3c94b8c2d5d90a3150a927ba9f7e194cc775c33e355f2'
PRIOR = parity.coordinate('62ee26b06359d212f3eb1d8ccaae576a186e3a29', 51374272621, 17679614759,
                          '0cacd2ce0f236ff08b88880db6ae3a268777c56b9269018e4a8ec7f724ee32e0')
PRIOR_DIAGNOSTIC = '96b0b501de8cd48ca10a98f31e77f413b8a01eb0b0f962991f65630bb2402289'
PRIOR_CHILD = 'c7761f2dd101b149fdd6aedab391f0647f15a238f073f76953304ca636787ee5'
PRIOR_PLAN = '595a4c69abf17b35bed88c36727bd7ab6bc5f1eab03092c79221ebc3473c7baa'
SOURCES = ('scripts/ci/glimmer_nvfp4_draft_arithmetic.py', 'scripts/ci/glimmer_nvfp4_draft_same_input.py',
           'crates/llm/candle-llm/src/glimmer_witness.rs', 'crates/llm/candle-llm/src/modelopt/glimmer.rs',
           'crates/kernels/candle-quant-kernels/src/nvfp4_gemv.rs', *body.SOURCES)


def route(kind, request):
    if request['policy'] != POLICY:
        return None
    parity.route(kind, dict(request, policy=body.ORIGINAL_POLICY))
    return dict(mode='mixed-nvfp4kv', cases=body.CASE_NAMES, arms=list(ARMS),
                raw_bytes=RAW_BYTES, extra_bytes=EXTRA_BYTES, stock_digest=STOCK_DIGEST)


def arm_prefix(arm):
    if arm not in ARMS:
        raise ValueError('foreign draft arithmetic arm')
    return '' if arm == 'stock' else arm + '.'


def inventory():
    return {arm_prefix(arm) + name: shape for arm in ARMS for name, shape in body.inventory().items()}


def arm_rows(child, arm):
    return {name: child['rows'][arm_prefix(arm)+name] for name in body.inventory()}


def matrix_identity(rows):
    text = ''.join(f"{name}|{row['sha256']}|{json.dumps(row['shape'], separators=(',', ':'))}\n"
                   for name, row in sorted(rows.items()))
    return hashlib.sha256(text.encode()).hexdigest()


def prior_metadata():
    return dict(body=same.prior_metadata(), same_input=dict(coordinate=PRIOR, diagnostic_sha256=PRIOR_DIAGNOSTIC,
                child_sha256=PRIOR_CHILD, plan_sha256=PRIOR_PLAN))


def authenticate_prior(request):
    from scripts.ci import glimmer_native as g

    earlier = same.authenticate_prior(dict(request, policy=same.POLICY))
    if matrix_identity(earlier['rows']) != STOCK_DIGEST:
        raise ValueError('prior stock draft matrix identities differ')
    source, run, attempt, aid = (PRIOR[k] for k in ('source_sha', 'run_id', 'run_attempt', 'artifact_id'))
    actual = g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta = g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'], actual['run_attempt'], actual['head_sha'], actual['event'], actual['path'],
         actual['status'], actual['conclusion']) != (run, attempt, source, 'workflow_dispatch', g.CALLER, 'completed', 'success')
            or actual['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or meta['id'] != aid or meta['expired'] is not False or meta['workflow_run']['id'] != run
            or meta['workflow_run']['head_sha'] != source
            or meta['name'] != f'glimmer-nvfp4-draft-same-input-{source}-{run}-{attempt}'
            or meta['digest'] != 'sha256:' + PRIOR['artifact_sha256']
            or not parity.integer(meta['size_in_bytes'], 1, REPORT_BYTES)):
        raise ValueError('wrong original guarded same-input draft diagnostic')
    data = g.archive_bytes(aid)
    if len(data) > REPORT_BYTES or hashlib.sha256(data).hexdigest() != PRIOR['artifact_sha256']:
        raise ValueError('wrong bounded original same-input archive')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        names = g.BASE_OUTPUTS | {'diagnostic.json'}
        if set(archive.namelist()) != names or len(entries) != len(names) or sum(e.file_size for e in entries) > REPORT_BYTES:
            raise ValueError('foreign original same-input archive members')
        records = []
        for name, expected in [('diagnostic.json', PRIOR_DIAGNOSTIC), ('rows/native.json', PRIOR_CHILD), ('plan.json', PRIOR_PLAN)]:
            if archive.getinfo(name).file_size > 4*1024**2:
                raise ValueError('oversized original same-input metadata')
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError('original same-input metadata digest differs')
            records.append(json.loads(payload))
    report, child, plan = records
    expected = dict(request, policy=same.POLICY, source_sha=source)
    short = {k: v for k, v in earlier['rows'].items() if k.startswith('short.')}
    if (report['schema'] != same.SCHEMA or report['accepted'] is not False or report['prior'] != same.prior_metadata()
            or report['stock'] != dict(reproduced=True, changed_stock_matrices=[], block_hidden_worst=body.PRIOR_WORST)
            or report['teacher'] is None or any(x['request'] != expected for x in records)
            or report['source'] != plan['source'] or child['source'] != plan['source'] or plan['source']['revision'] != source
            or report['bindings'] != child['bindings'] or earlier['bindings'] != child['bindings']
            or report['plan_sha256'] != PRIOR_PLAN or child['plan_sha256'] != PRIOR_PLAN
            or report['files']['rows/native.json'] != PRIOR_CHILD
            or matrix_identity(short) != SHORT_DIGEST or {k: child['rows'][k] for k in short} != short):
        raise ValueError('original same-input stock failure or references differ')
    g.quant_native.verify_supervision(plan, report['supervision'], report['body_argv'])
    teacher = report['teacher']
    same.validate_teacher_command(plan, teacher['argv'], run, attempt, report['paths'])
    g.quant_native.verify_supervision(plan, teacher['supervision'], teacher['argv'])
    same.verify_teacher(plan, child, teacher['report'])
    if teacher['report']['native_child_sha256'] != PRIOR_CHILD:
        raise ValueError('original same-input teacher read a different native child')
    return dict(bindings=child['bindings'], rows=earlier['rows'])


def verify_metadata(document, child, bindings, plan_sha, prior):
    from scripts.ci import glimmer_native as g
    req = document['request']
    geometry = route('draft', req)
    if (geometry is None or document.get(FIELD) != geometry
            or any(k in document for k in (body.FIELD, same.FIELD, 'nvfp4_draft_parity', 'nvfp4_draft_components'))):
        raise ValueError('wrong exact draft arithmetic plan')
    generation = dict(accepted=False, cases=body.CASE_NAMES, stock_digest=STOCK_DIGEST,
                      arms=[dict(arm=arm, operator_counts=[count]*3) for arm,count in zip(ARMS, COUNTS, strict=True)])
    expected = dict(schema='glimmer-draft-native-child-v1', request=req, source=document['source'], model=document['model'],
                    proof=document['proof'], plan_sha256=plan_sha, bindings=bindings, inputs={}, generation=generation)
    if (set(child) != set(expected)|{'rows', 'runtime'}
            or not raw.equivalent({k: child[k] for k in expected}, expected)):
        raise ValueError('wrong draft arithmetic child identity or observed operator counts')
    names = inventory()
    if set(child['rows']) != set(names):
        raise ValueError('wrong draft arithmetic matrix inventory')
    for name, shape in names.items():
        row = child['rows'][name]
        if (set(row) != {'shape', 'sha256'} or row['shape'] != shape or any(type(n) is not int for n in row['shape'])
                or not parity.sha(row['sha256'])):
            raise ValueError('wrong exact arithmetic matrix identity')
    stock = arm_rows(child, 'stock')
    if stock != prior['rows'] or matrix_identity(stock) != STOCK_DIGEST or bindings != prior['bindings']:
        raise ValueError('unmodified stock matrices do not reproduce original exact failure')
    # Stock embeddings come from the same ordinary target, in every arm.
    for arm in ARMS[1:]:
        observed = arm_rows(child, arm)
        for case in body.fmt.CASES:
            name = body.draft.matrix_file(case, 'raw_embeddings')
            if stock[name] != observed[name]:
                raise ValueError('draft arithmetic arm changed raw target embeddings')
    runtime = child['runtime']
    integers = parity.RUNTIME_INTEGERS - {'parity_extra_bytes'} | {'arithmetic_extra_bytes'}
    parity.exact_keys(runtime, parity.RUNTIME_STRINGS|integers|parity.RUNTIME_NULLS, 'draft arithmetic runtime')
    if (runtime['arithmetic_extra_bytes'] != EXTRA_BYTES or any(type(runtime[k]) is not str for k in parity.RUNTIME_STRINGS)
            or any(type(runtime[k]) is not int for k in integers)
            or any(runtime[k] is not None for k in parity.RUNTIME_NULLS)):
        raise ValueError('wrong typed draft arithmetic runtime or memory bound')
    if (runtime['host_required_bytes'] + EXTRA_BYTES > document['policy']['childFootprintCapBytes']
            or runtime['device_required_bytes'] + EXTRA_BYTES > document['policy']['childGpuCapBytes']):
        raise ValueError('draft arithmetic exceeds exact guard budget')
    g.quant_native.verify_identity(document, runtime)
    g.verify_pair(document, runtime)


def check_raw(output, child):
    if native.linked(output) or {p.name for p in output.iterdir()} != set(child['rows'])|{'native.json'}:
        raise ValueError('foreign or missing draft arithmetic scratch files')
    total = 0
    for filename, entry in child['rows'].items():
        path = output/filename
        extent = path.stat().st_size
        if (native.linked(path) or not path.is_file() or path.stat().st_nlink != 1 or digest(path) != entry['sha256']
                or (filename.endswith(('.f32le', '.i32le')) and extent != 4*math.prod(entry['shape']))
                or (filename.endswith('.json') and extent > 64*1024)):
            raise ValueError('wrong draft arithmetic scratch extent or byte digest')
        total += extent
    if total > RAW_BYTES:
        raise ValueError('draft arithmetic scratch exceeds frozen cap')
    return total


class ArmRows:
    """Give the existing frozen body comparator this arm's exact raw filenames."""
    def __init__(self, root, arm):
        self.root = root
        self.prefix = arm_prefix(arm)
        self.names = body.inventory()

    def __truediv__(self, name):
        if name not in self.names:
            raise ValueError('foreign arithmetic arm witness')
        return self.root/(self.prefix+name)


def verify_arms(arms, reference, child):
    if not isinstance(arms, list) or len(arms) != len(ARMS):
        raise ValueError('wrong draft arithmetic arm inventory')
    summaries = []
    for arm, record in zip(ARMS, arms, strict=True):
        parity.exact_keys(record, ('arm', 'cases'), 'draft arithmetic arm')
        if record['arm'] != arm:
            raise ValueError('wrong draft arithmetic arm order')
        verdict = body.verify_records(record['cases'], reference, dict(rows=arm_rows(child, arm)))
        cases = []
        for case in record['cases']:
            hidden, = [p for p in case['planes'] if p['key'] == 'block_hidden']
            first = next((p for p in case['planes'] if p['first_failed_row'] is not None), None)
            cases.append(dict(case=case['case'], block_hidden_worst=hidden['worst'],
                              block_hidden_ratio=max(hidden['ratios']),
                              first_component_failure=None if first is None else dict(key=first['key'],
                                  row=first['first_failed_row'], ratio=first['ratios'][first['first_failed_row']]),
                              candidate=case['candidate'], selector=case['selector']))
        summaries.append(dict(arm=arm, original_failure=verdict['first_original_failure'], cases=cases))
        if arm == 'stock' and (verdict['reproduced_original'] is not True
                or verdict['first_original_failure'] != dict(case='short', key='block_hidden', worst=body.PRIOR_WORST)):
            raise ValueError('stock original failure metric changed')
    return dict(accepted=False, stock_reproduced=True, arms=summaries)


def evidence(out, document, roots, bindings, plan_sha, arms, prior):
    from scripts.ci import glimmer_native as g
    if (g.reference_binding(document, roots) != bindings or (out/'plan.json').read_bytes() != canonical(document)
            or digest(out/'plan.json') != plan_sha or (out/'receipt.json').exists()):
        raise ValueError('draft arithmetic source or reference changed')
    path = out/'rows/native.json'
    if (native.linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size > 1024**2
            or {p.name for p in path.parent.iterdir()} != {'native.json'}):
        raise ValueError('draft arithmetic archive may publish only child metadata')
    child = raw.read_json(path)
    verify_metadata(document, child, bindings, plan_sha, prior)
    verdict = verify_arms(arms, roots['draft_reference'], child)
    files = g.proof_files(out)
    files.pop('diagnostic.json', None)
    if set(files) != g.BASE_OUTPUTS or sum((out/name).stat().st_size for name in files) > REPORT_BYTES:
        raise ValueError('foreign or oversized published arithmetic metadata')
    return dict(source=document['source'], request=document['request'], proof=document['proof'], model=document['model'],
                staged_model=document['staged_model'], draft=document['draft'], policy=document['policy'], plan_sha256=plan_sha,
                bindings=bindings, files=files, prior=prior_metadata(), runtime=child['runtime'], result=verdict, arms=arms)


def seal(out, output, document, roots, run, attempt, *, bindings, plan_sha, draft_snapshot, prior, **execution):
    path = output/'native.json'
    if native.linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size > 1024**2:
        raise ValueError('invalid arithmetic scratch metadata')
    child = raw.read_json(path)
    verify_metadata(document, child, bindings, plan_sha, prior)
    before = check_raw(output, child)
    records = [dict(arm=arm, cases=body.measurements(ArmRows(output, arm), roots['draft_reference'],
                    dict(rows=arm_rows(child, arm)), draft_snapshot)) for arm in ARMS]
    if check_raw(output, child) != before or raw.read_json(path) != child:
        raise ValueError('arithmetic scratch changed during comparison')
    (out/'rows').mkdir()
    (out/'rows/native.json').write_bytes(path.read_bytes())
    result = evidence(out, document, roots, bindings, plan_sha, records, prior)
    receipt = out/'diagnostic.json'
    write(receipt, dict(schema=SCHEMA, accepted=False, run_id=run, run_attempt=attempt, **result, **execution))
    try:
        replay(out, document, roots, run, attempt, prior=prior)
    except Exception:
        receipt.unlink(missing_ok=True)
        raise
    print(canonical(dict(diagnostic=SCHEMA, source=document['source']['revision'], run_id=run, **result['result'])).decode().strip())


def replay(out, document, roots, run, attempt, *, prior=None):
    from scripts.ci import glimmer_native as g
    if prior is None:
        prior = authenticate_prior(document['request'])
    path = out/'diagnostic.json'
    if native.linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size > 8*1024**2:
        raise ValueError('oversized or linked draft arithmetic diagnostic')
    report = raw.read_json(path)
    expected = dict(schema=SCHEMA, accepted=False, run_id=run, run_attempt=attempt,
                    **evidence(out, document, roots, report['bindings'], report['plan_sha256'], report['arms'], prior))
    rest = {'paths','compiled','executable_sha256','toolchain','build_preparation','discovery','discovery_argv','supervision','body_argv','execution','input_assessment'}
    if (report['accepted'] is not False or set(report) != set(expected)|rest
            or not raw.equivalent({k: report[k] for k in expected}, expected)
            or sum((out/name).stat().st_size for name in report['files'])+path.stat().st_size > REPORT_BYTES):
        raise ValueError('draft arithmetic diagnostic differs from sealed bounded evidence')
    _, _, _, inputs = g.replay_execution(out, document, report)
    g.verify_loaded(document, inputs, report['paths'])
    return dict(accepted=False, source=document['source'], request=document['request'], run_id=run, run_attempt=attempt,
                receipt_sha256=digest(path), prior=expected['prior'], result=expected['result'])


def fetch(coordinate, out, document, roots):
    from scripts.ci import glimmer_native as g
    g.adapter_ctrl.validate_coordinate(coordinate)
    source, run, attempt, aid = (coordinate[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    if document.get(FIELD) is None or document != g.plan('draft', document['request'], source):
        raise ValueError('wrong exact draft arithmetic diagnostic plan')
    actual = g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta = g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','success')
            or actual['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or meta['id'] != aid or meta['expired'] is not False or meta['workflow_run']['id'] != run
            or meta['workflow_run']['head_sha'] != source
            or meta['name'] != f'glimmer-nvfp4-draft-arithmetic-{source}-{run}-{attempt}'
            or meta['digest'] != 'sha256:'+coordinate['artifact_sha256']
            or not parity.integer(meta['size_in_bytes'],1,REPORT_BYTES)):
        raise ValueError('wrong draft arithmetic Actions provenance')
    data = g.archive_bytes(aid)
    if len(data) > REPORT_BYTES or hashlib.sha256(data).hexdigest() != coordinate['artifact_sha256']:
        raise ValueError('wrong bounded draft arithmetic archive')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        names = g.BASE_OUTPUTS|{'diagnostic.json'}
        if (set(archive.namelist()) != names or len(entries) != len(names) or sum(e.file_size for e in entries) > REPORT_BYTES
                or archive.getinfo('rows/native.json').file_size > 1024**2 or archive.getinfo('diagnostic.json').file_size > 8*1024**2):
            raise ValueError('draft arithmetic archive contains foreign or raw members')
        out.mkdir()
        (out/'rows').mkdir()
        for entry in entries:
            with (out/entry.filename).open('xb') as stream:
                stream.write(archive.read(entry))
    return replay(out, document, roots, run, attempt)
