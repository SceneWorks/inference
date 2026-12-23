"""Bounded nonqualifying DFlash2 body diagnosis on the exact failed NVFP4 pair.

All floating-point witnesses remain in the guarded runner's work directory.
Only fixed matrix identities, finite row metrics and the exact original gates
are sealed for diagnostic replay. They cannot qualify a native composition.
"""
import hashlib
import io
import json
import math
import zipfile

from scripts.ci import glimmer_draft_reference_artifact as draft
from scripts.ci import glimmer_draft_reference_formats as fmt
from scripts.ci import glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-nvfp4-draft-body-components-diagnostic-v1'
FIELD = 'nvfp4_draft_body_components'
POLICY = 'glimmer-draft-native-nvfp4-body-components-gpu1-v1'
ORIGINAL_POLICY = 'glimmer-draft-native-nvfp4-parity-gpu1-v1'
PRIOR = parity.coordinate('48d0d4707d7b2e754733e0fb86e816246265805e',51350585999,17672261630,
                          'e2e864908237c3fd04f26b8824b9d3adb4cf0d074ea94b0203929916705feaaf')
PRIOR_UNACCEPTED = 'e32432321e38c50f6b673e733dc410b518edf79e64b8098ce3c9a5ff227be2bc'
# The exact ValueError in the authenticated original Actions job log. The old
# comparator checked block_hidden before the per-layer internal matrices.
PRIOR_WORST = {'relative_rmse':0.18712521447260674,'peak_relative_abs':0.10433884297520661,
               'cosine_distance':0.0171298212433586}
CASE_NAMES = [case['name'] for case in fmt.CASES]
RAW_BYTES = 64*1024**2
REPORT_BYTES = 16*1024**2
SOURCES = ('scripts/ci/glimmer_nvfp4_draft_body.py', 'scripts/ci/glimmer_draft_reference_artifact.py',
           'scripts/ci/glimmer_draft_reference_formats.py','crates/llm/candle-llm/src/provider/glimmer/tests/native.rs',
           'crates/llm/candle-llm/src/models/block_draft.rs','crates/kernels/candle-quant-kernels/src/block_draft_kernels.cu',
           'crates/kernels/candle-quant-kernels/src/nvfp4_gemv.cu')


def route(kind,request):
    if request['policy']!=POLICY:
        return None
    parity.route(kind,dict(request,policy=ORIGINAL_POLICY))
    return dict(mode='mixed-nvfp4kv',cases=CASE_NAMES,raw_bytes=RAW_BYTES)


def prior_metadata():
    return dict(coordinate=PRIOR,unaccepted_sha256=PRIOR_UNACCEPTED,block_hidden_worst=PRIOR_WORST)


def authenticate_prior():
    from scripts.ci import glimmer_native as g

    source,run,attempt,aid=(PRIOR[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    actual=g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta=g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','failure')
            or actual['head_repository']['full_name'].lower()!='sceneworks/inference'
            or meta['id']!=aid or meta['expired'] is not False or meta['workflow_run']['id']!=run
            or meta['workflow_run']['head_sha']!=source or meta['name']!=f'glimmer-draft-native-diagnostic-{source}-{run}-{attempt}'
            or meta['digest']!='sha256:'+PRIOR['artifact_sha256'] or not parity.integer(meta['size_in_bytes'],1,REPORT_BYTES)):
        raise ValueError('wrong original failed NVFP4 draft body producer')
    data=g.archive_bytes(aid)
    if len(data)>REPORT_BYTES or hashlib.sha256(data).hexdigest()!=PRIOR['artifact_sha256']:
        raise ValueError('wrong original bounded draft failure archive')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist()
        if (len(entries)!=len(set(archive.namelist())) or sum(e.file_size for e in entries)>REPORT_BYTES
                or archive.getinfo('unaccepted.json').file_size>256*1024):
            raise ValueError('oversized or duplicate original draft failure evidence')
        failure=archive.read('unaccepted.json')
    expected=dict(accepted=False,failure='ValueError',kind='glimmer-draft-native',run_attempt=attempt,run_id=run,source_sha=source)
    if hashlib.sha256(failure).hexdigest()!=PRIOR_UNACCEPTED or json.loads(failure)!=expected:
        raise ValueError('original draft body failure identity changed')
    return prior_metadata()


def inventory():
    from scripts.ci import glimmer_native as g
    return g.draft_inventory()


def component_order(case):
    # Actual appendix runs all context K/V before the noncausal block.
    keys=['raw_embeddings','context_fc','context_norm']
    keys.extend(f'layer{i}_{part}' for i in range(5) for part in ('context_k_norm','context_k_rope','context_v'))
    keys.extend(f'layer{i}_{part}' for i in range(5) for part in ('attn_pre','q_norm','q_rope','k_norm','k_rope',
                                                              'attn_post','mlp_pre','mlp_post','residual'))
    keys.extend(('block_hidden','raw_logits','selector_hidden','selector_scores'))
    if set(keys)!=set(fmt.matrix_shapes(case))-{'candidate_ids'} or len(keys)!=len(set(keys)):
        raise ValueError('wrong draft body execution order')
    return keys


def verify_metadata(document,child,bindings,plan_sha):
    from scripts.ci import glimmer_native as g

    req=document['request']; geometry=route('draft',req)
    if geometry is None or document.get(FIELD)!=geometry or 'nvfp4_draft_parity' in document or 'nvfp4_draft_components' in document:
        raise ValueError('wrong exact NVFP4 body diagnostic plan')
    expected=dict(schema='glimmer-draft-native-child-v1',request=req,source=document['source'],model=document['model'],
                  proof=document['proof'],plan_sha256=plan_sha,bindings=bindings,inputs={},generation=dict(accepted=False,cases=CASE_NAMES))
    if (set(child)!=set(expected)|{'rows','runtime'} or any(child[k]!=value for k,value in expected.items())
            or child['generation']['accepted'] is not False):
        raise ValueError('draft body diagnostic child source, reference, or scope changed')
    names=inventory()
    if set(child['rows'])!=set(names):
        raise ValueError('wrong draft-only matrix inventory')
    for filename,shape in names.items():
        row=child['rows'][filename]
        if (set(row)!={'shape','sha256'} or row['shape']!=shape or any(type(n) is not int for n in row['shape'])
                or not parity.sha(row['sha256'])):
            raise ValueError('wrong exact draft body matrix identity')
    runtime=child['runtime']
    integers=parity.RUNTIME_INTEGERS-{'parity_extra_bytes'}
    parity.exact_keys(runtime,parity.RUNTIME_STRINGS|integers|parity.RUNTIME_NULLS,'draft body runtime')
    if (any(type(runtime[k]) is not str for k in parity.RUNTIME_STRINGS)
            or any(type(runtime[k]) is not int for k in integers)
            or any(runtime[k] is not None for k in parity.RUNTIME_NULLS)):
        raise ValueError('wrong typed standalone draft body runtime')
    g.quant_native.verify_identity(document,runtime)
    g.verify_pair(document,runtime)


def check_raw(output,child):
    if native.linked(output) or {p.name for p in output.iterdir()}!=set(child['rows'])|{'native.json'}:
        raise ValueError('foreign or missing draft body scratch files')
    total=0
    for filename,entry in child['rows'].items():
        path=output/filename; extent=path.stat().st_size
        if (native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or digest(path)!=entry['sha256']
                or (filename.endswith(('.f32le','.i32le')) and extent!=4*math.prod(entry['shape']))
                or (filename.endswith('.json') and extent>64*1024)):
            raise ValueError('wrong draft body scratch extent or byte digest')
        total+=extent
    if total>RAW_BYTES:
        raise ValueError('draft body scratch exceeds frozen cap')
    return total


def row_measurements(reference_path,native_path,shape,key):
    limits=fmt.limits_for(key)
    result=[]
    with reference_path.open('rb') as reference,native_path.open('rb') as observed:
        for _ in range(shape[0]):
            a,b=draft.row(reference,shape[1]),draft.row(observed,shape[1])
            aa,bb=math.fsum(x*x for x in a),math.fsum(x*x for x in b)
            diff=[x-y for x,y in zip(a,b,strict=True)]
            rms=math.sqrt(math.fsum(x*x for x in diff)/len(a))
            cosine=(0. if aa==bb==0. else 1. if aa==0. or bb==0. else
                    max(0.,min(2.,1.-math.fsum(x*y for x,y in zip(a,b,strict=True))/math.sqrt(aa*bb))))
            result.append(dict(relative_rmse=rms/max(fmt.DENOMINATOR_FLOOR,math.sqrt(aa/len(a))),
                               peak_relative_abs=max(map(abs,diff))/max(fmt.DENOMINATOR_FLOOR,max(map(abs,a))),
                               cosine_distance=cosine))
    # Keep the diagnostic's extra row identification identical to the original
    # independent acceptance calculation without editing its producer closure.
    worst={metric:max(r[metric] for r in result) for metric in limits}
    try:
        actual=draft.compare_native_matrix(reference_path,native_path,shape,key)
    except ValueError as error:
        if str(error)!=f'native DFlash2 {key} exceeds frozen numerical acceptance: {worst}' or all(worst[k]<=limits[k] for k in limits):
            raise
    else:
        if actual!=worst or any(worst[k]>limits[k] for k in limits):
            raise ValueError('diagnostic row measurements disagree with frozen native comparator')
    return result


def matrix_summary(rows,limits):
    ratios=[max(row[k]/limits[k] for k in limits) for row in rows]
    worst={k:max(row[k] for row in rows) for k in limits}
    return dict(worst=worst,ratios=ratios,first_failed_row=next((i for i,row in enumerate(rows) if any(row[k]>limits[k] for k in limits)),None))


def selector_status(reference,output,case,books):
    # Keep only fixed status codes and bounded metrics; never publish IDs,
    # raw codebook rows or a freeform error emitted by a child.
    names=fmt.matrix_shapes(case)
    candidates=output/draft.matrix_file(case,'candidate_ids')
    list(draft.candidate_rows(candidates,names['candidate_ids']))
    try:
        ambiguity=draft.compare_candidates(reference,output/draft.matrix_file(case,'raw_logits'),candidates,case)
    except ValueError:
        candidate=dict(passed=False,ambiguity=None)
    else:
        candidate=dict(passed=True,ambiguity=ambiguity)
    try:
        axis=draft.compare_actual_selector(reference,output,case,books)
    except ValueError:
        selector=dict(passed=False,peak_bound_fraction=None)
    else:
        selector=dict(passed=True,peak_bound_fraction=axis['score_axis_max_bound_fraction'])
    return candidate,selector


def measurements(output,reference,child,draft_snapshot):
    records=[]
    with draft.SelectorCodebooks(reference,draft_snapshot) as books:
        for case in fmt.CASES:
            planes=[]; candidate,selector=selector_status(reference,output,case,books)
            for key in component_order(case):
                filename=draft.matrix_file(case,key); shape=fmt.matrix_shapes(case)[key]; limits=fmt.limits_for(key)
                expected=reference/filename; observed=output/filename
                rows=row_measurements(expected,observed,shape,key)
                planes.append(dict(key=key,shape=shape,limits=limits,reference_sha256=digest(expected),
                                   native_sha256=child['rows'][filename]['sha256'],rows=rows,**matrix_summary(rows,limits)))
            records.append(dict(case=case['name'],candidate=candidate,selector=selector,planes=planes))
    return records


def verify_selector_status(case,value,other):
    parity.exact_keys(value,('passed','ambiguity'),'body candidate result')
    parity.exact_keys(other,('passed','peak_bound_fraction'),'body selector result')
    if (type(value['passed']) is not bool or type(other['passed']) is not bool
            or (value['passed'] and not parity.integer(value['ambiguity'],0,case['block_rows']-1))
            or (not value['passed'] and value['ambiguity'] is not None)
            or (other['passed'] and (type(other['peak_bound_fraction']) not in (int,float)
                                     or not math.isfinite(other['peak_bound_fraction']) or not 0<=other['peak_bound_fraction']<=1))
            or (not other['passed'] and other['peak_bound_fraction'] is not None)):
        raise ValueError('wrong bounded draft selector diagnostic status')


def verify_records(records,reference,child):
    if not isinstance(records,list) or len(records)!=len(fmt.CASES):
        raise ValueError('wrong draft body diagnostic case inventory')
    first_original=None
    for case,record in zip(fmt.CASES,records,strict=True):
        parity.exact_keys(record,('case','candidate','selector','planes'),'draft body case')
        ordered=component_order(case)
        if (record['case']!=case['name'] or not isinstance(record['planes'],list) or len(record['planes'])!=len(ordered)):
            raise ValueError('wrong exact draft body case or plane order')
        verify_selector_status(case,record['candidate'],record['selector'])
        for key,plane in zip(ordered,record['planes'],strict=True):
            parity.exact_keys(plane,('key','shape','limits','reference_sha256','native_sha256','rows','worst','ratios','first_failed_row'),'numeric draft body plane')
            filename=draft.matrix_file(case,key); shape=fmt.matrix_shapes(case)[key]; limits=fmt.limits_for(key)
            if (plane['key']!=key or plane['shape']!=shape or any(type(n) is not int for n in plane['shape'])
                    or plane['limits']!=limits or plane['reference_sha256']!=digest(reference/filename)
                    or plane['native_sha256']!=child['rows'][filename]['sha256']
                    or not isinstance(plane['rows'],list) or len(plane['rows'])!=shape[0]):
                raise ValueError('wrong exact draft component reference/native digest or shape')
            for row in plane['rows']:
                parity.exact_keys(row,limits,'numeric draft body row')
                if any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in row.values()) or row['cosine_distance']>2:
                    raise ValueError('invalid bounded draft body metric')
            calculated=matrix_summary(plane['rows'],limits)
            declared={k:plane[k] for k in calculated}
            if declared!=calculated or not raw.equivalent(declared,calculated):
                raise ValueError('draft component ratios/worst/first failure disagree with actual reported rows')
        # Reconstruct the original comparator's fail-fast order separately from
        # execution order. It checked candidate logits, then outputs, then taps.
        if first_original is None:
            planes={p['key']:p for p in record['planes']}
            if not record['candidate']['passed']:
                logits=planes['raw_logits']
                first_original=(dict(case=case['name'],key='raw_logits',worst=logits['worst'])
                                if logits['first_failed_row'] is not None else dict(case=case['name'],key='candidate_ids',worst=None))
            else:
                for key in fmt.matrix_shapes(case):
                    if key!='candidate_ids' and planes[key]['first_failed_row'] is not None:
                        first_original=dict(case=case['name'],key=key,worst=planes[key]['worst'])
                        break
                if first_original is None and not record['selector']['passed']:
                    first_original=dict(case=case['name'],key='actual_selector_scores',worst=None)
    reproduced=(first_original is not None and first_original['key']=='block_hidden' and first_original['worst']==PRIOR_WORST)
    earliest=None
    if reproduced:
        record,=[r for r in records if r['case']==first_original['case']]
        first=next(p for p in record['planes'] if p['first_failed_row'] is not None)
        row=first['first_failed_row']; earliest=dict(case=record['case'],key=first['key'],row=row,ratio=first['ratios'][row],metrics=first['rows'][row])
    return dict(accepted=False,reproduced_original=reproduced,first_original_failure=first_original,first_component_failure=earliest)


def evidence(out,document,roots,bindings,plan_sha,records):
    from scripts.ci import glimmer_native as g
    if (g.reference_binding(document,roots)!=bindings or (out/'plan.json').read_bytes()!=canonical(document)
            or digest(out/'plan.json')!=plan_sha or (out/'receipt.json').exists()):
        raise ValueError('draft body diagnostic source or reference changed')
    path=out/'rows/native.json'
    if (native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>512*1024
            or {entry.name for entry in path.parent.iterdir()}!={'native.json'}):
        raise ValueError('draft body diagnostic may publish only child digest metadata')
    child=raw.read_json(path)
    verify_metadata(document,child,bindings,plan_sha)
    verdict=verify_records(records,roots['draft_reference'],child)
    files=g.proof_files(out);files.pop('diagnostic.json',None)
    if set(files)!=g.BASE_OUTPUTS or sum((out/name).stat().st_size for name in files)>REPORT_BYTES:
        raise ValueError('draft body diagnostic has foreign or oversized published metadata')
    return dict(source=document['source'],request=document['request'],proof=document['proof'],model=document['model'],
                staged_model=document['staged_model'],draft=document['draft'],policy=document['policy'],plan_sha256=plan_sha,
                bindings=bindings,files=files,prior_failure=prior_metadata(),runtime=child['runtime'],result=verdict,cases=records)


def seal(out,output,document,roots,run,attempt,*,bindings,plan_sha,draft_snapshot,**execution):
    path=output/'native.json'
    if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>512*1024:
        raise ValueError('invalid draft body scratch metadata')
    child=raw.read_json(path);verify_metadata(document,child,bindings,plan_sha)
    before=check_raw(output,child)
    records=measurements(output,roots['draft_reference'],child,draft_snapshot)
    if check_raw(output,child)!=before or raw.read_json(path)!=child:
        raise ValueError('draft body scratch changed during comparison')
    (out/'rows').mkdir();(out/'rows/native.json').write_bytes(path.read_bytes())
    result=evidence(out,document,roots,bindings,plan_sha,records)
    receipt=out/'diagnostic.json'
    write(receipt,dict(schema=SCHEMA,accepted=False,run_id=run,run_attempt=attempt,**result,**execution))
    try:
        replay(out,document,roots,run,attempt,prior=prior_metadata())
    except Exception:
        receipt.unlink(missing_ok=True)
        raise
    print(canonical(dict(diagnostic=SCHEMA,run_id=run,source=document['source']['revision'],**result['result'])).decode().strip())


def replay(out,document,roots,run,attempt,*,prior=None):
    from scripts.ci import glimmer_native as g

    if prior is None:
        prior=authenticate_prior()
    path=out/'diagnostic.json'
    if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>4*1024**2:
        raise ValueError('oversized or linked draft body diagnostic receipt')
    report=raw.read_json(path)
    expected=dict(schema=SCHEMA,accepted=False,run_id=run,run_attempt=attempt,
                  **evidence(out,document,roots,report['bindings'],report['plan_sha256'],report['cases']))
    rest={'paths','compiled','executable_sha256','toolchain','build_preparation','discovery','discovery_argv','supervision','body_argv','execution','input_assessment'}
    if (report['accepted'] is not False or set(report)!=set(expected)|rest or prior!=expected['prior_failure']
            or not raw.equivalent({k:report[k] for k in expected},expected)
            or sum((out/name).stat().st_size for name in report['files'])+path.stat().st_size>REPORT_BYTES):
        raise ValueError('draft body diagnostic receipt differs from sealed bounded evidence')
    _,_,_,inputs=g.replay_execution(out,document,report)
    g.verify_loaded(document,inputs,report['paths'])
    return dict(accepted=False,source=document['source'],request=document['request'],run_id=run,run_attempt=attempt,
                receipt_sha256=digest(path),prior_failure=prior,result=expected['result'])


def fetch(coordinate,out,document,roots):
    from scripts.ci import glimmer_native as g
    g.adapter_ctrl.validate_coordinate(coordinate)
    source,run,attempt,aid=(coordinate[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    if document.get(FIELD) is None or document!=g.plan('draft',document['request'],source):
        raise ValueError('wrong exact draft body diagnostic source or plan')
    actual=g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta=g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','success')
            or actual['head_repository']['full_name'].lower()!='sceneworks/inference'
            or meta['id']!=aid or meta['expired'] is not False or meta['workflow_run']['id']!=run or meta['workflow_run']['head_sha']!=source
            or meta['name']!=f'glimmer-nvfp4-draft-body-components-{source}-{run}-{attempt}'
            or meta['digest']!='sha256:'+coordinate['artifact_sha256'] or not parity.integer(meta['size_in_bytes'],1,REPORT_BYTES)):
        raise ValueError('wrong draft body diagnostic Actions provenance')
    data=g.archive_bytes(aid)
    if len(data)>REPORT_BYTES or hashlib.sha256(data).hexdigest()!=coordinate['artifact_sha256']:
        raise ValueError('wrong bounded draft body diagnostic archive')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist(); names=g.BASE_OUTPUTS|{'diagnostic.json'}
        if (set(archive.namelist())!=names or len(entries)!=len(names) or sum(e.file_size for e in entries)>REPORT_BYTES
                or archive.getinfo('rows/native.json').file_size>512*1024 or archive.getinfo('diagnostic.json').file_size>4*1024**2):
            raise ValueError('draft body diagnostic archive contains foreign/raw files')
        out.mkdir();(out/'rows').mkdir()
        for entry in entries:
            with (out/entry.filename).open('xb') as stream:
                stream.write(archive.read(entry))
    return replay(out,document,roots,run,attempt)
