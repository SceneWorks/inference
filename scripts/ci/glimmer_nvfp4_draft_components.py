"""Guarded, scalar-only first-block Glimmer NVFP4 verification diagnosis."""
import hashlib
import io
import json
import math
import zipfile

from scripts.ci import glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-nvfp4-draft-components-diagnostic-v1'
FIELD = 'nvfp4_draft_components'
SOURCE = '4d49269e61fa4e3d078ab526b5cbef3167299b45'
REPORT_BYTES = 16 * 1024**2
SCRATCH_BYTES = 32 * 1024**2
SOURCES = ('scripts/ci/glimmer_nvfp4_draft_components.py', *parity.SOURCES,
           'crates/llm/candle-llm/src/glimmer_parity/components.rs',
           'crates/llm/candle-llm/src/models/llama/glimmer_components.rs',
           'crates/llm/candle-llm/src/models/llama.rs',
           'crates/llm/candle-llm/src/primitives/attention.rs',
           'crates/layers/candle-layers/src/attention.rs')
POLICIES = {
    'glimmer-draft-native-nvfp4-components-gpu0-v1': dict(
        parity_policy='glimmer-draft-native-nvfp4-parity-gpu0-v1',
        coordinate=parity.coordinate(SOURCE,51336373808,17664282045,
                                     '0426b92b68f1bd43bb1eff34de2f02ac05d76fd8ccbb4a0ff112e370dd322fad'),
        diagnostic_sha256='2c6dd0c0d51aafde6e3222150df935554eebc662d3debe39a513979ba5b8ed7d',
        child_sha256='18878be491d54350d6d9e8a08e93bf41eb7d41e7127f26184c7d3242f7ea1081',
        plan_sha256='e4ae9f56678a6708add5318c8123c99ef393967daa26fb4b73f066ae7221a593',
        first_difference=dict(generated_index=19,ordinary_id=8198,selected_id=24302,step=5,row=2)),
    'glimmer-draft-native-nvfp4-components-gpu1-v1': dict(
        parity_policy='glimmer-draft-native-nvfp4-parity-gpu1-v1',
        coordinate=parity.coordinate(SOURCE,51336373961,17665340996,
                                     'c412898370a045b6417e19ed454768133489a612da328511c495f0ef17a8bde6'),
        diagnostic_sha256='cdced072a535c4d32a9bb7f138f0019ae6ea29b4e1dfa3427e6de1f7d129786d',
        child_sha256='11ea9bd00924d62f1ed7bda2d7c60afca9547e309d99a99da3c4809c7b47125a',
        plan_sha256='7186df60468b186bdc2dd288c04c62be75655d188b75717d36eecdf6236e7a43',
        first_difference=dict(generated_index=3,ordinary_id=33692,selected_id=2991,step=0,row=2)),
}


def route(kind,request):
    selected=POLICIES.get(request['policy'])
    if selected is None:
        return None
    geometry=parity.route(kind,dict(request,policy=selected['parity_policy']))
    return dict(**geometry,focus_step=0,layers=[0,1])


def card(request):
    return parity.POLICIES[POLICIES[request['policy']]['parity_policy']]['card']


def prior_request(request):
    return dict(request,source_sha=SOURCE,policy=POLICIES[request['policy']]['parity_policy'])


def prior_metadata(request):
    selected=POLICIES[request['policy']]
    return dict(coordinate=selected['coordinate'],diagnostic_sha256=selected['diagnostic_sha256'],
                child_sha256=selected['child_sha256'],plan_sha256=selected['plan_sha256'])


def authenticate_prior(request):
    """Authenticate the exact already replayed nonqualifying parity artifact.

    The pinned prior child provides the stock traces, not a native release
    receipt or an exception to current source closure verification.
    """
    from scripts.ci import glimmer_native as g

    prior=POLICIES[request['policy']]
    old_request=prior_request(request)
    original=parity.check_prior(old_request)
    coord=prior['coordinate']
    source,run,attempt,aid=(coord[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    actual=g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta=g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','success')
            or actual['head_repository']['full_name'].lower()!='sceneworks/inference'
            or meta['id']!=aid or meta['expired'] is not False or meta['workflow_run']['id']!=run
            or meta['workflow_run']['head_sha']!=source or meta['name']!=f'glimmer-nvfp4-draft-parity-{source}-{run}-{attempt}'
            or meta['digest']!='sha256:'+coord['artifact_sha256'] or not parity.integer(meta['size_in_bytes'],1,parity.ARCHIVE_BYTES)):
        raise ValueError('wrong original NVFP4 parity diagnostic Actions provenance')
    data=g.archive_bytes(aid)
    if len(data)>parity.ARCHIVE_BYTES or hashlib.sha256(data).hexdigest()!=coord['artifact_sha256']:
        raise ValueError('wrong original bounded NVFP4 parity archive')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist()
        if len(entries)!=len(set(archive.namelist())) or sum(f.file_size for f in entries)>parity.ARCHIVE_BYTES:
            raise ValueError('unexpected original NVFP4 parity archive extent')
        metadata={}
        for name,expected in (('diagnostic.json',prior['diagnostic_sha256']),('rows/native.json',prior['child_sha256']),('plan.json',prior['plan_sha256'])):
            if archive.getinfo(name).file_size>8*1024**2:
                raise ValueError('oversized original NVFP4 parity metadata')
            data=archive.read(name)
            if hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError('original NVFP4 parity selected evidence digest changed')
            metadata[name]=json.loads(data)
        report,child,document=(metadata[name] for name in ('diagnostic.json','rows/native.json','plan.json'))
        names=g.BASE_OUTPUTS|{'diagnostic.json'}|{'rows/'+name for name in parity.raw_inventory(child['generation']['control'])}
        if set(archive.namelist())!=names:
            raise ValueError('unexpected original NVFP4 parity artifact inventory')
    if (report['accepted'] is not False or report['schema']!=parity.SCHEMA
            or report['run_id']!=run or report['run_attempt']!=attempt or report['source']['revision']!=SOURCE
            or document['source']!=report['source'] or document['request']!=old_request or report['request']!=old_request
            or document[parity.FIELD]!=parity.route('draft',old_request) or report['prior_failure']!=original
            or report['plan_sha256']!=prior['plan_sha256'] or report['files']['rows/native.json']!=prior['child_sha256']
            or child['plan_sha256']!=prior['plan_sha256'] or child['request']!=old_request or child['source']!=report['source']
            or child['bindings']!=report['bindings'] or child['generation']['first_difference']!=prior['first_difference']
            or report['result']['first_difference']!=prior['first_difference'] or child['generation']['accepted'] is not False):
        raise ValueError('original NVFP4 parity artifact did not bind the selected failed stock history')
    return child


# These are logical row planes of the pinned local BF16-KV Glimmer layers.
# Weight/codebook/cache payloads are never report content.
WIDTHS = {
    'input':6656,'norm':6656,'q':4096,'k':256,'v':256,'q_norm':4096,'k_norm':256,'q_scaled':4096,
    'q_rope':4096,'k_rope':256,'attention_f32':4096,'attention':4096,'gate':4096,'gate_sigmoid':4096,'o_in':4096,
    'o':6656,'post_attn':6656,'residual':6656,'pre_ff':6656,'mlp_gate':19968,'up':19968,'down_in':19968,
    'down':6656,'post_ff':6656,'tap':6656,
}
ORDER = ('input','norm','q','k','v','q_norm','k_norm','q_scaled','q_rope','k_rope','cache_keys','cache_values','scores','probabilities',
         'attention_f32','attention','gate','gate_sigmoid','o_in','o','post_attn','residual','pre_ff','mlp_gate','up',
         'down_in','down','post_ff','tap')
ATTENTION = ('scores','probabilities','attention_f32','attention')
F32 = {'scores','probabilities','attention_f32'}
CACHE = {'cache_keys','cache_values'}


def compare_plane(value, plane, visible):
    if plane in CACHE:
        parity.exact_keys(value,('dtype','shape','block_sha256','serial_sha256','changed'),'cache plane')
        count=2*visible*128
        if (value['dtype']!='bf16' or value['shape']!=[count] or type(value['shape'][0]) is not int
                or not all(parity.sha(value[key]) for key in ('block_sha256','serial_sha256'))
                or not parity.integer(value['changed'],0,count)
                or (value['changed']==0)!=(value['block_sha256']==value['serial_sha256'])):
            raise ValueError('wrong NVFP4 cache plane hash or geometry')
        return
    parity.exact_keys(value,('dtype','shape','block_sha256','serial_sha256','changed','max_abs','rmse',
                             'first_changed','peak_index','block_at_peak','serial_at_peak'),'component plane')
    shape=[32,visible] if plane in ('scores','probabilities') else [WIDTHS[plane]]
    count=math.prod(shape)
    numbers=[value[k] for k in ('max_abs','rmse','block_at_peak','serial_at_peak')]
    if (value['dtype']!=('f32' if plane in F32 else 'bf16') or value['shape']!=shape
            or any(type(n) is not int for n in value['shape'])
            or not all(parity.sha(value[k]) for k in ('block_sha256','serial_sha256'))
            or not parity.integer(value['changed'],0,count) or not parity.integer(value['peak_index'],0,count-1)
            or any(type(n) not in (float,int) or not math.isfinite(n) for n in numbers)
            or value['max_abs']<0 or value['rmse']<0 or value['rmse']>value['max_abs']+max(1e-12,value['max_abs']*1e-12)
            or value['rmse']+max(1e-12,value['max_abs']*1e-12)<value['max_abs']/math.sqrt(count)
            or not math.isclose(abs(value['block_at_peak']-value['serial_at_peak']),value['max_abs'],rel_tol=1e-12,abs_tol=1e-12)):
        raise ValueError('wrong finite NVFP4 component comparison shape, metric or digest')
    if value['changed']==0:
        if value['first_changed'] is not None or value['block_sha256']!=value['serial_sha256'] or value['max_abs']!=0 or value['rmse']!=0:
            raise ValueError('inconsistent bitwise-equal NVFP4 component comparison')
    elif not parity.integer(value['first_changed'],0,count-1) or value['block_sha256']==value['serial_sha256']:
        raise ValueError('inconsistent changed NVFP4 component comparison')


def verify_planes(control, base, rows):
    observed=control['components']; same_input=control['same_input_attention']
    if (not isinstance(observed,list) or not isinstance(same_input,list) or len(observed)!=2*rows or len(same_input)!=2*rows):
        raise ValueError('wrong L0/L1 NVFP4 component row inventory')
    result=[]
    for index,(actual,matched) in enumerate(zip(observed,same_input,strict=True)):
        layer,r=divmod(index,rows); visible=base+r+1
        parity.exact_keys(actual,('layer','row','planes'),'component row')
        parity.exact_keys(matched,('layer','row','q_sha256','visible_key_sha256','visible_value_sha256','future_nonzero','planes'),'same-input attention row')
        for item in (actual,matched):
            if not parity.integer(item['layer'],layer,layer) or not parity.integer(item['row'],r,r):
                raise ValueError('wrong L0/L1 NVFP4 component layer or token row')
        parity.exact_keys(actual['planes'],ORDER,'actual component plane inventory')
        parity.exact_keys(matched['planes'],ATTENTION,'same-input attention inventory')
        for name in ORDER:
            compare_plane(actual['planes'][name],name,visible)
        tap=actual['planes']['tap']
        if (tap['block_sha256']!=control['block_rows'][r]['layer_sha256'][layer]
                or tap['serial_sha256']!=control['serial_rows'][r]['layer_sha256'][layer]):
            raise ValueError('component output digest does not bind actual block and serial layer predictor')
        for name in ATTENTION:
            compare_plane(matched['planes'][name],name,visible)
            if matched['planes'][name]['block_sha256']!=actual['planes'][name]['block_sha256']:
                raise ValueError('same-input control does not bind actual block attention plane')
        if (not all(parity.sha(matched[k]) for k in ('q_sha256','visible_key_sha256','visible_value_sha256'))
                or matched['q_sha256']!=actual['planes']['q_rope']['block_sha256']
                or matched['visible_key_sha256']!=actual['planes']['cache_keys']['block_sha256']
                or matched['visible_value_sha256']!=actual['planes']['cache_values']['block_sha256']
                or not parity.integer(matched['future_nonzero'],0,0)):
            raise ValueError('same-input attention does not bind block Q / legal prefix geometry')
        changes=[name for name in ORDER if actual['planes'][name]['changed']]
        attention_changes=[name for name in ATTENTION if matched['planes'][name]['changed']]
        result.append(dict(layer=layer,row=r,position=base+r,first_changed=changes[0] if changes else None,
                           first_same_input_attention_change=attention_changes[0] if attention_changes else None,
                           first_component_metrics=actual['planes'][changes[0]] if changes else None,
                           first_same_input_attention_metrics=matched['planes'][attention_changes[0]] if attention_changes else None,
                           future_nonzero=matched['future_nonzero'],changed_planes=changes,
                           same_input_attention_changes=attention_changes))
    capture_bytes=4*(2*sum(math.prod(plane['shape']) for item in observed for plane in item['planes'].values())
                     +sum(math.prod(plane['shape']) for item in same_input for plane in item['planes'].values()))
    if not parity.integer(control['component_capture_bytes'],capture_bytes,capture_bytes) or capture_bytes>SCRATCH_BYTES:
        raise ValueError('NVFP4 component capture byte accounting differs from exact observed planes')
    return result


def same_stock_run(current,previous,prompt,tokens,selected):
    parity.verify_run(current,prompt,tokens,selected=selected)
    if any(current[k]!=previous[k] for k in parity.RUN_KEYS-{'elapsed_ns'}):
        raise ValueError('current NVFP4 component diagnostic stock run differs from authenticated parity producer')


def verify_stock(generation, previous, geometry):
    parity.exact_keys(generation,('accepted','case','prompt_token_ids','baseline_token_ids','selected_token_ids','baseline','selected',
                                  'replay','baseline_initial','selected_initial','baseline_steps','steps','first_difference','control'), 'component generation')
    frozen,=[case for case in raw.cases() if case['name']==geometry['case']]
    prompt=frozen['input_ids']; mode=geometry['mode']
    if (generation['accepted'] is not False or generation['case']!=geometry['case'] or generation['prompt_token_ids']!=prompt
            or any(type(token) is not int for token in generation['prompt_token_ids'])):
        raise ValueError('wrong actual frozen NVFP4 component diagnostic prompt or acceptance state')
    for arm,tokens,initial,steps,selected in (('baseline','baseline_token_ids','baseline_initial','baseline_steps',False),
                                               ('selected','selected_token_ids','selected_initial','steps',True)):
        generated=generation[tokens]
        same_stock_run(generation[arm],previous[arm],prompt,generated,selected)
        parity.verify_steps(generation[steps],generation[initial],generated,prompt,mode,selected=selected)
        if any(generation[k]!=previous[k] for k in (tokens,initial,steps)):
            raise ValueError('current NVFP4 diagnostic predictor/cache trace differs from authenticated stock history')
    same_stock_run(generation['replay'],generation['selected'],prompt,generation['selected_token_ids'],True)
    difference=parity.first_difference(generation['baseline_token_ids'],generation['selected_token_ids'],generation['steps'])
    if (generation['first_difference']!=difference or difference!=previous['first_difference']
            or not isinstance(difference,dict) or any(type(value) is not int for value in generation['first_difference'].values())):
        raise ValueError('current NVFP4 component diagnostic first greedy mismatch differs from authenticated parity run')
    return difference


def verify_control(control,generation,geometry):
    parity.exact_keys(control,('step','cache_before','clone_before','clone_after_rollback','block_cache','serial_cache','snapshot_bytes',
                               'mirror_bytes','block_rows','serial_rows','ordinary_rows','components','same_input_attention',
                               'component_capture_bytes'),'first-block component control')
    mode=geometry['mode']; step=generation['steps'][0]; base=step['base']; rows=len(step['rows'])
    valid=len(step['committed_ids']); ordinary=generation['baseline_steps'][:valid]
    if (not parity.integer(control['step'],0,0) or not parity.integer(rows,parity.DEPTH+1,parity.DEPTH+1)
            or control['cache_before']!=step['cache_before'] or control['cache_before']!=ordinary[0]['cache_before']
            or control['clone_before']!=control['cache_before'] or control['clone_after_rollback']!=control['clone_before']
            or control['block_rows']!=step['rows'] or not isinstance(control['serial_rows'],list) or len(control['serial_rows'])!=rows
            or control['ordinary_rows']!=[entry['rows'][0] for entry in ordinary]):
        raise ValueError('first-block component diagnostic lacks identical original live cache and actual row controls')
    snapshot=parity.verify_cache(control['clone_before'],mode,base)
    for key in ('cache_before','clone_after_rollback'):
        parity.verify_cache(control[key],mode,base)
    for key in ('block_cache','serial_cache'):
        parity.verify_cache(control[key],mode,base+rows)
    if (not parity.integer(control['snapshot_bytes'],snapshot,snapshot)
            or not parity.integer(control['mirror_bytes'],snapshot,parity.CACHE_BYTES-snapshot)
            or not parity.integer(control['component_capture_bytes'],1,SCRATCH_BYTES)):
        raise ValueError('first-block component diagnostic exceeds bounded snapshot/mirror/component scratch')
    for r,row in enumerate(control['serial_rows']):
        parity.verify_row(row,base+r)
        parity.verify_row(control['block_rows'][r],base+r)
    for r,row in enumerate(control['ordinary_rows']):
        parity.verify_row(row,base+r)
    comparisons=verify_planes(control,base,rows)
    serial_matches=[serial==stock for serial,stock in zip(control['serial_rows'][:valid],control['ordinary_rows'],strict=True)]
    return dict(step=0,base=base,rows=rows,valid_ordinary_rows=valid,serial_matches_ordinary=serial_matches,
                provisional_cache_changed_layers=parity.changed_layers(control['block_cache'],control['serial_cache']),
                component_capture_bytes=control['component_capture_bytes'],snapshot_bytes=control['snapshot_bytes'],mirror_bytes=control['mirror_bytes'],
                comparisons=comparisons)


def verify_child(document,output,bindings,plan_sha,previous):
    req=document['request']; geometry=route('draft',req)
    if geometry is None or document.get(FIELD)!=geometry or parity.FIELD in document:
        raise ValueError('wrong exact NVFP4 first-block component route')
    path=output/'native.json'
    if (native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>8*1024**2
            or {entry.name for entry in output.iterdir()}!={'native.json'}):
        raise ValueError('first-block component diagnostic must publish only bounded scalar and digest metadata')
    child=raw.read_json(path)
    expected=dict(schema='glimmer-draft-native-child-v1',request=req,source=document['source'],proof=document['proof'],
                  model=document['model'],plan_sha256=plan_sha,bindings=bindings,inputs={},rows={})
    if (set(child)!=set(expected)|{'runtime','generation'} or any(child[k]!=v for k,v in expected.items())
            or bindings!=previous['bindings']):
        raise ValueError('NVFP4 component diagnostic source/plan/references or raw inventory differs')
    runtime=child['runtime']
    parity.verify_runtime(document,runtime)
    generation=child['generation']
    difference=verify_stock(generation,previous['generation'],geometry)
    result=verify_control(generation['control'],generation,geometry)
    return dict(accepted=False,case=geometry['case'],mode=geometry['mode'],runtime=runtime,
                first_difference=difference,control=result)


def evidence(out,document,roots,bindings,plan_sha,previous):
    from scripts.ci import glimmer_native as g

    if (g.reference_binding(document,roots)!=bindings or (out/'plan.json').read_bytes()!=canonical(document)
            or digest(out/'plan.json')!=plan_sha or (out/'receipt.json').exists()):
        raise ValueError('first-block component source, plan or independent binding changed')
    result=verify_child(document,out/'rows',bindings,plan_sha,previous)
    files=g.proof_files(out)
    files.pop('diagnostic.json',None)
    if set(files)!=g.BASE_OUTPUTS or sum((out/name).stat().st_size for name in files)>REPORT_BYTES:
        raise ValueError('first-block component diagnostic has unexpected files or oversized scalar evidence')
    return dict(source=document['source'],request=document['request'],proof=document['proof'],model=document['model'],
                staged_model=document['staged_model'],draft=document['draft'],policy=document['policy'],
                plan_sha256=plan_sha,bindings=bindings,files=files,result=result,prior_parity=prior_metadata(document['request']))


def seal(out,document,roots,run,attempt,*,previous,bindings,plan_sha,**execution):
    result=evidence(out,document,roots,bindings,plan_sha,previous)
    path=out/'diagnostic.json'
    write(path,dict(schema=SCHEMA,accepted=False,run_id=run,run_attempt=attempt,**result,**execution))
    try:
        replay(out,document,roots,run,attempt,previous=previous)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    print(canonical(dict(accepted=False,diagnostic=SCHEMA,run_id=run,source=document['source']['revision'])).decode().strip())


def replay(out,document,roots,run,attempt,*,previous=None):
    from scripts.ci import glimmer_native as g

    if previous is None:
        previous=authenticate_prior(document['request'])
    path=out/'diagnostic.json'
    if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>8*1024**2:
        raise ValueError('first-block component diagnostic receipt is oversized or linked')
    report=raw.read_json(path)
    expected=dict(schema=SCHEMA,accepted=False,run_id=run,run_attempt=attempt,
                  **evidence(out,document,roots,report['bindings'],report['plan_sha256'],previous))
    remaining={'paths','compiled','executable_sha256','toolchain','build_preparation','discovery','discovery_argv',
               'supervision','body_argv','execution','input_assessment'}
    if (report.get('accepted') is not False or set(report)!=set(expected)|remaining
            or not raw.equivalent({k:report[k] for k in expected},expected)
            or sum((out/name).stat().st_size for name in report['files'])+path.stat().st_size>REPORT_BYTES):
        raise ValueError('first-block NVFP4 diagnostic receipt differs from actual bounded source evidence')
    _,_,_,inputs=g.replay_execution(out,document,report)
    g.verify_loaded(document,inputs,report['paths'])
    return dict(accepted=False,source=document['source'],request=document['request'],run_id=run,run_attempt=attempt,
                receipt_sha256=digest(path),prior_parity=expected['prior_parity'],result=expected['result'])


def fetch(coordinate,out,document,roots):
    from scripts.ci import glimmer_native as g

    g.adapter_ctrl.validate_coordinate(coordinate)
    source,run,attempt,aid=(coordinate[key] for key in ('source_sha','run_id','run_attempt','artifact_id'))
    if document.get(FIELD) is None or document!=g.plan('draft',document['request'],source):
        raise ValueError('wrong exact NVFP4 first-block component source or plan')
    actual=g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta=g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','success')
            or actual['head_repository']['full_name'].lower()!='sceneworks/inference'
            or meta['id']!=aid or meta['expired'] is not False or meta['workflow_run']['id']!=run
            or meta['workflow_run']['head_sha']!=source or meta['name']!=f'glimmer-nvfp4-draft-components-{source}-{run}-{attempt}'
            or meta['digest']!='sha256:'+coordinate['artifact_sha256']
            or not parity.integer(meta['size_in_bytes'],1,REPORT_BYTES)):
        raise ValueError('wrong first-block component diagnostic artifact provenance')
    data=g.archive_bytes(aid)
    if len(data)>REPORT_BYTES or hashlib.sha256(data).hexdigest()!=coordinate['artifact_sha256']:
        raise ValueError('first-block component diagnostic archive digest or extent differs')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist(); names=g.BASE_OUTPUTS|{'diagnostic.json'}
        if (set(archive.namelist())!=names or len(entries)!=len(names)
                or sum(entry.file_size for entry in entries)>REPORT_BYTES
                or archive.getinfo('rows/native.json').file_size>8*1024**2 or archive.getinfo('diagnostic.json').file_size>8*1024**2):
            raise ValueError('unexpected raw or oversized first-block component diagnostic archive')
        out.mkdir();(out/'rows').mkdir()
        for entry in entries:
            with (out/entry.filename).open('xb') as stream:
                stream.write(archive.read(entry))
    return replay(out,document,roots,run,attempt)
