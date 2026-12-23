"""Two serial owned CUDA stages for the reproduced short NVFP4 DFlash2 defect."""
import hashlib
import io
import json
import math
from pathlib import PureWindowsPath
import shutil
import zipfile

from scripts.ci import glimmer_nvfp4_draft_body as body, glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import canonical, load_policy

FIELD='nvfp4_draft_same_input'
SCHEMA='glimmer-nvfp4-draft-same-input-diagnostic-v1'
POLICY='glimmer-draft-native-nvfp4-same-input-gpu1-v1'
PRIOR=parity.coordinate('0341150d16f0c23040eb17d0c77e7d942d798a34',51359984645,17676216661,
                        '47fb4e514f1cf53ce3826c4b6588cc67c81fd1a3e542ae4e22df3d94944c1dba')
PRIOR_DIAGNOSTIC='a83fa3407300fedcae2fd3929c366049f3fe5846612adb6f051bdf44990494e6'
PRIOR_CHILD='dfefea2aef3a01d3bc81cea7746b07579ff9f57b781a4e37861f959fa28ec209'
PRIOR_PLAN='e98314a43cb241cba20e59c04ef01cfe52620bc2ce569b047c6d9083432ebdfc'
RAW_BYTES=EXTRA_BYTES=64*1024**2
REPORT_BYTES=16*1024**2
SCRIPT='scripts/ci/glimmer_nvfp4_draft_same_input_model.py'
REQUIREMENTS='.github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt'
SOURCES=(SCRIPT,REQUIREMENTS,'scripts/ci/glimmer_nvfp4_draft_same_input.py','scripts/ci/glimmer_nvfp4_draft_body.py',
         'scripts/ci/glimmer_draft_reference_model.py','scripts/ci/glimmer_reference_model.py',
         'scripts/ci/glimmer_quant_reference_model.py','crates/llm/candle-llm/src/glimmer_witness.rs',*body.SOURCES)
CASE=body.fmt.CASES[0]
H=body.fmt.HIDDEN
T=CASE['block_rows']
CONTEXT=CASE['context_end']


def route(kind,request):
    if request['policy']!=POLICY:
        return None
    parity.route(kind,dict(request,policy=body.ORIGINAL_POLICY))
    return dict(mode='mixed-nvfp4kv',case='short',context_rows=CONTEXT,block_rows=T,layers=[0,1],raw_bytes=RAW_BYTES)


def same(layer,phase,key):
    return f'short.same_layer{layer}_{phase}_{key}.f32le'


def stock(layer,key):
    return body.draft.matrix_file(CASE,f'layer{layer}_{key}')


def inventory():
    result={name:shape for name,shape in body.inventory().items() if name.startswith('short.')}
    attention={'input':H,'norm':H,'dynamic':1664,'q_proj':4096,'q_norm':4096,'q_rope':4096,
               'k_proj':1024,'k_norm':1024,'k_rope':1024,'v_proj':1024,'context_k':1024,'context_v':1024,
               'attention':4096,'o_proj':H}
    mlp={'input':H,'norm':H,'dynamic':1664,'gate_proj':19968,'gate_activated':19968,'up_proj':19968,'gate_up':19968,'down_proj':H}
    for layer in range(2):
        for phase,widths in (('attn',attention),('mlp',mlp)):
            for key,width in widths.items():
                result[same(layer,phase,key)]=[CONTEXT if key.startswith('context_') else T,width]
    return result


def operations():
    """Fixed native operand/output axes for each independent single operation."""
    result=[]
    def add(name,operation,output,inputs,module=None,stage=None,variant='source',limit='layer0_attn_pre'):
        result.append(dict(name=name,operation=operation,output=output,inputs=inputs,module=module,stage=stage,variant=variant,limit=limit))
    def norm(name,output,input_,module,limit='layer0_attn_pre'):
        for variant in ('source','same_mean_divide'):
            add(name if variant=='source' else name+'_divide','norm',output,[input_],module=module,variant=variant,limit=limit)
    def conv(name,output,input_,dynamic,module,stage):
        for variant in ('source','addcmul'):
            add(name if variant=='source' else name+'_addcmul','conv',output,[input_,dynamic],module=module,stage=stage,variant=variant)
    for layer in range(2):
        prefix=f'layer{layer}_';source=f'layers.{layer}.';a=source+'self_attn.'
        def A(key):return same(layer,'attn',key)
        def M(key):return same(layer,'mlp',key)
        def S(key):return stock(layer,key)
        conv_a=source+'attention_conv';conv_m=source+'mlp_conv'
        norm(prefix+'attn_norm',A('norm'),A('input'),source+'input_layernorm')
        add(prefix+'attn_dynamic','linear',A('dynamic'),[A('norm')],module=conv_a+'.kernel_projection')
        conv(prefix+'attn_pre',S('attn_pre'),A('norm'),A('dynamic'),conv_a,0)
        for key in ('q','k'):
            add(prefix+key+'_proj','linear',A(key+'_proj'),[S('attn_pre')],module=a+key+'_proj')
            norm(prefix+key+'_norm',A(key+'_norm'),A(key+'_proj'),a+key+'_norm')
            add(prefix+key+'_rope','rope',A(key+'_rope'),[A(key+'_norm')])
        add(prefix+'v_proj','linear',A('v_proj'),[S('attn_pre')],module=a+'v_proj')
        add(prefix+'attention','attention',A('attention'),[A('q_rope'),A('context_k'),A('context_v'),A('k_rope'),A('v_proj')])
        add(prefix+'o_proj','linear',A('o_proj'),[A('attention')],module=a+'o_proj')
        conv(prefix+'attn_post',S('attn_post'),A('o_proj'),A('dynamic'),conv_a,1)
        add(prefix+'attn_residual','add',M('input'),[A('input'),S('attn_post')])
        norm(prefix+'mlp_norm',M('norm'),M('input'),source+'post_attention_layernorm')
        add(prefix+'mlp_dynamic','linear',M('dynamic'),[M('norm')],module=conv_m+'.kernel_projection')
        conv(prefix+'mlp_pre',S('mlp_pre'),M('norm'),M('dynamic'),conv_m,0)
        add(prefix+'gate_proj','linear',M('gate_proj'),[S('mlp_pre')],module=source+'mlp.gate_proj')
        add(prefix+'gate_activated','silu',M('gate_activated'),[M('gate_proj')])
        add(prefix+'up_proj','linear',M('up_proj'),[S('mlp_pre')],module=source+'mlp.up_proj')
        add(prefix+'gate_up','multiply',M('gate_up'),[M('gate_activated'),M('up_proj')])
        add(prefix+'down_proj','linear',M('down_proj'),[M('gate_up')],module=source+'mlp.down_proj')
        conv(prefix+'mlp_post',S('mlp_post'),M('down_proj'),M('dynamic'),conv_m,1)
        add(prefix+'residual','add',S('residual'),[M('input'),S('mlp_post')])
    norm('final_norm',body.draft.matrix_file(CASE,'block_hidden'),stock(4,'residual'),'norm',limit='block_hidden')
    add('selector_hidden','linear',body.draft.matrix_file(CASE,'selector_hidden'),[body.draft.matrix_file(CASE,'block_hidden')],
        module='candidate_selector.hidden_projection',limit='selector_hidden')
    return result


def prior_metadata():
    return dict(coordinate=PRIOR,diagnostic_sha256=PRIOR_DIAGNOSTIC,child_sha256=PRIOR_CHILD,plan_sha256=PRIOR_PLAN)


def authenticate_prior(request):
    from scripts.ci import glimmer_native as g
    body.authenticate_prior()
    source,run,attempt,aid=(PRIOR[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    actual=g.bf16_art.api(f'runs/{run}/attempts/{attempt}');meta=g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','success')
            or actual['head_repository']['full_name'].lower()!='sceneworks/inference' or meta['id']!=aid
            or meta['expired'] is not False or meta['workflow_run']['id']!=run or meta['workflow_run']['head_sha']!=source
            or meta['name']!=f'glimmer-nvfp4-draft-body-components-{source}-{run}-{attempt}'
            or meta['digest']!='sha256:'+PRIOR['artifact_sha256'] or not parity.integer(meta['size_in_bytes'],1,REPORT_BYTES)):
        raise ValueError('wrong original reproduced draft body diagnostic')
    data=g.archive_bytes(aid)
    if len(data)>REPORT_BYTES or hashlib.sha256(data).hexdigest()!=PRIOR['artifact_sha256']:
        raise ValueError('wrong bounded prior draft body archive')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist();names=g.BASE_OUTPUTS|{'diagnostic.json'}
        if set(archive.namelist())!=names or len(entries)!=len(names) or sum(e.file_size for e in entries)>REPORT_BYTES:
            raise ValueError('prior draft body archive contains foreign raw members')
        records=[]
        for name,hash_ in [('diagnostic.json',PRIOR_DIAGNOSTIC),('rows/native.json',PRIOR_CHILD),('plan.json',PRIOR_PLAN)]:
            if archive.getinfo(name).file_size>4*1024**2:
                raise ValueError('oversized prior draft body metadata')
            content=archive.read(name)
            if hashlib.sha256(content).hexdigest()!=hash_:
                raise ValueError('prior reproduced draft identity changed')
            records.append(json.loads(content))
    report,child,plan=records
    old_request=dict(request,policy=body.POLICY,source_sha=source)
    if (report['schema']!=body.SCHEMA or report['accepted'] is not False or report['result']['reproduced_original'] is not True
            or report['result']['first_original_failure']!=dict(case='short',key='block_hidden',worst=body.PRIOR_WORST)
            or report['request']!=old_request or plan['request']!=old_request or child['request']!=old_request
            or report['source']['revision']!=source or plan['source']!=report['source'] or child['source']!=report['source']
            or report['files']['rows/native.json']!=PRIOR_CHILD or child['plan_sha256']!=PRIOR_PLAN
            or child['bindings']!=report['bindings'] or report['prior_failure']!=body.prior_metadata()):
        raise ValueError('prior exact short body failure was not reproduced')
    return child


def verify_child(document,child,bindings,plan_sha):
    from scripts.ci import glimmer_native as g
    request=document['request']
    geometry=route('draft',request)
    if geometry is None or document.get(FIELD)!=geometry or any(key in document for key in (body.FIELD,'nvfp4_draft_parity','nvfp4_draft_components')):
        raise ValueError('wrong same-input draft plan')
    expected=dict(schema='glimmer-draft-native-child-v1',request=request,source=document['source'],model=document['model'],
                  proof=document['proof'],plan_sha256=plan_sha,bindings=bindings,inputs={},generation=dict(accepted=False,cases=['short'],layers=[0,1]))
    if set(child)!=set(expected)|{'rows','runtime'} or not raw.equivalent({k:child[k] for k in expected},expected):
        raise ValueError('wrong same-input native child identity or scope')
    names=inventory()
    if set(child['rows'])!=set(names):
        raise ValueError('foreign or missing same-input draft plane')
    for name,shape in names.items():
        row=child['rows'][name]
        if set(row)!={'shape','sha256'} or row['shape']!=shape or any(type(n) is not int for n in row['shape']) or not parity.sha(row['sha256']):
            raise ValueError('wrong same-input draft matrix shape or digest')
    for layer in range(2):
        for key in ('q_norm','q_rope','k_norm','k_rope'):
            if child['rows'][same(layer,'attn',key)]!=child['rows'][stock(layer,key)]:
                raise ValueError('duplicate same-input capture differs from stock observed plane')
        previous=body.draft.matrix_file(CASE,'raw_embeddings') if layer==0 else stock(layer-1,'residual')
        if child['rows'][same(layer,'attn','input')]!=child['rows'][previous]:
            raise ValueError('same-input layer input does not bind stock prior residual')
    runtime=child['runtime'];integers=(parity.RUNTIME_INTEGERS-{'parity_extra_bytes'})|{'same_input_extra_bytes'}
    parity.exact_keys(runtime,parity.RUNTIME_STRINGS|integers|parity.RUNTIME_NULLS,'same-input runtime')
    if (any(type(runtime[k]) is not str for k in parity.RUNTIME_STRINGS) or any(type(runtime[k]) is not int for k in integers)
            or any(runtime[k] is not None for k in parity.RUNTIME_NULLS) or runtime['same_input_extra_bytes']!=EXTRA_BYTES
            or runtime['host_required_bytes']+EXTRA_BYTES>document['policy']['childFootprintCapBytes']
            or runtime['device_required_bytes']+EXTRA_BYTES>document['policy']['childGpuCapBytes']):
        raise ValueError('wrong bounded standalone same-input runtime')
    g.quant_native.verify_identity(document,runtime);g.verify_pair(document,runtime)


def verify_context_operands(folder):
    # The valid short ring is chronological 0..11. Bind each captured full
    # context K/V to the same first/middle/last rows the stock proof observed.
    for layer in range(2):
        for key,stock_key in (('context_k','context_k_rope'),('context_v','context_v')):
            path=folder/same(layer,'attn',key);sampled=folder/stock(layer,stock_key)
            data=path.read_bytes();width=1024*4
            if len(data)!=CONTEXT*width or b''.join(data[i*width:(i+1)*width] for i in (0,5,10))!=sampled.read_bytes():
                raise ValueError('same-input context operands do not bind actual stock sampled rows')


def stock_status(child,prior,worst):
    names={name for name in body.inventory() if name.startswith('short.')}
    changed=sorted(name for name in names if child['rows'][name]!=prior['rows'][name])
    if child['bindings']!=prior['bindings']:
        raise ValueError('same-input reference binding changed')
    return dict(reproduced=not changed and worst==body.PRIOR_WORST,changed_stock_matrices=changed,block_hidden_worst=worst)


def verify_teacher(document,child,teacher):
    parity.exact_keys(teacher,('source','plan_sha256','draft','native_child_sha256','device','operations'),'same-input teacher receipt')
    if teacher['source']!=document['source'] or teacher['plan_sha256']!=child['plan_sha256'] or teacher['draft']!=document['draft'] or not parity.sha(teacher['native_child_sha256']):
        raise ValueError('wrong same-input teacher source')
    device=teacher['device'];policy=document['policy']
    parity.exact_keys(device,('torch','cuda_uuid','cuda_ordinal','allocator','tf32','bf16_reduced_precision_reduction','deterministic','loaded_bytes','peak_allocated_bytes','peak_reserved_bytes'),'teacher device')
    if (device['torch']!='2.11.0+cu130' or device['cuda_uuid']!=policy['cudaDeviceUuid'] or not parity.integer(device['cuda_ordinal'],0,0)
            or device['allocator']!='native' or device['tf32'] is not False or device['bf16_reduced_precision_reduction'] is not False
            or device['deterministic'] is not True or type(device['loaded_bytes']) is not int or device['loaded_bytes']!=document['draft']['live_tensor_bytes']
            or not parity.integer(device['peak_allocated_bytes'],device['loaded_bytes'],policy['childGpuCapBytes'])
            or not parity.integer(device['peak_reserved_bytes'],device['peak_allocated_bytes'],policy['childGpuCapBytes'])):
        raise ValueError('wrong same-input teacher physical device or memory')
    ops=operations();reported=teacher['operations'];shapes=inventory()
    if not isinstance(reported,list) or len(reported)!=len(ops):
        raise ValueError('wrong same-input teacher operation inventory')
    for op,result in zip(ops,reported,strict=True):
        parity.exact_keys(result,('name','inputs','native_sha256','teacher_sha256','rows','worst','ratios','first_failed_row'),'same-input operation')
        shape=shapes[op['output']];limits=body.fmt.limits_for(op['limit']);rows=result['rows']
        if (result['name']!=op['name'] or result['inputs']!=[dict(file=name,sha256=child['rows'][name]['sha256']) for name in op['inputs']]
                or result['native_sha256']!=child['rows'][op['output']]['sha256'] or not parity.sha(result['teacher_sha256'])
                or not isinstance(rows,list) or len(rows)!=shape[0]):
            raise ValueError('wrong same-input operand or output binding')
        measured=[];changed=0
        for row in rows:
            parity.exact_keys(row,(*limits,'changed','max_abs'),'same-input row metrics')
            if (not parity.integer(row['changed'],0,shape[1]) or any(type(row[k]) not in (float,int) or not math.isfinite(row[k]) or row[k]<0 for k in (*limits,'max_abs'))
                    or row['cosine_distance']>2 or (row['changed']==0 and any(row[k]!=0 for k in (*limits,'max_abs')))):
                raise ValueError('nonfinite or invalid same-input row metric')
            changed+=row['changed'];measured.append({k:row[k] for k in limits})
        expected=body.matrix_summary(measured,limits)
        if (changed==0)!=(result['native_sha256']==result['teacher_sha256']) or {k:result[k] for k in expected}!=expected or not raw.equivalent({k:result[k] for k in expected},expected):
            raise ValueError('same-input result digest or metric summary changed')


def validate_teacher_command(document,argv,run,attempt,paths,*,kind='draft',script_name=SCRIPT):
    if not isinstance(argv,list) or len(argv)!=8 or argv[1:3]!=['-I','-B']:
        raise ValueError('wrong exact teacher invocation')
    executable,script,plan,draft_path,output,report=(PureWindowsPath(argv[i]) for i in (0,3,4,5,6,7))
    root=plan.parent.parent
    work=root/f'glimmer-{kind}-native-work-{run}-{attempt}'
    if (not all(path.is_absolute() for path in (executable,script,plan,draft_path,output,report))
            or executable!=root/f'glimmer-{kind}-teacher-{run}-{attempt}'/'Scripts/python.exe'
            or plan!=root/f'glimmer-{kind}-native-{run}-{attempt}'/'plan.json' or output!=work/'rows'
            or report!=work/'teacher.json' or draft_path!=PureWindowsPath(paths[kind])
            or script.name!=PureWindowsPath(script_name).name or script.parent.name!='ci' or script.parent.parent.name!='scripts'
            or script.parent.parent.parent.name!=f'glimmer-{kind}-native-src-{run}-{attempt}'):
        raise ValueError('teacher invocation escaped exact owned work or sealed source')


def guarded_teacher(out,work,child_path,document,run,attempt,paths,diagnostics,*,kind,script_name,marker_text):
    from scripts.ci import glimmer_native as g
    root=work.parent;python=root/f'glimmer-{kind}-teacher-{run}-{attempt}'/'Scripts/python.exe'
    native.unlinked_path(python,root)
    if native.linked(python) or not python.is_file() or (work/'teacher.json').exists():
        raise ValueError('missing hash-locked teacher environment or stale output')
    argv=[str(python),'-I','-B',str(g.ROOT/script_name),str(out/'plan.json'),paths[kind],str(child_path),str(work/'teacher.json')]
    validate_teacher_command(document,argv,run,attempt,paths,kind=kind,script_name=script_name)
    env=offline_environment()
    for name in ('HF_TOKEN_PATH','HF_HOME','HF_MODULES_CACHE','HF_HUB_CACHE','PYTORCH_NO_CUDA_MEMORY_CACHING','PYTORCH_CUDA_ALLOC_CONF','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
        env.pop(name,None)
    env.update(PYTORCH_ALLOC_CONF='backend:native',CUBLAS_WORKSPACE_CONFIG=':4096:8',NVIDIA_TF32_OVERRIDE='0')
    write(work/'teacher-policy.json',document['policy'])
    # Native stage already released and verified its lease. A second fixed-card
    # owned claim, never another physical GPU, covers the teacher process.
    diagnostics['same_input_scratch_retained']=True
    supervision=guarded(argv,'candle-cuda',load_policy(work/'teacher-policy.json'),work,env,label='teacher')
    g.quant_native.verify_supervision(document,supervision,argv)
    diagnostics['same_input_scratch_retained']=False
    report=work/'teacher.json'
    if native.linked(report) or not report.is_file() or report.stat().st_nlink!=1 or report.stat().st_size>4*1024**2:
        raise ValueError('invalid same-input teacher metadata')
    marker=(work/'teacher.stdout.log').read_bytes()
    if marker not in (marker_text+b'\n',marker_text+b'\r\n'):
        raise ValueError('wrong exact teacher completion marker')
    return dict(argv=argv,supervision=supervision,report=raw.read_json(report),completion_sha256=hashlib.sha256(marker).hexdigest())


def run_teacher(out,work,child_path,document,child,run,attempt,paths,diagnostics):
    teacher=guarded_teacher(out,work,child_path,document,run,attempt,paths,diagnostics,kind='draft',
                            script_name=SCRIPT,marker_text=b'Glimmer NVFP4 DFlash2 same-input teacher completed')
    value=teacher['report']
    verify_teacher(document,child,value)
    if value['native_child_sha256']!=digest(child_path/'native.json'):
        raise ValueError('teacher read another native child')
    return teacher


def evidence(out,document,roots,bindings,plan_sha,stock,teacher,prior,run,attempt,paths):
    from scripts.ci import glimmer_native as g
    if g.reference_binding(document,roots)!=bindings or (out/'plan.json').read_bytes()!=canonical(document) or digest(out/'plan.json')!=plan_sha or (out/'receipt.json').exists():
        raise ValueError('same-input plan, reference, or source changed')
    path=out/'rows/native.json'
    if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>512*1024 or {x.name for x in path.parent.iterdir()}!={'native.json'}:
        raise ValueError('same-input diagnostic cannot publish raw tensors')
    child=raw.read_json(path);verify_child(document,child,bindings,plan_sha)
    parity.exact_keys(stock,('reproduced','changed_stock_matrices','block_hidden_worst'),'same-input stock result')
    if not raw.equivalent(stock,stock_status(child,prior,stock['block_hidden_worst'])) or any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in stock['block_hidden_worst'].values()) or set(stock['block_hidden_worst'])!=set(body.PRIOR_WORST):
        raise ValueError('same-input stock reproduction differs')
    if stock['reproduced']:
        parity.exact_keys(teacher,('argv','supervision','report','completion_sha256'),'same-input guarded teacher')
        if teacher['completion_sha256'] not in {hashlib.sha256(marker).hexdigest() for marker in (b'Glimmer NVFP4 DFlash2 same-input teacher completed\n',b'Glimmer NVFP4 DFlash2 same-input teacher completed\r\n')}:
            raise ValueError('wrong teacher completion evidence digest')
        verify_teacher(document,child,teacher['report'])
        validate_teacher_command(document,teacher['argv'],run,attempt,paths)
        g.quant_native.verify_supervision(document,teacher['supervision'],teacher['argv'])
        if teacher['report']['native_child_sha256']!=digest(path):
            raise ValueError('teacher native input digest changed')
    elif teacher is not None:
        raise ValueError('teacher causality comparison without stock reproduction')
    files=g.proof_files(out);files.pop('diagnostic.json',None)
    if set(files)!=g.BASE_OUTPUTS or sum((out/name).stat().st_size for name in files)>REPORT_BYTES:
        raise ValueError('foreign/oversized same-input diagnostic publication')
    return dict(source=document['source'],request=document['request'],proof=document['proof'],model=document['model'],draft=document['draft'],
                staged_model=document['staged_model'],policy=document['policy'],plan_sha256=plan_sha,bindings=bindings,files=files,
                prior=prior_metadata(),runtime=child['runtime'],stock=stock,teacher=teacher)


def seal(out,work,child_path,document,roots,run,attempt,*,bindings,plan_sha,paths,prior,diagnostics,**execution):
    from scripts.ci import glimmer_native as g
    # Native lease/report verified by the caller. Clean only this owned scratch
    # when no stage can still have a live device/process claim.
    diagnostics['same_input_scratch_retained']=False
    try:
        child_file=child_path/'native.json'
        if native.linked(child_file) or not child_file.is_file() or child_file.stat().st_nlink!=1 or child_file.stat().st_size>512*1024:
            raise ValueError('wrong same-input scratch metadata')
        child=raw.read_json(child_file);verify_child(document,child,bindings,plan_sha)
        before=body.check_raw(child_path,child)
        verify_context_operands(child_path)
        cp=body.draft.matrix_file(CASE,'block_hidden');limits=body.fmt.limits_for('block_hidden')
        rows=body.row_measurements(roots['draft_reference']/cp,child_path/cp,inventory()[cp],'block_hidden')
        stock=stock_status(child,prior,body.matrix_summary(rows,limits)['worst'])
        teacher=run_teacher(out,work,child_path,document,child,run,attempt,paths,diagnostics) if stock['reproduced'] else None
        if body.check_raw(child_path,child)!=before or raw.read_json(child_file)!=child:
            raise ValueError('native same-input scratch changed during comparison')
        g.verify_source_bytes(document,paths)
        (out/'rows').mkdir();(out/'rows/native.json').write_bytes(child_file.read_bytes())
        result=evidence(out,document,roots,bindings,plan_sha,stock,teacher,prior,run,attempt,paths)
        receipt=out/'diagnostic.json'
        write(receipt,dict(schema=SCHEMA,accepted=False,run_id=run,run_attempt=attempt,paths=paths,**result,**execution))
        try:
            replay(out,document,roots,run,attempt,prior=prior)
        except Exception:
            receipt.unlink(missing_ok=True);raise
        print(canonical(dict(accepted=False,diagnostic=SCHEMA,run_id=run,source=document['source']['revision'],reproduced=stock['reproduced'])).decode().strip())
    finally:
        if not diagnostics['same_input_scratch_retained']:
            import sys
            pending=sys.exc_info()[1]
            try:
                shutil.rmtree(child_path)
                (work/'teacher.json').unlink(missing_ok=True)
            except OSError:
                diagnostics['same_input_scratch_retained']=True
                if pending is None:
                    raise
                pending.add_note('Owned same-input scratch cleanup failed')


def replay(out,document,roots,run,attempt,*,prior=None):
    from scripts.ci import glimmer_native as g
    if prior is None:
        prior=authenticate_prior(document['request'])
    path=out/'diagnostic.json'
    if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>4*1024**2:
        raise ValueError('oversized same-input diagnostic')
    report=raw.read_json(path)
    expected=dict(schema=SCHEMA,accepted=False,run_id=run,run_attempt=attempt,paths=report['paths'],
                  **evidence(out,document,roots,report['bindings'],report['plan_sha256'],report['stock'],report['teacher'],prior,run,attempt,report['paths']))
    rest={'compiled','executable_sha256','toolchain','build_preparation','discovery','discovery_argv','supervision','body_argv','execution','input_assessment'}
    if report['accepted'] is not False or set(report)!=set(expected)|rest or not raw.equivalent({k:report[k] for k in expected},expected) or sum((out/name).stat().st_size for name in report['files'])+path.stat().st_size>REPORT_BYTES:
        raise ValueError('same-input diagnostic receipt differs from exact guarded evidence')
    _,_,_,inputs=g.replay_execution(out,document,report);g.verify_loaded(document,inputs,report['paths'])
    return dict(accepted=False,source=document['source'],request=document['request'],run_id=run,run_attempt=attempt,
                receipt_sha256=digest(path),stock=report['stock'],teacher=report['teacher'])


def fetch(coordinate,out,document,roots):
    from scripts.ci import glimmer_native as g
    g.adapter_ctrl.validate_coordinate(coordinate)
    source,run,attempt,aid=(coordinate[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    if document.get(FIELD) is None or document!=g.plan('draft',document['request'],source):
        raise ValueError('wrong exact same-input diagnostic plan')
    actual=g.bf16_art.api(f'runs/{run}/attempts/{attempt}');meta=g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','success')
            or actual['head_repository']['full_name'].lower()!='sceneworks/inference' or meta['id']!=aid or meta['expired'] is not False
            or meta['workflow_run']['id']!=run or meta['workflow_run']['head_sha']!=source
            or meta['name']!=f'glimmer-nvfp4-draft-same-input-{source}-{run}-{attempt}'
            or meta['digest']!='sha256:'+coordinate['artifact_sha256'] or not parity.integer(meta['size_in_bytes'],1,REPORT_BYTES)):
        raise ValueError('wrong exact same-input Actions producer')
    data=g.archive_bytes(aid)
    if len(data)>REPORT_BYTES or hashlib.sha256(data).hexdigest()!=coordinate['artifact_sha256']:
        raise ValueError('same-input bounded archive digest differs')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist();names=g.BASE_OUTPUTS|{'diagnostic.json'}
        if set(archive.namelist())!=names or len(entries)!=len(names) or sum(entry.file_size for entry in entries)>REPORT_BYTES or archive.getinfo('rows/native.json').file_size>512*1024 or archive.getinfo('diagnostic.json').file_size>4*1024**2:
            raise ValueError('same-input diagnostic may publish only bounded metadata')
        out.mkdir();(out/'rows').mkdir()
        for entry in entries:
            with (out/entry.filename).open('xb') as stream:stream.write(archive.read(entry))
    return replay(out,document,roots,run,attempt)
