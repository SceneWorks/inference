"""Nonqualifying rounding-sensitivity diagnosis of the CUDA DFlash2 draft (SW-7679).

One guarded run covers one draft. The native stage writes the ordinary draft planes
three times (stock, with the CUDA Q8 target's private cuBLAS workspace, restored) and
every operand of all five layers once. A second guarded process on the same card runs
the pinned PyTorch draft: the sealed BF16 reference, an FP32 shadow, FP32 accumulation
with one BF16 rounding, eight summation orders, and each operation on native operands.
It reports distances and signed summaries. It never accepts and changes no limit.
"""
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import os
import shutil
import statistics
import sys
import time

from scripts.ci import glimmer_nvfp4_draft_arithmetic as arithmetic
from scripts.ci import glimmer_nvfp4_draft_body as body, glimmer_nvfp4_draft_parity as parity
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import glimmer_w8a16_workspace as workspace
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy

FIELD='draft_sensitivity'
SCHEMA='glimmer-draft-sensitivity-diagnostic-v1'
REPORT_SCHEMA='glimmer-draft-sensitivity-teacher-v1'
SCRIPT='scripts/ci/glimmer_draft_sensitivity_model.py'
REQUIREMENTS='.github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt'
SOURCES=(SCRIPT,REQUIREMENTS,'scripts/ci/glimmer_draft_sensitivity.py','scripts/ci/glimmer_draft_sensitivity_metrics.py',
         'scripts/ci/glimmer_draft_reference_model.py','scripts/ci/glimmer_reference_model.py',
         'scripts/ci/glimmer_quant_reference_model.py','scripts/ci/glimmer_nvfp4_draft_arithmetic.py',
         'scripts/ci/glimmer_w8a16_workspace.py','crates/llm/candle-llm/src/glimmer_witness.rs',
         'crates/llm/candle-llm/src/provider/glimmer/tests/workspace.rs',*body.SOURCES)
GIB=1024**3
MIB=1024**2
RAW_BYTES=640*MIB        # Native f32le scratch, never published in this form.
RETAINED_BYTES=384*MIB   # Lossless BF16 copy of the native rows in the artifact.
EXTRA_BYTES=GIB          # Native host and device headroom for the capture.
REPORT_BYTES=32*MIB
CHILD_BYTES=MIB
# Never above the native stage's caps; enforced by the same supervisor.
TEACHER_CAPS=dict(childGpuCapBytes=32*GIB,childFootprintCapBytes=48*GIB,deadlineSeconds=3600)
MARKER=b'Glimmer DFlash2 rounding-sensitivity teacher finished'
SEEDS=list(range(1,9))
LAYERS=list(range(5))
NATIVE_ARMS=['stock','workspace','restored']
CASES={case['name']:case for case in body.fmt.CASES}
CASE_NAMES=list(CASES)
METRICS=('relative_rmse','peak_relative_abs','cosine_distance')
ORDER_ARMS=[f'order_{seed}' for seed in SEEDS]
TEACHER_ARMS=['control','fp32_shadow','fp32_projection',*ORDER_ARMS]
NATIVE_REPORTS={'stock':'native','workspace':'native_workspace','restored':'native_restored'}
ARMS=[*TEACHER_ARMS,*NATIVE_REPORTS.values()]
STEPS=['load','primary',*TEACHER_ARMS,*NATIVE_REPORTS.values(),*(f'same_input:{name}' for name in CASES),'recheck']
# Deliberately wrong equations each native plane is also compared with.
WRONG_EQUATIONS={'rope':['one_position_early','one_position_late'],'conv':['following_row','taps_swapped'],
                 'attention':['window_one_shorter','window_one_longer','window_unmasked','causal_block','values_displaced']}
DRAFTS={
    'bf16':dict(build='bf16',mode='native-bf16kv',base_reference=parity.BF16,
                draft_reference=parity.coordinate(parity.DRAFT_SOURCE,51250630527,17628113045,
                                                  '3ed2066f1a7b4fb23fbd66003fa758e9a3860e25c7d4e4a87cb4d943a5a43f87')),
    'nvfp4':dict(build='nvfp4',mode='mixed-nvfp4kv',
                 **{key:parity.POLICIES[body.ORIGINAL_POLICY][key] for key in ('base_reference','draft_reference')})}
POLICIES={f'glimmer-draft-native-{tier}-sensitivity-gpu{card}-v1':(tier,card) for tier in DRAFTS for card in (0,1)}
# Exact worst rows printed by the original failing CUDA proofs.
RECORDED={
    'bf16_target_bf16_draft':dict(key='layer1_attn_post',run_id=51459931734,worst=dict(
        relative_rmse=0.08147029003251442,peak_relative_abs=0.05583756345177665,cosine_distance=0.0031889364592987413)),
    'q8_target_bf16_draft':dict(key='block_hidden',run_id=51459945537,worst=dict(
        relative_rmse=0.09421009158849886,peak_relative_abs=0.075,cosine_distance=0.004442970327539708)),
    'nvfp4_target_nvfp4_draft':dict(key='block_hidden',run_id=body.PRIOR['run_id'],worst=body.PRIOR_WORST)}


class FailedStep(ValueError):
    """The run kept its report but one named step did not finish."""


def route(kind,request):
    selected=POLICIES.get(request['policy'])
    if selected is None:
        return None
    tier,_=selected;expected=DRAFTS[tier]
    if (kind!='draft' or request['selection']!='glimmer-draft-native' or request['backend']!='candle-cuda'
            or request['draft_tier']!=tier or request['bf16_reference']!=parity.BF16
            or any(request[key]!=value for key,value in expected.items())
            or (request['layer_residency'],request['offload_policy'])!=('resident','resident')
            or any(request[key] is not None for key in ('adapter_origin','adapter_digest','adapter_reference','adapted_bf16_reference'))):
        raise ValueError('draft sensitivity diagnostic requires its exact pairing, references and resident placement')
    return dict(draft=tier,mode=expected['mode'],cases=CASE_NAMES,layers=LAYERS,seeds=SEEDS,native_arms=NATIVE_ARMS,
                raw_bytes=RAW_BYTES,extra_bytes=EXTRA_BYTES)


def card(request):
    return POLICIES[request['policy']][1]


def refuse(document):
    if FIELD in document or document.get('request',{}).get('policy') in POLICIES:
        raise ValueError('draft sensitivity diagnostics cannot qualify a native proof')


def teacher_policy(document):
    policy=document['policy']
    return dict(policy,**{key:min(value,policy[key]) for key,value in TEACHER_CAPS.items()})


# ---- Native inventory -------------------------------------------------------------------

def context_rows(case):
    return min(case['context_end'],body.fmt.WINDOW-1)


def stock(case,key):
    return body.draft.matrix_file(case,key)


def operand(case,key):
    return f"{case['name']}.same_{key}.f32le"


def inventory():
    names=body.inventory()
    result={(arm+'.' if arm!='stock' else '')+name:shape for arm in NATIVE_ARMS for name,shape in names.items()}
    H=body.fmt.HIDDEN
    attention=dict(input=H,norm=H,dynamic=H//4,q_proj=4096,q_norm=4096,q_rope=4096,k_proj=1024,k_norm=1024,k_rope=1024,
                   v_proj=1024,attention=4096,o_proj=H)
    mlp=dict(input=H,norm=H,dynamic=H//4,gate_proj=3*H,gate_activated=3*H,up_proj=3*H,gate_up=3*H,down_proj=H)
    context=dict(k_proj=1024,k_norm=1024,k_rope=1024,v_proj=1024)
    for case in CASES.values():
        t,n=case['block_rows'],context_rows(case)
        result.update({operand(case,'context_'+key):[n,H] for key in ('fc','norm')})
        for layer in LAYERS:
            for phase,rows,widths in (('attn',t,attention),('mlp',t,mlp),('context',n,context)):
                result.update({operand(case,f'layer{layer}_{phase}_{key}'):[rows,width] for key,width in widths.items()})
    return result


def operations(case):
    """Every draft operation on its native operands, in execution order."""
    result=[]
    def add(name,operation,output,inputs=(),module=None,**extra):
        result.append(dict(name=name,operation=operation,output=output,inputs=list(inputs),module=module,**extra))
    def S(key):return stock(case,key)
    def O(key):return operand(case,key)
    add('raw_embeddings','embedding',S('raw_embeddings'))
    add('context_fc','taps',O('context_fc'),module='fc')
    add('context_norm','norm',O('context_norm'),[O('context_fc')],'hidden_norm')
    for layer in LAYERS:
        p,m=f'layer{layer}_',f'layers.{layer}.'
        a=m+'self_attn.'
        def C(key):return O(p+'context_'+key)
        def A(key):return O(p+'attn_'+key)
        def M(key):return O(p+'mlp_'+key)
        add(p+'context_k_proj','linear',C('k_proj'),[O('context_norm')],a+'k_proj')
        add(p+'context_k_norm','head_norm',C('k_norm'),[C('k_proj')],a+'k_norm')
        add(p+'context_k_rope','rope',C('k_rope'),[C('k_norm')],positions='context')
        add(p+'context_v_proj','linear',C('v_proj'),[O('context_norm')],a+'v_proj')
        add(p+'attn_norm','norm',A('norm'),[A('input')],m+'input_layernorm')
        add(p+'attn_dynamic','linear',A('dynamic'),[A('norm')],m+'attention_conv.kernel_projection')
        add(p+'attn_pre','conv',S(p+'attn_pre'),[A('norm'),A('dynamic')],m+'attention_conv',stage=0)
        for key in 'qk':
            add(p+key+'_proj','linear',A(key+'_proj'),[S(p+'attn_pre')],a+key+'_proj')
            add(p+key+'_norm','head_norm',A(key+'_norm'),[A(key+'_proj')],a+key+'_norm')
            add(p+key+'_rope','rope',A(key+'_rope'),[A(key+'_norm')],positions='block')
        add(p+'v_proj','linear',A('v_proj'),[S(p+'attn_pre')],a+'v_proj')
        add(p+'attention','attention',A('attention'),[A('q_rope'),C('k_rope'),C('v_proj'),A('k_rope'),A('v_proj')],a+'attention')
        add(p+'o_proj','linear',A('o_proj'),[A('attention')],a+'o_proj')
        add(p+'attn_post','conv',S(p+'attn_post'),[A('o_proj'),A('dynamic')],m+'attention_conv',stage=1)
        add(p+'attn_residual','add',M('input'),[A('input'),S(p+'attn_post')])
        add(p+'mlp_norm','norm',M('norm'),[M('input')],m+'post_attention_layernorm')
        add(p+'mlp_dynamic','linear',M('dynamic'),[M('norm')],m+'mlp_conv.kernel_projection')
        add(p+'mlp_pre','conv',S(p+'mlp_pre'),[M('norm'),M('dynamic')],m+'mlp_conv',stage=0)
        add(p+'gate_proj','linear',M('gate_proj'),[S(p+'mlp_pre')],m+'mlp.gate_proj')
        add(p+'gate_activated','silu',M('gate_activated'),[M('gate_proj')])
        add(p+'up_proj','linear',M('up_proj'),[S(p+'mlp_pre')],m+'mlp.up_proj')
        add(p+'gate_up','multiply',M('gate_up'),[M('gate_activated'),M('up_proj')])
        add(p+'down_proj','linear',M('down_proj'),[M('gate_up')],m+'mlp.down_proj')
        add(p+'mlp_post','conv',S(p+'mlp_post'),[M('down_proj'),M('dynamic')],m+'mlp_conv',stage=1)
        add(p+'residual','add',S(p+'residual'),[M('input'),S(p+'mlp_post')])
        # The whole layer from its own native input and native context keys and values.
        for key in ('attn_pre','q_norm','q_rope','k_norm','k_rope','attn_post','mlp_pre','mlp_post','residual'):
            add(p+'replay_'+key,'layer',S(p+key),[A('input'),C('k_rope'),C('v_proj')],layer=layer,plane=p+key)
    add('block_hidden','final_norm',S('block_hidden'),[S('layer4_residual')],'norm')
    add('raw_logits','head',S('raw_logits'),[S('block_hidden')],'lm_head')
    add('selector_hidden','linear',S('selector_hidden'),[S('block_hidden')],'candidate_selector.hidden_projection')
    add('selector_scores','selector',S('selector_scores'),[S('selector_hidden'),S('raw_logits')],'candidate_selector',ids='reference')
    actual=body.draft.actual_selector_files(case)[1]
    add('actual_selector_scores','selector',actual,[S('selector_hidden'),S('raw_logits'),S('candidate_ids')],'candidate_selector',ids='native')
    return result


def contractions():
    """Every [name, size] that one order arm permutes over the three cases."""
    H=body.fmt.HIDDEN
    result=[['fc',H*len(body.fmt.TAPS)],['hidden_norm',H],['norm',H],['lm_head',H],['candidate_selector.hidden_projection',H],
            ['candidate_selector/rank',body.fmt.RANK]]
    for layer in LAYERS:
        p=f'layers.{layer}.';a=p+'self_attn.'
        result+=[[a+key+'_proj',H] for key in 'qkv']+[[a+'o_proj',4096],[a+'q_norm',128],[a+'k_norm',128]]
        result+=[[p+'mlp.gate_proj',H],[p+'mlp.up_proj',H],[p+'mlp.down_proj',3*H]]
        result+=[[p+key,H] for key in ('attention_conv.kernel_projection','mlp_conv.kernel_projection','input_layernorm','post_attention_layernorm')]
        result+=[[a+'attention/width',128]]+[[a+'attention/keys',context_rows(case)+case['block_rows']] for case in CASES.values()]
    return sorted(result)


def verify_child(document,child,bindings,plan_sha):
    from scripts.ci import glimmer_native as g
    request=document['request'];geometry=route('draft',request)
    if (geometry is None or document.get(FIELD)!=geometry
            or any(key in document for key in ('nvfp4_draft_parity','w8a16_draft_parity','nvfp4_draft_components',body.FIELD,
                                              'nvfp4_draft_same_input','nvfp4_draft_arithmetic'))):
        raise ValueError('wrong exact draft sensitivity plan')
    expected=dict(schema='glimmer-draft-native-child-v1',request=request,source=document['source'],model=document['model'],
                  proof=document['proof'],plan_sha256=plan_sha,bindings=bindings,inputs={})
    if set(child)!=set(expected)|{'rows','runtime','generation'} or not raw.equivalent({k:child[k] for k in expected},expected):
        raise ValueError('wrong draft sensitivity native identity')
    generation=child['generation']
    parity.exact_keys(generation,('accepted','cases','layers','native_arms','handle'),'draft sensitivity scope')
    if (generation['accepted'] is not False
            or (generation['cases'],generation['layers'],generation['native_arms'])!=(CASE_NAMES,LAYERS,NATIVE_ARMS)):
        raise ValueError('wrong draft sensitivity native scope')
    workspace.verify_handle(generation['handle'])
    names=inventory()
    if set(child['rows'])!=set(names):
        raise ValueError('foreign or missing draft sensitivity plane')
    for name,shape in names.items():
        row=child['rows'][name]
        if set(row)!={'shape','sha256'} or row['shape']!=shape or any(type(n) is not int for n in row['shape']) or not parity.sha(row['sha256']):
            raise ValueError('wrong draft sensitivity plane shape or digest')
    for case in CASES.values():
        for layer in LAYERS:
            p=f'layer{layer}_'
            same=[(p+'attn_'+key,p+key) for key in ('q_norm','q_rope','k_norm','k_rope')]
            same.append((p+'attn_input','raw_embeddings' if layer==0 else f'layer{layer-1}_residual'))
            if any(child['rows'][operand(case,a)]!=child['rows'][stock(case,b)] for a,b in same):
                raise ValueError('captured draft operand differs from its ordinary plane')
    runtime=child['runtime'];integers=(parity.RUNTIME_INTEGERS-{'parity_extra_bytes'})|{'sensitivity_extra_bytes'}
    parity.exact_keys(runtime,parity.RUNTIME_STRINGS|integers|parity.RUNTIME_NULLS,'draft sensitivity runtime')
    if (any(type(runtime[k]) is not str for k in parity.RUNTIME_STRINGS) or any(type(runtime[k]) is not int for k in integers)
            or any(runtime[k] is not None for k in parity.RUNTIME_NULLS) or runtime['sensitivity_extra_bytes']!=EXTRA_BYTES
            or runtime['host_required_bytes']+EXTRA_BYTES>document['policy']['childFootprintCapBytes']
            or runtime['device_required_bytes']+EXTRA_BYTES>document['policy']['childGpuCapBytes']):
        raise ValueError('wrong bounded draft sensitivity runtime')
    g.quant_native.verify_identity(document,runtime);g.verify_pair(document,runtime)


def check_raw(folder,child):
    if native.linked(folder) or {p.name for p in folder.iterdir()}!=set(child['rows'])|{'native.json'}:
        raise ValueError('foreign or missing draft sensitivity scratch')
    total=0
    for name,entry in child['rows'].items():
        path=folder/name;size=path.stat().st_size
        if (native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or digest(path)!=entry['sha256']
                or size!=(4*math.prod(entry['shape']) if not name.endswith('.json') else size) or (name.endswith('.json') and size>64*1024)):
            raise ValueError('wrong draft sensitivity scratch extent or digest')
        total+=size
    if total>RAW_BYTES:
        raise ValueError('draft sensitivity scratch exceeds its cap')
    return total


def verify_context(folder,child):
    """The full context rows must contain the three rows the ordinary proof samples."""
    for case in CASES.values():
        n=context_rows(case)
        pairs=[('context_fc','context_fc'),('context_norm','context_norm')]
        pairs+=[(f'layer{l}_context_{full}',f'layer{l}_context_{key}') for l in LAYERS
                for full,key in (('k_norm','k_norm'),('k_rope','k_rope'),('v_proj','v'))]
        for full,sampled in pairs:
            path=folder/operand(case,full);width=4*child['rows'][path.name]['shape'][1]
            with path.open('rb') as stream:
                rows=[]
                for i in (0,(n-1)//2,n-1):
                    stream.seek(i*width);rows.append(stream.read(width))
            if b''.join(rows)!=(folder/stock(case,sampled)).read_bytes():
                raise ValueError('captured context rows differ from the ordinary sampled rows')


# ---- Retained native rows -----------------------------------------------------------------

def shrink(data):
    """BF16 bytes of f32le data when every value is exactly BF16, else None."""
    if any(data[0::4]) or any(data[1::4]):
        return None
    out=bytearray(len(data)//2);out[0::2]=data[2::4];out[1::2]=data[3::4]
    return bytes(out)


def expand(data):
    out=bytearray(len(data)*2);out[2::4]=data[0::2];out[3::4]=data[1::2]
    return bytes(out)


def retain_raw(folder,target,names):
    """Copy named native files without loss, once per content, within RETAINED_BYTES."""
    target.mkdir();index={};stored={};total=0
    for name in sorted(names):
        data=(folder/name).read_bytes();sha=hashlib.sha256(data).hexdigest()
        if sha not in stored:
            packed=shrink(data) if name.endswith('.f32le') else None
            file=name if packed is None else name.removesuffix('.f32le')+'.bf16le'
            content=data if packed is None else packed
            if total+len(content)>RETAINED_BYTES:
                raise ValueError('retained native rows exceed their artifact cap')
            with (target/file).open('xb') as stream:
                stream.write(content)
            total+=len(content);stored[sha]=dict(file=file,stored_sha256=hashlib.sha256(content).hexdigest())
        index[name]=dict(sha256=sha,**stored[sha])
    return dict(bytes=total,files=index)


def verify_retained(target,index,child):
    parity.exact_keys(index,('bytes','files'),'retained raw index')
    if set(index['files'])!=set(child['rows']) or {p.name for p in target.iterdir()}!={v['file'] for v in index['files'].values()}:
        raise ValueError('foreign or missing retained native rows')
    total=0;checked={}
    for name,entry in index['files'].items():
        parity.exact_keys(entry,('sha256','file','stored_sha256'),'retained raw entry')
        if entry['sha256']!=child['rows'][name]['sha256']:
            raise ValueError('retained native rows do not match the native digest')
        if entry['file'] not in checked:
            path=target/entry['file']
            if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>RETAINED_BYTES-total:
                raise ValueError('unsafe or oversized retained native rows')
            data=path.read_bytes();total+=len(data)
            full=expand(data) if path.suffix=='.bf16le' else data
            checked[entry['file']]=(hashlib.sha256(data).hexdigest(),hashlib.sha256(full).hexdigest())
        if checked[entry['file']]!=(entry['stored_sha256'],entry['sha256']):
            raise ValueError('retained native rows changed')
    if type(index['bytes']) is not int or index['bytes']!=total:
        raise ValueError('wrong retained native extent')


# ---- Teacher report -----------------------------------------------------------------------

def finite(value,label):
    """No JSON number may be nonfinite anywhere in the report."""
    if isinstance(value,dict):
        for key,item in value.items():
            finite(item,label)
    elif isinstance(value,list):
        for item in value:
            finite(item,label)
    elif isinstance(value,float) and not math.isfinite(value):
        raise ValueError('nonfinite value in '+label)


def save(path,report):
    data=canonical(report)
    if len(data)>REPORT_BYTES:
        raise ValueError('draft sensitivity report exceeds its cap')
    temporary=path.with_suffix('.partial');temporary.write_bytes(data);os.replace(temporary,path)


class Steps:
    """Run named teacher steps; keep the report after each one, whatever happened."""

    def __init__(self,path,report):
        self.path,self.report=path,report;self.stopped=False
        report['steps']=[dict(name=name,status='not_run',error='not run',seconds=0.) for name in STEPS]
        save(path,report)

    def run(self,name,action,*,required=False):
        entry,=[step for step in self.report['steps'] if step['name']==name]
        if self.stopped:
            return
        started=time.monotonic()
        try:
            action();entry.update(status='ok',error=None)
        except Exception as error:
            entry.update(status='failed',error=f'{type(error).__name__}: {error}'[:300]);self.stopped=required
        entry['seconds']=time.monotonic()-started
        # Stdout carries only the completion marker, which the controller compares exactly.
        print(f"{name}: {entry['status']}",file=sys.stderr,flush=True)
        try:
            save(self.path,self.report)
        except ValueError as error:
            # Drop only what this step added; the earlier evidence must survive.
            for part in ('arms','orders','same_input'):
                self.report[part].pop(name.removeprefix('same_input:'),None)
            if name=='native':
                self.report['native_signed']={}
            entry.update(status='failed',error=f'{type(error).__name__}: {error}'[:300]);save(self.path,self.report)

    @staticmethod
    def finish():
        """A failed step is a finished report: the controller refuses it and names the step."""
        print(MARKER.decode(),flush=True)


def failed_step(report):
    return next((step['name'] for step in report['steps'] if step['status']!='ok'),None)


SIGNED={'rows','columns','changed','sign_of_zero','mean_error','mean_error_over_rms','mean_error_t','sign_balance','magnitude_balance','magnitude_ratio',
        'gain','rms_error_steps','worst','worst_row','worst_channel','displaced_rows','first_displaced_rows',
        'ambiguous_rows'}


def verify_signed(value,shape,identical):
    """`identical` compares bytes. Equal values may still differ in the sign of zero."""
    extra='row_relative_rmse' if shape[0]<=16 else 'row_band_relative_rmse'
    parity.exact_keys(value,SIGNED|{extra},'signed draft summary')
    parity.exact_keys(value['worst'],METRICS,'signed draft worst row')
    if ([value['rows'],value['columns']]!=shape or not parity.integer(value['changed'],0,math.prod(shape))
            or not parity.integer(value['sign_of_zero'],0,math.prod(shape)-value['changed'])
            or (value['changed']+value['sign_of_zero']==0)!=identical or not -1<=value['sign_balance']<=1 or not -1<=value['magnitude_balance']<=1
            or not parity.integer(value['displaced_rows'],0,shape[0]) or not parity.integer(value['ambiguous_rows'],0,shape[0]-value['displaced_rows'])
            or len(value['first_displaced_rows'])!=min(16,value['displaced_rows']) or not parity.integer(value['worst_row']['index'],0,shape[0]-1)
            or not parity.integer(value['worst_channel']['index'],0,shape[1]-1)
            or len(value[extra])!=min(16,shape[0]) or value['worst']['relative_rmse']!=max(value[extra])
            or (value['changed']==0 and (value['mean_error']!=0 or value['rms_error_steps']!=0 or any(value['worst'].values())
                                         or value['displaced_rows'] or value['ambiguous_rows']))
            or (value['changed']!=0 and value['worst']['peak_relative_abs']==0)):
        raise ValueError('wrong signed draft summary')


def verify_nearest(value,operation,changed):
    parity.exact_keys(value,('rms_error','nearest'),'nearest draft equation')
    errors=value['rms_error'];parity.exact_keys(errors,['teacher',*WRONG_EQUATIONS[operation]],'nearest draft equation errors')
    if any(type(x) not in (int,float) or x<0 for x in errors.values()) or (errors['teacher']==0)!=(changed==0):
        raise ValueError('wrong nearest draft equation errors')
    best=min(errors.values())
    # Ties go to the frozen equation; a tie between two wrong ones may name either.
    if value['nearest'] not in errors or errors[value['nearest']]!=best or (best==errors['teacher'] and value['nearest']!='teacher'):
        raise ValueError('nearest draft equation disagrees with its errors')


def verify_device(document,device):
    policy=teacher_policy(document)
    parity.exact_keys(device,('torch','cuda_uuid','cuda_ordinal','allocator','tf32','bf16_reduced_precision_reduction','deterministic',
                              'draft_loaded_bytes','target_loaded_bytes','peak_allocated_bytes','peak_reserved_bytes'),'teacher device')
    loaded=device['draft_loaded_bytes'];target=device['target_loaded_bytes']
    if (device['torch']!='2.11.0+cu130' or device['cuda_uuid']!=policy['cudaDeviceUuid'] or not parity.integer(device['cuda_ordinal'],0,0)
            or device['allocator']!='native' or device['tf32'] is not False or device['bf16_reduced_precision_reduction'] is not False
            or device['deterministic'] is not True or type(loaded) is not int or loaded!=document['draft']['live_tensor_bytes']
            or not parity.integer(target,1,policy['childGpuCapBytes'])
            or not parity.integer(device['peak_allocated_bytes'],loaded+target,policy['childGpuCapBytes'])
            or not parity.integer(device['peak_reserved_bytes'],device['peak_allocated_bytes'],policy['childGpuCapBytes'])):
        raise ValueError('wrong draft sensitivity teacher device or memory')


def verify_report(document,child,report,reference,child_sha):
    """Refuse a foreign, incomplete, nonfinite or altered teacher report."""
    parity.exact_keys(report,('schema','accepted','source','request','plan_sha256','draft','target','native_child_sha256','device','steps',
                              'primary','arms','native_signed','orders','same_input'),'draft sensitivity report')
    finite(report,'draft sensitivity report')
    if (report['schema']!=REPORT_SCHEMA or report['accepted'] is not False or report['native_child_sha256']!=child_sha
            or report['plan_sha256']!=child['plan_sha256']
            or any(report[key]!=document[name] for key,name in (('source','source'),('request','request'),('draft','draft'),('target','model')))):
        raise ValueError('wrong draft sensitivity report identity')
    if not isinstance(report['steps'],list) or [step.get('name') for step in report['steps']]!=STEPS:
        raise ValueError('wrong draft sensitivity step inventory')
    for step in report['steps']:
        parity.exact_keys(step,('name','status','error','seconds'),'draft sensitivity step')
        if step['status'] not in ('ok','failed','not_run') or (step['status']=='ok')!=(step['error'] is None):
            raise ValueError('wrong draft sensitivity step status')
    failed=failed_step(report)
    if failed is not None:
        raise FailedStep('draft sensitivity step did not finish: '+failed)
    verify_device(document,report['device'])
    if set(report['primary'])!=set(CASES) or set(report['arms'])!=set(ARMS) or set(report['native_signed'])!=set(CASES) or set(report['same_input'])!=set(CASES):
        raise ValueError('incomplete draft sensitivity arms or cases')
    for name,case in CASES.items():
        shapes=body.fmt.matrix_shapes(case);keys=set(shapes)-{'candidate_ids'}
        sealed={key:digest(reference/stock(case,key)) for key in shapes}
        if report['primary'][name]!=sealed:
            raise ValueError('the BF16 primary did not reproduce the sealed draft reference')
        for arm in ARMS:
            value=report['arms'][arm].get(name)
            parity.exact_keys(value,('candidate_rows_changed','planes'),'draft sensitivity arm')
            if not parity.integer(value['candidate_rows_changed'],0,case['block_rows']-1) or set(value['planes'])!=keys:
                raise ValueError('incomplete draft sensitivity arm planes')
            for key,rows in value['planes'].items():
                if (len(rows)!=shapes[key][0] or any(len(row)!=3 or any(type(x) not in (int,float) or x<0 for x in row) or row[2]>2 for row in rows)
                        or (arm=='control' and any(any(row) for row in rows))):
                    raise ValueError('wrong draft sensitivity row distances')
            if arm=='control' and value['candidate_rows_changed']:
                raise ValueError('the parametric teacher differs from the reference equations')
        signed=report['native_signed'][name]
        if set(signed)!=keys:
            raise ValueError('incomplete native signed summary')
        for key,value in signed.items():
            verify_signed(value,shapes[key],child['rows'][stock(case,key)]['sha256']==sealed[key])
            if [max(row[i] for row in report['arms']['native'][name]['planes'][key]) for i in range(3)]!=[value['worst'][m] for m in METRICS]:
                raise ValueError('native signed summary disagrees with its row distances')
        ops=operations(case);results=report['same_input'][name]
        if not isinstance(results,list) or len(results)!=len(ops):
            raise ValueError('incomplete same-input operation inventory')
        for op,value in zip(ops,results,strict=True):
            fields={'name','inputs','native_sha256','teacher_sha256','signed','steps'}
            parity.exact_keys(value,fields|({'nearest'} if op['operation'] in WRONG_EQUATIONS else set()),'same-input operation')
            row=child['rows'][op['output']]
            if (value['name']!=op['name'] or value['inputs']!=[dict(file=n,sha256=child['rows'][n]['sha256']) for n in op['inputs']]
                    or value['native_sha256']!=row['sha256'] or not parity.sha(value['teacher_sha256'])):
                raise ValueError('wrong same-input operand or output binding')
            verify_signed(value['signed'],row['shape'],value['teacher_sha256']==value['native_sha256'])
            if op['operation'] in WRONG_EQUATIONS:
                verify_nearest(value['nearest'],op['operation'],value['signed']['changed'])
            parity.exact_keys(value['steps'],('native_to_teacher','native_to_fp32','teacher_to_fp32','order_to_teacher'),'same-input error scale')
            if any(x<0 for x in value['steps'].values()) or value['steps']['native_to_teacher']!=value['signed']['rms_error_steps']:
                raise ValueError('wrong same-input error scale')
    parity.exact_keys(report['orders'],ORDER_ARMS,'summation orders')
    expected=contractions()
    for value in report['orders'].values():
        parity.exact_keys(value,('contractions','sha256'),'summation order')
        if value['contractions']!=expected or not parity.sha(value['sha256']):
            raise ValueError('an order arm did not permute exactly every contraction')
    if len({value['sha256'] for value in report['orders'].values()})!=len(SEEDS):
        raise ValueError('repeated summation order')


# ---- Derived result -----------------------------------------------------------------------

def worst(rows):
    return dict(zip(METRICS,(max(row[i] for row in rows) for i in range(3)),strict=True))


def table(report):
    """Per case and plane: the fixed limit, the native error and every teacher arm."""
    result=[]
    for name,case in CASES.items():
        for key in body.component_order(case):
            def of(arm):return worst(report['arms'][arm][name]['planes'][key])
            orders=[of(arm) for arm in ORDER_ARMS]
            result.append(dict(case=name,key=key,limit=body.fmt.limits_for(key),native=of('native'),native_workspace=of('native_workspace'),
                               fp32_shadow=of('fp32_shadow'),fp32_projection=of('fp32_projection'),
                               order_min={m:min(o[m] for o in orders) for m in METRICS},
                               order_median={m:statistics.median(o[m] for o in orders) for m in METRICS},
                               order_max={m:max(o[m] for o in orders) for m in METRICS}))
    return result


def matches(report,arm,record):
    return [name for name in CASES if all(math.isclose(worst(report['arms'][arm][name]['planes'][record['key']])[m],record['worst'][m],
                                                       rel_tol=1e-9,abs_tol=1e-12) for m in METRICS)]


def workspace_result(document,child,report):
    """Does the Q8 target's cuBLAS workspace alone turn this draft into the Q8-paired one?"""
    names=body.inventory();identity={}
    for arm in NATIVE_ARMS:
        prefix='' if arm=='stock' else arm+'.'
        identity[arm]=arithmetic.matrix_identity({name:child['rows'][prefix+name] for name in names})
    changed=sorted(name for name in names if child['rows'][name]!=child['rows']['workspace.'+name])
    found={name:{arm:matches(report,NATIVE_REPORTS[arm],record) for arm in NATIVE_ARMS} for name,record in RECORDED.items()}
    restored=identity['restored']==identity['stock']
    if document['request']['draft_tier']!='bf16':
        verdict='not_tested_for_this_draft'
    elif not restored or not found['bf16_target_bf16_draft']['stock']:
        verdict='inconclusive_stock_not_reproduced'
    elif not changed:
        verdict='refuted'
    else:
        # A real change that misses the recorded value does not exclude the explanation.
        verdict='confirmed' if found['q8_target_bf16_draft']['workspace'] else 'not_reproduced'
    return dict(explanation=verdict,restored_equals_stock=restored,changed_by_workspace=changed,identity=identity,
                recorded_values_reproduced_in=found)


BIAS=('mean_error_over_rms','mean_error_t','sign_balance','magnitude_balance','magnitude_ratio')
ROWS=('displaced_rows','first_displaced_rows','ambiguous_rows','sign_of_zero')


def signed_result(report):
    """Bias, displacement and nearest-equation summaries, without any threshold."""
    def compact(case,name,value):
        return dict(case=case,name=name,**{key:value[key] for key in (*BIAS,*ROWS)})
    replayed=[];native_rows=[]
    for case in CASES:
        native_rows+=[compact(case,key,value) for key,value in sorted(report['native_signed'][case].items())]
        for value in report['same_input'][case]:
            row=dict(compact(case,value['name'],value['signed']),steps=value['steps'])
            if 'nearest' in value:
                row['nearest']=value['nearest']
            replayed.append(row)
    def size(row,key):
        return abs(row[key]-1 if key=='magnitude_ratio' else row[key])
    def largest(rows):
        found={}
        for key in BIAS:
            best=rows[0]
            for row in rows:
                if size(row,key)>size(best,key):
                    best=row
            found[key]=dict(case=best['case'],name=best['name'],value=best[key])
        return found
    def named(rows,key):
        return [dict(case=row['case'],name=row['name'],count=row[key]) for row in rows if row[key]]
    def overview(rows):
        return dict(largest_bias=largest(rows),**{key:named(rows,key) for key in ('displaced_rows','ambiguous_rows','sign_of_zero')})
    wrong=[dict(case=row['case'],name=row['name'],**row['nearest']) for row in replayed if row.get('nearest',{}).get('nearest','teacher')!='teacher']
    return dict(same_input=dict(overview(replayed),nearer_to_a_wrong_equation=wrong,operations=replayed),
                end_to_end=dict(overview(native_rows),planes=native_rows))


def result(document,child,report):
    return dict(accepted=False,table=table(report),signed=signed_result(report),workspace=workspace_result(document,child,report))


# ---- Guarded teacher ----------------------------------------------------------------------

def teacher_command(python,script,out,paths,roots,child_path,work):
    return [str(python),'-I','-B',str(script),str(out/'plan.json'),str(paths['model']),str(paths['draft']),
            str(roots['draft_reference']),str(child_path),str(work/'teacher.json')]


def validate_teacher_command(argv,run,attempt,paths):
    if not isinstance(argv,list) or len(argv)!=10 or argv[1:3]!=['-I','-B']:
        raise ValueError('wrong exact teacher invocation')
    python,script,plan,model,draft,reference,rows,report=(PureWindowsPath(argv[i]) for i in (0,3,4,5,6,7,8,9))
    root=plan.parent.parent;work=root/f'glimmer-draft-native-work-{run}-{attempt}'
    if (not all(path.is_absolute() for path in (python,script,plan,model,draft,reference,rows,report))
            or python!=root/f'glimmer-draft-teacher-{run}-{attempt}'/'Scripts/python.exe'
            or plan!=root/f'glimmer-draft-native-{run}-{attempt}'/'plan.json' or reference!=work/'draft-reference'
            or rows!=work/'rows' or report!=work/'teacher.json'
            or model!=PureWindowsPath(paths['model']) or draft!=PureWindowsPath(paths['draft'])
            or script.parts[-3:]!=PureWindowsPath(SCRIPT).parts or script.parts[-4]!=f'glimmer-draft-native-src-{run}-{attempt}'):
        raise ValueError('teacher invocation escaped exact owned work or sealed source')


def run_teacher(out,work,child_path,document,child,roots,run,attempt,paths,diagnostics):
    from scripts.ci import glimmer_native as g
    root=work.parent;python=root/f'glimmer-draft-teacher-{run}-{attempt}'/'Scripts/python.exe'
    native.unlinked_path(python,root)
    if native.linked(python) or not python.is_file() or (work/'teacher.json').exists():
        raise ValueError('missing hash-locked teacher environment or stale output')
    argv=teacher_command(python,g.ROOT/SCRIPT,out,paths,roots,child_path,work)
    validate_teacher_command(argv,run,attempt,paths)
    env=offline_environment()
    for name in ('HF_TOKEN_PATH','HF_HOME','HF_MODULES_CACHE','HF_HUB_CACHE','PYTORCH_NO_CUDA_MEMORY_CACHING','PYTORCH_CUDA_ALLOC_CONF','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
        env.pop(name,None)
    env.update(PYTORCH_ALLOC_CONF='backend:native',CUBLAS_WORKSPACE_CONFIG=':4096:8',NVIDIA_TF32_OVERRIDE='0')
    policy=teacher_policy(document);write(work/'teacher-stage-policy.json',policy)
    diagnostics['sensitivity_step']='teacher_process'
    supervision=guarded(argv,'candle-cuda',load_policy(work/'teacher-stage-policy.json'),work,env,label='teacher')
    diagnostics['sensitivity_step']='teacher_supervision'
    g.quant_native.verify_supervision(dict(document,policy=policy),supervision,argv)
    diagnostics['sensitivity_step']='teacher_report'
    report=read_report(work/'teacher.json')
    failed=failed_step(report)
    if failed is not None:
        diagnostics['sensitivity_step']='teacher:'+failed
    verify_report(document,child,report,roots['draft_reference'],digest(child_path/'native.json'))
    if (work/'teacher.stdout.log').read_bytes() not in (MARKER+b'\n',MARKER+b'\r\n'):
        raise ValueError('wrong exact teacher completion marker')
    return dict(argv=argv,supervision=supervision)


def read_report(path):
    if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>REPORT_BYTES:
        raise ValueError('missing or oversized draft sensitivity report')
    return raw.read_json(path)


# ---- Sealing, replay and failure retention ---------------------------------------------------

def files_of(out):
    result={}
    for path in out.rglob('*'):
        if path==out/'diagnostic.json' or path in (out/'rows',out/'raw'):
            continue
        if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1:
            raise ValueError('unsafe draft sensitivity artifact member')
        result[path.relative_to(out).as_posix()]=digest(path)
    return result


def evidence(out,document,roots,bindings,plan_sha,teacher,run,attempt,paths):
    from scripts.ci import glimmer_native as g
    if (g.reference_binding(document,roots)!=bindings or (out/'plan.json').read_bytes()!=canonical(document)
            or digest(out/'plan.json')!=plan_sha or (out/'receipt.json').exists()):
        raise ValueError('draft sensitivity plan, reference or source changed')
    path=out/'rows/native.json'
    if native.linked(path) or path.stat().st_size>CHILD_BYTES or {p.name for p in path.parent.iterdir()}!={'native.json'}:
        raise ValueError('wrong draft sensitivity native metadata')
    child=raw.read_json(path);verify_child(document,child,bindings,plan_sha)
    index=raw.read_json(out/'raw.json');verify_retained(out/'raw',index,child)
    report=read_report(out/'report.json');verify_report(document,child,report,roots['draft_reference'],digest(path))
    parity.exact_keys(teacher,('argv','supervision'),'draft sensitivity teacher')
    validate_teacher_command(teacher['argv'],run,attempt,paths)
    g.quant_native.verify_supervision(dict(document,policy=teacher_policy(document)),teacher['supervision'],teacher['argv'])
    files=files_of(out)
    if set(files)!=g.BASE_OUTPUTS|{'report.json','raw.json'}|{'raw/'+v['file'] for v in index['files'].values()}:
        raise ValueError('foreign or missing draft sensitivity artifact member')
    return dict(source=document['source'],request=document['request'],proof=document['proof'],model=document['model'],draft=document['draft'],
                staged_model=document['staged_model'],policy=document['policy'],teacher_policy=teacher_policy(document),plan_sha256=plan_sha,
                bindings=bindings,files=files,runtime=child['runtime'],teacher=teacher,result=result(document,child,report))


def seal(out,work,child_path,document,roots,run,attempt,*,bindings,plan_sha,paths,diagnostics,**execution):
    from scripts.ci import glimmer_native as g
    diagnostics['sensitivity_step']='native_rows'
    file=child_path/'native.json'
    if native.linked(file) or not file.is_file() or file.stat().st_nlink!=1 or file.stat().st_size>CHILD_BYTES:
        raise ValueError('wrong draft sensitivity native metadata')
    child=raw.read_json(file);verify_child(document,child,bindings,plan_sha)
    before=check_raw(child_path,child);verify_context(child_path,child)
    teacher=run_teacher(out,work,child_path,document,child,roots,run,attempt,paths,diagnostics)
    diagnostics['sensitivity_step']='seal'
    if check_raw(child_path,child)!=before or raw.read_json(file)!=child:
        raise ValueError('native draft rows changed during the teacher run')
    g.verify_source_bytes(document,paths)
    (out/'rows').mkdir();shutil.copyfile(file,out/'rows/native.json')
    shutil.copyfile(work/'teacher.json',out/'report.json')
    write(out/'raw.json',retain_raw(child_path,out/'raw',child['rows']))
    value=evidence(out,document,roots,bindings,plan_sha,teacher,run,attempt,paths)
    write(out/'diagnostic.json',dict(schema=SCHEMA,accepted=False,run_id=run,run_attempt=attempt,paths=paths,**value,**execution))
    replay(out,document,roots,run,attempt)
    shutil.rmtree(child_path)
    print(canonical(dict(accepted=False,diagnostic=SCHEMA,run_id=run,source=document['source']['revision'],
                         draft=document['request']['draft_tier'],workspace=value['result']['workspace']['explanation'])).decode().strip())


def replay(out,document,roots,run,attempt):
    from scripts.ci import glimmer_native as g
    path=out/'diagnostic.json'
    if native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size>REPORT_BYTES:
        raise ValueError('wrong draft sensitivity diagnostic')
    receipt=raw.read_json(path)
    expected=dict(schema=SCHEMA,accepted=False,run_id=run,run_attempt=attempt,paths=receipt['paths'],
                  **evidence(out,document,roots,receipt['bindings'],receipt['plan_sha256'],receipt['teacher'],run,attempt,receipt['paths']))
    rest={'compiled','executable_sha256','toolchain','build_preparation','discovery','discovery_argv','supervision','body_argv','execution','input_assessment'}
    if receipt['accepted'] is not False or set(receipt)!=set(expected)|rest or not raw.equivalent({k:receipt[k] for k in expected},expected):
        raise ValueError('draft sensitivity diagnostic differs from its evidence')
    _,_,_,inputs=g.replay_execution(out,document,receipt);g.verify_loaded(document,inputs,receipt['paths'])
    return dict(accepted=False,receipt_sha256=digest(path),result=receipt['result'])


def retain(work,out,child_path,folder,diagnostics,error):
    """Keep every finished part of a failed run and name the failing step. Never raises."""
    step=diagnostics.get('sensitivity_step')
    if step is None:
        step='native_process' if (work/'body.stdout.log').exists() else 'setup_or_build'
    problems=[]
    def attempt(label,action,*args):
        try:
            action(*args)
        except Exception as problem:
            problems.append(f'{label}: {type(problem).__name__}: {problem}'[:300])
    def copy(source,name,cap):
        if source.is_file():
            if native.linked(source) or source.stat().st_size>cap:
                raise ValueError('unsafe or oversized partial evidence')
            shutil.copyfile(source,folder/name)
    def rows():
        names=[p.name for p in child_path.iterdir() if p.name!='native.json' and p.is_file() and not native.linked(p)]
        if sum((child_path/name).stat().st_size for name in names)>RAW_BYTES:
            raise ValueError('partial native rows exceed their cap')
        write(folder/'raw.json',retain_raw(child_path,folder/'raw',names))
    folder.mkdir(parents=True,exist_ok=True)
    attempt('report',copy,work/'teacher.json','report.json',REPORT_BYTES)
    attempt('native',copy,child_path/'native.json','native.json',CHILD_BYTES)
    attempt('plan',copy,out/'plan.json','plan.json',8*MIB)
    for name in ('teacher.stdout.log','teacher.stderr.log','teacher.events.jsonl','teacher.failure.json'):
        attempt(name,copy,work/name,name,16*MIB)
    if child_path.is_dir():
        attempt('raw',rows)
    attempt('status',write,folder/'sensitivity-status.json',dict(schema=SCHEMA,accepted=False,failed_step=step,
            failure=type(error).__name__,message=str(error)[:300],retention_problems=problems))
    # A stage whose device release was not verified may still own the scratch.
    if child_path.is_dir() and not isinstance(error,SupervisionError):
        attempt('cleanup',shutil.rmtree,child_path)
    error.add_note(f'Draft sensitivity diagnostic failed at step {step}; partial evidence retained'+(f' with problems: {problems}' if problems else ''))
