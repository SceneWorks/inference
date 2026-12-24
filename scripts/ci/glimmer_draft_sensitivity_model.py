"""Guarded pinned-Torch teacher of the draft rounding-sensitivity diagnostic (SW-7679).

The primary is the unmodified reference implementation. Every other arm runs one
parametric copy of the same equations; its `control` arm keeps the reference order and
rounding and must equal the primary bitwise, which proves the copy before it is varied.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from uuid import UUID

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.ci import glimmer_draft_reference_model as original
from scripts.ci import glimmer_draft_sensitivity as diagnostic
from scripts.ci import glimmer_draft_sensitivity_metrics as metrics
from scripts.ci import glimmer_quant_reference_model as quant
from scripts.ci import glimmer_reference_model as base
from scripts.ci.sensenova_loop_assets import digest
from scripts.media_campaign_supervisor import canonical

fmt=diagnostic.body.fmt
DEVICE=base.DEVICE


class Arm:
    """The draft equations with one numerical choice changed.

    control          the reference's BF16 rounding points and summation order
    order (seed)     the same rounding points; every contraction summed in a permuted order
    fp32_projection  as control, but every projection accumulates in FP32 and rounds once
    fp32_shadow      no BF16 rounding of any activation
    """

    def __init__(self,draft,target,kind,seed=None):
        if kind not in ('control','order','fp32_projection','fp32_shadow') or (kind=='order')!=(seed is not None):
            raise ValueError('unknown draft arithmetic arm')
        self.draft,self.target,self.kind,self.seed=draft,target,kind,seed
        self.orders={}

    # Rounding and order ----------------------------------------------------------------
    def round(self,x):
        return x if self.kind=='fp32_shadow' else x.bfloat16()

    def lift(self,x):
        return x.float() if self.kind=='fp32_shadow' else x

    def order(self,name,size):
        if self.kind!='order':
            return None
        key=(name,size)
        if key not in self.orders:
            self.orders[key]=torch.from_numpy(metrics.order(self.seed,name,size)).to(DEVICE)
        return self.orders[key]

    def order_record(self):
        text=''.join(f'{name}|{size}|{hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()}\n'
                     for (name,size),value in sorted(self.orders.items()))
        return dict(contractions=len(self.orders),sha256=hashlib.sha256(text.encode()).hexdigest())

    @staticmethod
    def take(x,order,dim=-1):
        return x if order is None else x.index_select(dim%x.ndim,order)

    # Contractions ------------------------------------------------------------------------
    def dense(self,x,weight,name):
        if self.kind in ('fp32_projection','fp32_shadow'):
            return self.round(F.linear(x.float(),weight.float()))
        order=self.order(name,weight.shape[1])
        return F.linear(self.take(x,order),self.take(weight,order))

    def packed(self,x,rows,tile,decode,factor,name):
        """Permute only after decoding, so every weight and scale is unchanged."""
        flat=x.float();order=self.order(name,flat.shape[1]);flat=self.take(flat,order);out=[]
        for start in range(0,rows,tile):
            decoded=decode(slice(start,min(rows,start+tile)))
            out.append(self.round(F.linear(flat,self.take(decoded,order))*factor))
        return torch.cat(out,1)

    def linear(self,x,module):
        weight=self.draft.weights[module+'.weight']
        if weight.dtype==torch.bfloat16:
            return self.dense(x,weight,module)
        if self.draft.tier!='nvfp4':
            raise ValueError('foreign draft projection')
        scale,factor=(self.draft.weights[module+suffix] for suffix in ('.weight_scale','.weight_scale_2'))
        n,k=self.draft.logical[module+'.weight'][1]
        def decode(rows):
            return (quant.e2m1(quant.unpack4(weight[rows])).reshape(-1,k//16,16)*quant.e4m3(scale[rows]).unsqueeze(-1)).reshape(-1,k)
        return self.packed(x,n,original.ROW_TILE,decode,factor.float(),module)

    def head(self,x):
        weight=self.target.weights['lm_head.weight']
        if weight.dtype==torch.bfloat16:
            return self.dense(x,weight,'lm_head').float()
        if (self.target.build,self.target.formats['lm_head']['quant_algo'])!=('nvfp4','W4A16_NVFP4'):
            raise ValueError('foreign target head')
        return self.packed(x,self.target.dense['lm_head.weight'][1][0],quant.ROW_TILE,
                           lambda rows:self.target.matrix('lm_head',rows),self.target.global_scale('lm_head'),'lm_head').float()

    def embedding(self,ids):
        name='model.language_model.embed_tokens'
        if isinstance(self.target,quant.QuantReference):
            dtype=self.target.dtype
            try:
                self.target.dtype=torch.float32 if self.kind=='fp32_shadow' else torch.bfloat16
                return self.target.embedding(ids)
            finally:
                self.target.dtype=dtype
        return self.lift(self.target.weights[name+'.weight'][ids])

    def norm(self,x,module):
        value=x.float()
        square=self.take(value,self.order(module,value.shape[-1])).square()
        result=value*torch.rsqrt(square.mean(dim=-1,keepdim=True)+original.EPS)
        result*=self.draft.weights[module+'.weight'].float()+0
        return self.round(result)

    def attention(self,q,ck,cv,k,v,visible,name):
        """Rows by heads by 128 operands; keys are permuted before the softmax."""
        t=len(q)
        keys=torch.cat((ck,k)).transpose(0,1).float();values=torch.cat((cv,v)).transpose(0,1).float()
        query=q.reshape(t,8,4,128).transpose(0,1).reshape(8,t*4,128).float()
        rows,width=self.order(name+'/keys',keys.shape[1]),self.order(name+'/width',128)
        keys,values,visible=self.take(self.take(keys,rows,1),width),self.take(values,rows,1),self.take(visible,rows)
        query=self.take(query,width)
        scores=torch.bmm(query,keys.transpose(1,2)).mul_(128**-0.5).reshape(8,t,4,-1)
        scores.masked_fill_(~visible[None,:,None,:],-math.inf)
        probs=scores.flatten(1,2).softmax(-1)
        return self.round(torch.bmm(probs,values).reshape(8,t,4,128).transpose(0,1).reshape(t,4096))

    def selector(self,hidden,logits,receivers,senders):
        pred=self.draft.weights['candidate_selector.predecessor_codebook'][senders].float()
        succ=self.draft.weights['candidate_selector.successor_codebook'][receivers].float()
        order=self.order('candidate_selector/rank',fmt.RANK);weighted=self.take(pred*hidden.float()[:,None,:],order)
        edges=torch.bmm(weighted,self.take(succ,order).transpose(1,2))
        return (edges+logits.float().gather(1,receivers)[:,None,:]).flatten(1)

    # Elementwise operations: no contraction to reorder -------------------------------------
    def convolve(self,x,dynamic,module,stage,*,shift=1,swapped=False):
        kernel=self.draft.weights[module+'.base_kernel'][stage].float()
        state=dynamic.reshape(len(x),2,2,-1)
        coefficients=state[:,stage].float().repeat_interleave(16,dim=-1)+kernel[None,:,:]
        if swapped:
            coefficients=coefficients.flip(1)
        value=x.float()
        other=F.pad(value[:-1],(0,0,1,0)) if shift==1 else F.pad(value[1:],(0,0,0,1))
        return self.round(value*coefficients[:,0]+other*coefficients[:,1])

    def rope(self,x,positions):
        return base.neox(x,base.frequencies(positions,128,500000.))

    # The whole draft -----------------------------------------------------------------------
    def context_layer(self,context,positions,index,report=None):
        a=f'layers.{index}.self_attn.'
        key=self.norm(self.linear(context,a+'k_proj').reshape(-1,8,128),a+'k_norm')
        rotated=self.rope(key,positions);value=self.linear(context,a+'v_proj').reshape(-1,8,128)
        if report is not None:
            report.update({f'layer{index}_context_k_norm':key,f'layer{index}_context_k_rope':rotated,f'layer{index}_context_v':value})
        return rotated,value

    def layer(self,x,ck,cv,view,index,report):
        layer,p=f'layers.{index}.',f'layer{index}_';a=layer+'self_attn.'
        normed=self.norm(x,layer+'input_layernorm');conv=layer+'attention_conv'
        state=self.linear(normed,conv+'.kernel_projection')
        h=self.convolve(normed,state,conv,0);report[p+'attn_pre']=h
        rotated={}
        for name,heads in (('q',32),('k',8)):
            value=self.norm(self.linear(h,a+name+'_proj').reshape(len(h),heads,128),a+name+'_norm')
            rotated[name]=self.rope(value,view.block)
            report[p+name+'_norm'],report[p+name+'_rope']=value.flatten(1),rotated[name].flatten(1)
        v=self.linear(h,a+'v_proj').reshape(len(h),8,128)
        out=self.linear(self.attention(rotated['q'],ck,cv,rotated['k'],v,view.visible(),a+'attention'),a+'o_proj')
        out=self.convolve(out,state,conv,1);report[p+'attn_post']=out
        x=x+out
        normed=self.norm(x,layer+'post_attention_layernorm');conv=layer+'mlp_conv'
        state=self.linear(normed,conv+'.kernel_projection')
        h=self.convolve(normed,state,conv,0);report[p+'mlp_pre']=h
        gate=F.silu(self.linear(h,layer+'mlp.gate_proj'))
        out=self.linear(gate*self.linear(h,layer+'mlp.up_proj'),layer+'mlp.down_proj')
        out=self.convolve(out,state,conv,1);report[p+'mlp_post']=out
        x=x+out;report[p+'residual']=x
        return x

    def forward(self,view,receivers):
        """All reference planes. Selector scores use the sealed candidate axes."""
        context=self.linear(self.lift(view.taps()),'fc');report=dict(context_fc=context)
        context=self.norm(context,'hidden_norm');report['context_norm']=context
        x=self.embedding(view.ids);report['raw_embeddings']=x
        for index in range(5):
            ck,cv=self.context_layer(context,view.context,index,report)
            x=self.layer(x,ck,cv,view,index,report)
        for key,value in report.items():
            if '_context_' in key or key.startswith('context_'):
                report[key]=value[view.sample].flatten(1)
        hidden=self.norm(x[1:],'norm');logits=self.head(hidden)
        selector=self.linear(hidden,'candidate_selector.hidden_projection')
        report.update(block_hidden=hidden,raw_logits=logits,selector_hidden=selector,
                      selector_scores=self.selector(selector,logits,receivers,view.senders(receivers)),
                      candidate_ids=torch.argsort(logits,dim=-1,descending=True,stable=True)[:,:fmt.TOPK].sort(dim=-1).values)
        return report


class View:
    """The frozen inputs, positions and masks of one case."""

    def __init__(self,case):
        self.case=case;end,t=case['context_end'],case['block_rows']
        self.start=max(0,end-fmt.WINDOW+1)
        self.context=torch.arange(self.start,end,dtype=torch.int64,device=DEVICE)
        self.block=torch.arange(end,end+t,dtype=torch.int64,device=DEVICE)
        self.sample=torch.tensor([p-self.start for p in fmt.context_positions(case)],device=DEVICE)
        self.ids=torch.tensor([case['anchor'],*([fmt.MASK]*(t-1))],dtype=torch.long,device=DEVICE)

    def taps(self):
        p=self.context[:,None,None];layers=torch.tensor(fmt.TAPS,dtype=torch.int64,device=DEVICE)[None,:,None]
        f=torch.arange(fmt.HIDDEN,dtype=torch.int64,device=DEVICE)[None,None,:]
        return (((17*p+31*layers+13*f+(p*f)%97)%257-128).float()/128).bfloat16().flatten(1)

    def visible(self,window=None,*,causal=False,masked=True):
        t=len(self.block);limit=fmt.WINDOW if window is None else window
        context=self.block[:,None]-self.context[None,:]<limit
        block=torch.ones((t,t),dtype=torch.bool,device=DEVICE)
        return torch.cat((context if masked else torch.ones_like(context),block.tril() if causal else block),1)

    def senders(self,receivers):
        return torch.cat((torch.full_like(receivers[:1],self.case['anchor']),receivers[:-1]))


def host(x):
    return x.float().cpu().numpy().astype('<f4',copy=False)


class Operands:
    """Hash-checked native rows of one case, loaded once when first needed."""

    def __init__(self,folder,child):
        self.folder,self.rows,self.held=folder,child['rows'],{}

    def array(self,name):
        data=(self.folder/name).read_bytes();row=self.rows[name]
        if hashlib.sha256(data).hexdigest()!=row['sha256'] or len(data)!=4*math.prod(row['shape']):
            raise ValueError('native draft operand changed')
        array=np.frombuffer(data,dtype='<i4' if name.endswith('.i32le') else '<f4').reshape(row['shape'])
        if not np.isfinite(array).all():
            raise ValueError('nonfinite native draft operand')
        return array

    def tensor(self,name):
        if name not in self.held:
            array=self.array(name);value=torch.from_numpy(array.copy()).to(DEVICE)
            if name.endswith('.i32le'):
                value=value.long()
            elif not name.endswith('.raw_logits.f32le'):
                rounded=value.bfloat16()
                if not torch.equal(rounded.float(),value):
                    raise ValueError('native draft operand is not exact BF16')
                value=rounded
            self.held[name]=value
        return self.held[name]


def evaluate(arm,op,operands,view,receivers,replays,**change):
    args=[arm.lift(operands.tensor(name)) if name.endswith('.f32le') else operands.tensor(name) for name in op['inputs']]
    kind,module=op['operation'],op['module']
    heads=lambda x:x.reshape(len(x),-1,128)
    if kind=='embedding':
        return arm.embedding(view.ids)
    if kind=='taps':
        return arm.linear(arm.lift(view.taps()),module)
    if kind=='linear':
        return arm.linear(args[0],module)
    if kind=='head':
        return arm.head(args[0])
    if kind=='norm':
        return arm.norm(args[0],module)
    if kind=='final_norm':
        return arm.norm(args[0][1:],module)
    if kind=='head_norm':
        return arm.norm(heads(args[0]),module).flatten(1)
    if kind=='rope':
        positions=view.context if op['positions']=='context' else view.block
        return arm.rope(heads(args[0]),positions+change.get('shift',0)).flatten(1)
    if kind=='conv':
        return arm.convolve(args[0],args[1],module,op['stage'],**change)
    if kind=='attention':
        q,ck,cv,k,v=map(heads,args)
        if change.pop('values_displaced',False):
            cv=cv.roll(1,0)
        return arm.attention(q,ck,cv,k,v,view.visible(**change),module)
    if kind=='add':
        return args[0]+args[1]
    if kind=='multiply':
        return args[0]*args[1]
    if kind=='silu':
        return F.silu(args[0])
    if kind=='selector':
        chosen=receivers if op['ids']=='reference' else args[2]
        return arm.selector(args[0],args[1],chosen,view.senders(chosen))
    if kind=='layer':
        # One replay yields all nine planes of this layer; the next layer replaces it.
        key=(arm.kind,op['layer'])
        if replays.get(arm.kind,(None,))[0]!=key:
            report={};arm.layer(args[0],heads(args[1]),heads(args[2]),view,op['layer'],report)
            replays[arm.kind]=(key,report)
        return replays[arm.kind][1][op['plane']]
    raise ValueError('unknown exact draft operation')


# Deliberately wrong equations. A native plane nearer to one of these than to the
# frozen equation has a position, mask or order defect rather than rounding error.
ALTERNATIVES={
    'rope':{'one_position_early':dict(shift=-1),'one_position_late':dict(shift=1)},
    'conv':{'following_row':dict(shift=-1),'taps_swapped':dict(swapped=True)},
    'attention':{'window_one_shorter':dict(window=fmt.WINDOW-1),'window_one_longer':dict(window=fmt.WINDOW+1),
                 'window_unmasked':dict(masked=False),'causal_block':dict(causal=True),'values_displaced':dict(values_displaced=True)}}


def same_input(case,operands,arms,receivers,rows):
    view=View(case);results=[];replays={}
    for op in diagnostic.operations(case):
        teacher,fp32,order=(host(evaluate(arm,op,operands,view,receivers,replays)) for arm in arms)
        actual=operands.array(op['output'])
        value=dict(name=op['name'],inputs=[dict(file=name,sha256=rows[name]['sha256']) for name in op['inputs']],
                   native_sha256=rows[op['output']]['sha256'],teacher_sha256=hashlib.sha256(teacher.tobytes()).hexdigest(),
                   signed=metrics.signed(teacher,actual),
                   steps=dict(native_to_teacher=metrics.steps(teacher,actual),native_to_fp32=metrics.steps(fp32,actual),
                              teacher_to_fp32=metrics.steps(fp32,teacher),order_to_teacher=metrics.steps(teacher,order)))
        if op['operation'] in ALTERNATIVES:
            wrong={name:host(evaluate(arms[0],op,operands,view,receivers,{},**change)) for name,change in ALTERNATIVES[op['operation']].items()}
            value['nearest']=metrics.nearest(actual,dict(teacher=teacher,**wrong))
        results.append(value)
    return results


def save(path,report):
    data=canonical(report)
    if len(data)>diagnostic.REPORT_BYTES:
        raise ValueError('draft sensitivity report exceeds its cap')
    temporary=path.with_suffix('.partial');temporary.write_bytes(data);os.replace(temporary,path)


class Steps:
    """Run named steps; keep the report after each one, whatever happened."""

    def __init__(self,path,report):
        self.path,self.report=path,report;self.stopped=False
        report['steps']=[dict(name=name,status='not_run',error='not run',seconds=0.) for name in diagnostic.STEPS]
        save(path,report)

    def run(self,name,action,*,required=False):
        entry,=[step for step in self.report['steps'] if step['name']==name]
        if self.stopped:
            return None
        started=time.monotonic();value=None
        try:
            value=action();entry.update(status='ok',error=None)
        except Exception as error:
            entry.update(status='failed',error=f'{type(error).__name__}: {error}'[:300]);self.stopped=required
        entry['seconds']=time.monotonic()-started
        print(f"{name}: {entry['status']}",flush=True)
        try:
            save(self.path,self.report)
        except ValueError as error:
            # Drop only what this step added; the earlier evidence must survive.
            for part in ('arms','orders','same_input'):
                self.report[part].pop(name.removeprefix('same_input:'),None)
            if name=='native':
                self.report['native_signed']={}
            entry.update(status='failed',error=f'{type(error).__name__}: {error}'[:300]);save(self.path,self.report)
        return value


def run_steps(steps,report,context,draft,target,reference,folder,child,recheck):
    """Every arm and replay. `context.release` returns cached device memory between steps."""
    primary,sealed={},{}
    def reference_rows():
        for name,case in diagnostic.CASES.items():
            matrices=draft.forward(case,target);shapes=fmt.matrix_shapes(case);report['primary'][name]={}
            if set(matrices)!=set(shapes):
                raise ValueError('incomplete primary draft planes')
            for key,value in matrices.items():
                array=value.cpu().numpy().astype('<i4') if key=='candidate_ids' else host(value)
                path=reference/diagnostic.stock(case,key)
                report['primary'][name][key]=hashlib.sha256(array.tobytes()).hexdigest()
                if key=='candidate_ids':
                    sealed[name]=value
                primary[name,key]=array
                if list(array.shape)!=shapes[key] or array.tobytes()!=path.read_bytes():
                    raise ValueError(f'primary does not reproduce the sealed reference bitwise: {name}/{key}')
        if draft.used!=set(draft.weights) or target.used!=set(target.weights):
            raise ValueError('primary did not use every original draft and target operand')
    steps.run('primary',reference_rows,required=True)

    def compare(planes,candidates,name):
        case=diagnostic.CASES[name];keys=[key for key in fmt.matrix_shapes(case) if key!='candidate_ids']
        return dict(candidate_rows_changed=int((candidates!=primary[name,'candidate_ids']).any(1).sum()),
                    planes={key:metrics.distances(primary[name,key],planes(key)).tolist() for key in keys})

    def teacher_arm(label,arm):
        result={}
        for name,case in diagnostic.CASES.items():
            planes=arm.forward(View(case),sealed[name])
            result[name]=compare(lambda key:host(planes[key]),planes['candidate_ids'].cpu().numpy(),name)
            if label=='control' and any(host(planes[key]).tobytes()!=primary[name,key].tobytes() for key in result[name]['planes']):
                raise ValueError('the parametric teacher differs from the reference equations: '+name)
        report['arms'][label]=result
        if arm.kind=='order':
            report['orders'][label]=arm.order_record()

    control=Arm(draft,target,'control');shadow=Arm(draft,target,'fp32_shadow');first=Arm(draft,target,'order',diagnostic.SEEDS[0])
    steps.run('control',lambda:teacher_arm('control',control))
    steps.run('fp32_shadow',lambda:teacher_arm('fp32_shadow',shadow))
    steps.run('fp32_projection',lambda:teacher_arm('fp32_projection',Arm(draft,target,'fp32_projection')))
    for seed in diagnostic.SEEDS:
        steps.run(f'order_{seed}',lambda seed=seed:teacher_arm(f'order_{seed}',Arm(draft,target,'order',seed)))
        context.release()

    def native_arm(arm,label):
        operands=Operands(folder,child);prefix='' if arm=='stock' else arm+'.';result={};signed={}
        for name,case in diagnostic.CASES.items():
            get=lambda key:operands.array(prefix+diagnostic.stock(case,key))
            result[name]=compare(get,get('candidate_ids'),name)
            if arm=='stock':
                signed[name]={key:metrics.signed(primary[name,key],get(key)) for key in result[name]['planes']}
        report['arms'][label]=result
        if arm=='stock':
            report['native_signed']=signed
    for arm,label in diagnostic.NATIVE_REPORTS.items():
        steps.run(label,lambda arm=arm,label=label:native_arm(arm,label))

    for name,case in diagnostic.CASES.items():
        def replay(name=name,case=case):
            report['same_input'][name]=same_input(case,Operands(folder,child),(control,shadow,first),sealed[name],child['rows'])
        steps.run(f'same_input:{name}',replay)
        context.release()
    steps.run('recheck',recheck)


class Cuda:
    @staticmethod
    def release():
        torch.cuda.empty_cache()


def main(plan_file,target_snapshot,draft_snapshot,reference,folder,result_file):
    from scripts.ci import glimmer_native as g
    if (os.name!='nt' or os.environ.get('GITHUB_ACTIONS')!='true' or os.environ.get('GITHUB_EVENT_NAME')!='workflow_dispatch'
            or sys.byteorder!='little'):
        raise RuntimeError('manual Windows draft sensitivity teacher only')
    raw=diagnostic.raw;plan=raw.read_json(plan_file);request=plan['request'];source=plan['source']['revision']
    policy=diagnostic.teacher_policy(plan);child_path=folder/'native.json';child=raw.read_json(child_path)
    plan_sha,child_sha=digest(plan_file),digest(child_path)
    report=dict(schema=diagnostic.REPORT_SCHEMA,accepted=False,source=plan['source'],request=request,plan_sha256=plan_sha,draft=plan['draft'],
                target=plan['model'],native_child_sha256=child_sha,device=None,primary={},arms={},native_signed={},orders={},same_input={})
    steps=Steps(result_file,report);loaded={}

    def load():
        g.require_caller('draft',os.environ,request,source);g.require_checkout('draft',plan,os.environ)
        if plan!=g.plan('draft',request,source) or diagnostic.route('draft',request)!=plan.get(diagnostic.FIELD):
            raise RuntimeError('draft sensitivity teacher plan changed')
        diagnostic.verify_child(plan,child,child['bindings'],plan_sha);loaded['raw']=diagnostic.check_raw(folder,child)
        if (torch.__version__!='2.11.0+cu130' or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()
                or torch.cuda.get_allocator_backend()!='native'):
            raise RuntimeError('draft sensitivity requires pinned PyTorch and one native CUDA device')
        info=torch.cuda.get_device_properties(DEVICE);uuid='GPU-'+str(UUID(bytes=bytes(info.uuid.bytes)))
        if uuid!=policy['cudaDeviceUuid'] or uuid!=os.environ['CUDA_VISIBLE_DEVICES'] or torch.cuda.current_device()!=0:
            raise RuntimeError('wrong owned CUDA teacher identity')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_per_process_memory_fraction(min(1.,policy['childGpuCapBytes']/info.total_memory),DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        if digest(draft_snapshot/'model.safetensors')!=plan['draft']['sha256']['model.safetensors']:
            raise ValueError('teacher original draft source changed')
        cfg,weights,scalars,_=original.target_checkpoint(target_snapshot,plan['model'],None,None)
        drafted=original.draft_checkpoint(draft_snapshot,plan['draft'])
        loaded['target']=(base.Reference(cfg,weights,torch.bfloat16) if request['build']=='bf16' else
                          quant.QuantReference(cfg,weights,torch.bfloat16,request['build'],request['mode'],scalars))
        loaded['draft']=original.OriginalDraft(drafted,request['draft_tier']);loaded['uuid']=uuid
        loaded['bytes']=(original.live_bytes(drafted),original.live_bytes(weights))

    def recheck():
        torch.cuda.synchronize(DEVICE)
        if (digest(draft_snapshot/'model.safetensors')!=plan['draft']['sha256']['model.safetensors'] or digest(child_path)!=child_sha
                or diagnostic.check_raw(folder,child)!=loaded['raw'] or digest(plan_file)!=plan_sha):
            raise ValueError('teacher source or native rows changed during execution')
        report['device']=dict(
            torch=str(torch.__version__),cuda_uuid=loaded['uuid'],cuda_ordinal=torch.cuda.current_device(),
            allocator=torch.cuda.get_allocator_backend(),tf32=torch.backends.cuda.matmul.allow_tf32,
            bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            deterministic=torch.are_deterministic_algorithms_enabled(),draft_loaded_bytes=loaded['bytes'][0],
            target_loaded_bytes=loaded['bytes'][1],peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE))

    steps.run('load',load,required=True)
    if not steps.stopped:
        run_steps(steps,report,Cuda,loaded['draft'],loaded['target'],reference,folder,child,recheck)
    # A failed step is a finished report. The controller refuses it and names the step.
    print(diagnostic.MARKER.decode(),flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        main(*(Path(arg) for arg in sys.argv[1:]))
