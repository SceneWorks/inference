"""Guarded pinned-Torch operator controls over the actual short native operands."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
from uuid import UUID

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.ci import glimmer_native as g
from scripts.ci import glimmer_nvfp4_draft_same_input as diagnostic
from scripts.ci import glimmer_nvfp4_draft_body as body
from scripts.ci import glimmer_draft_reference_model as original
from scripts.ci.glimmer_reference_model import DEVICE, frequencies, neox, rms
from scripts.ci.sensenova_loop_assets import digest, write


def exact_operands(folder,child,names):
    values={}
    for name in names:
        shape=diagnostic.inventory()[name];path=folder/name
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=child['rows'][name]['sha256'] or len(data)!=4*math.prod(shape):
            raise ValueError('same-input teacher operand changed')
        array=np.frombuffer(data,dtype='<f4').copy().reshape(shape)
        tensor=torch.from_numpy(array).to(DEVICE).bfloat16()
        if not bool(tensor.isfinite().all()) or not np.array_equal(tensor.float().cpu().numpy(),array):
            raise ValueError('same-input draft operand is not exact BF16')
        values[name]=tensor
    return values


def independent_attention(q,ck,cv,k,v):
    t=diagnostic.T;context=diagnostic.CONTEXT
    key=torch.cat((ck.reshape(context,8,128),k.reshape(t,8,128))).transpose(0,1).float()
    value=torch.cat((cv.reshape(context,8,128),v.reshape(t,8,128))).transpose(0,1).float()
    query=q.reshape(t,8,4,128).transpose(0,1).reshape(8,t*4,128).float()
    visible=torch.cat((torch.arange(context,context+t,device=DEVICE)[:,None]-torch.arange(context,device=DEVICE)[None,:]<body.fmt.WINDOW,
                       torch.ones((t,t),dtype=torch.bool,device=DEVICE)),dim=1)
    scores=torch.bmm(query,key.transpose(1,2)).mul_(128**-0.5).reshape(8,t,4,-1)
    scores.masked_fill_(~visible[None,:,None,:],-math.inf)
    probs=scores.flatten(1,2).softmax(-1)
    return torch.bmm(probs,value).reshape(8,t,4,128).transpose(0,1).reshape(t,4096).bfloat16()


def evaluate(op,values,draft):
    args=[values[name] for name in op['inputs']];x=args[0];module=op['module'];kind=op['operation']
    if kind=='linear':
        return draft.linear(x,module)
    if kind=='norm':
        # The final draft norm drops row zero, while q/k norm applies to each head.
        if module=='norm':
            x=x[1:]
        elif module.endswith(('q_norm','k_norm')):
            x=x.reshape(len(x),-1,128)
        weight=draft.weight(module+'.weight')
        if op['variant']=='source':
            return rms(x,original.EPS,weight).flatten(1)
        xf=x.float();denom=(xf.square().mean(dim=-1,keepdim=True)+original.EPS).sqrt()
        return (xf/denom*weight.float()).bfloat16().flatten(1)
    if kind=='rope':
        x=x.reshape(len(x),-1,128)
        angles=frequencies(torch.arange(diagnostic.CONTEXT,diagnostic.CONTEXT+diagnostic.T,dtype=torch.int64,device=DEVICE),128,500000.)
        return neox(x,angles).flatten(1)
    if kind=='conv':
        state=args[1].reshape(len(x),2,2,body.fmt.HIDDEN//16)
        if op['variant']=='source':
            return draft.convolve(x,state,module,op['stage'])
        base=draft.weight(module+'.base_kernel')[op['stage']].float()
        coeff=state[:,op['stage']].float().repeat_interleave(16,dim=-1)+base[None,:,:]
        previous=F.pad(x[:-1].float(),(0,0,1,0))
        return torch.addcmul(x.float()*coeff[:,0],previous,coeff[:,1]).bfloat16()
    if kind=='attention':
        return independent_attention(*args)
    if kind=='add':
        return x+args[1]
    if kind=='multiply':
        return x*args[1]
    if kind=='silu':
        return F.silu(x)
    raise ValueError('unknown exact draft teacher operation')


def compare(expected,actual,limits):
    a=expected.float().cpu().numpy().astype('<f4',copy=False)
    b=actual.float().cpu().numpy().astype('<f4',copy=False)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('wrong same-input operation output')
    rows=[]
    for left,right in zip(a,b,strict=True):
        changed=int(np.count_nonzero(left.view('<u4')!=right.view('<u4')))
        diffs=[float(x)-float(y) for x,y in zip(left,right,strict=True)]
        ls=[float(x) for x in left];rs=[float(x) for x in right]
        aa,bb=math.fsum(x*x for x in ls),math.fsum(x*x for x in rs)
        max_abs=max(map(abs,diffs))
        rmse=math.sqrt(math.fsum(x*x for x in diffs)/len(ls))
        cos=(0. if changed==0 or aa==bb==0 else 1. if aa==0 or bb==0 else
             max(0.,min(2.,1.-math.fsum(x*y for x,y in zip(ls,rs,strict=True))/math.sqrt(aa*bb))))
        rows.append(dict(changed=changed,max_abs=max_abs,relative_rmse=rmse/max(body.fmt.DENOMINATOR_FLOOR,math.sqrt(aa/len(ls))),
                         peak_relative_abs=max_abs/max(body.fmt.DENOMINATOR_FLOOR,max(map(abs,ls))),cosine_distance=cos))
    summary=body.matrix_summary([{k:r[k] for k in limits} for r in rows],limits)
    return hashlib.sha256(a.tobytes()).hexdigest(),rows,summary


def main(plan_file,draft_snapshot,folder,result_file):
    if os.name!='nt' or os.environ.get('GITHUB_ACTIONS')!='true' or os.environ.get('GITHUB_EVENT_NAME')!='workflow_dispatch' or sys.byteorder!='little':
        raise RuntimeError('manual Windows same-input DFlash teacher only')
    plan=body.raw.read_json(plan_file);request=plan['request'];source=plan['source']['revision'];policy=plan['policy']
    g.require_caller('draft',os.environ,request,source);g.require_checkout('draft',plan,os.environ)
    if plan!=g.plan('draft',request,source) or diagnostic.route('draft',request)!=plan.get(diagnostic.FIELD):
        raise RuntimeError('same-input teacher exact plan changed')
    child_path=folder/'native.json';child=body.raw.read_json(child_path);before=body.check_raw(folder,child)
    diagnostic.verify_child(plan,child,child['bindings'],digest(plan_file))
    child_sha=digest(child_path)
    if (torch.__version__!='2.11.0+cu130' or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_allocator_backend()!='native'):
        raise RuntimeError('same-input draft requires pinned PyTorch and one native CUDA device')
    info=torch.cuda.get_device_properties(DEVICE);uuid='GPU-'+str(UUID(bytes=bytes(info.uuid.bytes)))
    if uuid!=policy['cudaDeviceUuid'] or uuid!=os.environ['CUDA_VISIBLE_DEVICES'] or torch.cuda.current_device()!=0:
        raise RuntimeError('wrong owned CUDA teacher identity')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(min(1.,policy['childGpuCapBytes']/info.total_memory),DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    source_file=draft_snapshot/'model.safetensors';sealed=plan['draft']['sha256']['model.safetensors']
    if digest(source_file)!=sealed:
        raise ValueError('teacher original draft source changed')
    weights=original.draft_checkpoint(draft_snapshot,plan['draft'])
    loaded=original.live_bytes(weights);draft=original.OriginalDraft(weights,'nvfp4')
    operations=[]
    for op in diagnostic.operations():
        names=set(op['inputs'])|{op['output']};values=exact_operands(folder,child,names)
        expected=evaluate(op,values,draft);actual=values[op['output']]
        hash_,rows,summary=compare(expected,actual,body.fmt.limits_for(op['limit']))
        operations.append(dict(name=op['name'],inputs=[dict(file=name,sha256=child['rows'][name]['sha256']) for name in op['inputs']],
                               native_sha256=child['rows'][op['output']]['sha256'],teacher_sha256=hash_,rows=rows,**summary))
        del expected,actual,values
    torch.cuda.synchronize(DEVICE)
    if digest(source_file)!=sealed or digest(child_path)!=child_sha or body.check_raw(folder,child)!=before or digest(plan_file)!=child['plan_sha256']:
        raise ValueError('teacher source or actual native inputs changed during execution')
    device=dict(torch=torch.__version__,cuda_uuid=uuid,cuda_ordinal=torch.cuda.current_device(),allocator=torch.cuda.get_allocator_backend(),
                tf32=torch.backends.cuda.matmul.allow_tf32,bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                deterministic=torch.are_deterministic_algorithms_enabled(),loaded_bytes=loaded,peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE))
    write(result_file,dict(source=plan['source'],plan_sha256=digest(plan_file),draft=plan['draft'],native_child_sha256=child_sha,device=device,operations=operations))
    print('Glimmer NVFP4 DFlash2 same-input teacher completed',flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        main(*(Path(arg) for arg in sys.argv[1:]))
