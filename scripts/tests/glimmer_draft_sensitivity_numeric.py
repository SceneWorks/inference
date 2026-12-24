"""Numeric tests of the draft sensitivity diagnostic, run by test_glimmer_draft_sensitivity.

The metrics need numpy. The teacher tests use tiny random weights on the CPU and are
skipped where PyTorch is absent, which includes ordinary CI. No learned model is read.
"""
import contextlib
import copy
import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import torch
    from scripts.ci import glimmer_draft_sensitivity_model as model
except ImportError:
    torch=None

from scripts.ci import glimmer_draft_sensitivity as diagnostic, glimmer_draft_sensitivity_metrics as m

s=diagnostic
fmt=diagnostic.body.fmt
H,V=64,96


class MetricTests(unittest.TestCase):
    def test_permuted_exact_integer_contractions_are_unchanged_and_repeatable(self):
        rng=np.random.default_rng(1);x=rng.integers(-9,9,(5,64)).astype('<f4');w=rng.integers(-9,9,(7,64)).astype('<f4')
        for seed in s.SEEDS:
            order=m.order(seed,'layers.0.mlp.gate_proj',64)
            self.assertEqual(sorted(order.tolist()),list(range(64)));self.assertNotEqual(order.tolist(),list(range(64)))
            np.testing.assert_array_equal(order,m.order(seed,'layers.0.mlp.gate_proj',64))
            np.testing.assert_array_equal(x[:,order]@w[:,order].T,x@w.T)
            np.testing.assert_array_equal(np.square(x[:,order]).sum(1),np.square(x).sum(1))
        distinct={m.order(seed,name,64).tobytes() for seed in s.SEEDS for name in ('a','b')}
        self.assertEqual(len(distinct),16)
        # Frozen so that a numpy release cannot silently change the reported orders.
        self.assertEqual(m.order(1,'frozen',8).tolist(),[3,4,6,2,5,1,7,0])
        for bad in ((1.,'a',8),(1,'a',0),(1,None,8)):
            with self.assertRaises(ValueError):m.order(*bad)

    def test_distances_equal_the_fixed_comparator(self):
        fmt=s.body.fmt;self.assertEqual(m.DENOMINATOR_FLOOR,fmt.DENOMINATOR_FLOOR)
        rng=np.random.default_rng(2);a=rng.normal(size=(4,256)).astype('<f4');b=(a*(1+1e-3*rng.normal(size=a.shape))).astype('<f4')
        a[3]=0;b[3]=0;b[2]=a[2]
        with tempfile.TemporaryDirectory() as d:
            left,right=Path(d)/'a',Path(d)/'b';left.write_bytes(a.tobytes());right.write_bytes(b.tobytes())
            expected=s.body.row_measurements(left,right,[4,256],'selector_hidden')
        for row,value in zip(m.distances(a,b),expected,strict=True):
            for x,key in zip(row,m.METRICS,strict=True):
                self.assertAlmostEqual(x,value[key],delta=1e-12)

    def test_signed_summary_separates_rounding_bias_swapped_rows_and_a_bad_channel(self):
        rng=np.random.default_rng(3);a=rng.normal(size=(16,512));noise=rng.normal(size=a.shape)*.002
        plain=m.signed(a,a+noise)
        self.assertLess(abs(plain['mean_error_t']),4);self.assertLess(abs(plain['sign_balance']),.05);self.assertEqual(plain['displaced_rows'],0)
        biased=m.signed(a,a+noise+.001)
        self.assertGreater(biased['mean_error_t'],20);self.assertGreater(biased['sign_balance'],.2)
        scaled=m.signed(a,(a+noise)*1.01)
        self.assertAlmostEqual(scaled['magnitude_ratio'],1.01,places=3);self.assertGreater(scaled['magnitude_balance'],.5)
        swapped=a+noise;swapped[[2,9]]=swapped[[9,2]];value=m.signed(a,swapped)
        self.assertEqual(value['first_displaced_rows'],[[2,9],[9,2]])
        one=a+noise;one[:,77]+=.1;self.assertEqual(m.signed(a,one)['worst_channel']['index'],77)
        same=m.signed(a,a);self.assertEqual((same['changed'],same['rms_error_steps'],same['worst']['cosine_distance']),(0,0.,0.))
        self.assertEqual(len(m.signed(np.ones((40,3)),np.ones((40,3)))['row_band_relative_rmse']),16)

    def test_rounding_among_repeated_rows_is_not_displacement(self):
        rng=np.random.default_rng(5);row=rng.normal(size=256);a=np.tile(row,(16,1))+1e-6*rng.normal(size=(16,256))
        a[0]=rng.normal(size=256)
        value=m.signed(a,a+rng.normal(size=a.shape)*.002)
        self.assertEqual(value['displaced_rows'],0);self.assertGreater(value['ambiguous_rows'],0)
        # Below one BF16 rounding even an exact exchange stays ambiguous; a distinct row does not.
        swapped=a.copy();swapped[[2,9]]=a[[9,2]];value=m.signed(a,swapped)
        self.assertEqual((value['displaced_rows'],value['ambiguous_rows']),(0,2))
        swapped=a.copy();swapped[[0,9]]=a[[9,0]];value=m.signed(a,swapped)
        self.assertEqual((value['displaced_rows'],value['ambiguous_rows']),(2,0))

    def test_sign_of_zero_is_counted_apart_from_changes(self):
        a=np.array([[0.,1.,-0.,2.]],'<f4');b=np.array([[-0.,1.,0.,2.]],'<f4');value=m.signed(a,b)
        self.assertEqual((value['changed'],value['sign_of_zero']),(0,2));s.verify_signed(value,[1,4],False)
        with self.assertRaises(ValueError):s.verify_signed(value,[1,4],True)
        b[0,1]=3;value=m.signed(a,b);self.assertEqual((value['changed'],value['sign_of_zero']),(1,2));s.verify_signed(value,[1,4],False)

    def test_wrong_attention_mask_is_nearer_to_that_mask(self):
        rng=np.random.default_rng(4);scores,values=rng.normal(size=(6,20)),rng.normal(size=(20,8))
        def attend(mask):
            p=np.exp(np.where(mask,scores,-np.inf));return p/p.sum(1,keepdims=True)@values
        full=np.ones((6,20),bool);short=full.copy();short[3:,0]=False
        noise=rng.normal(size=(6,8))*1e-4;choices=dict(teacher=attend(short),window_unmasked=attend(full))
        self.assertEqual(m.nearest(attend(short)+noise,choices)['nearest'],'teacher')
        self.assertEqual(m.nearest(attend(full)+noise,choices)['nearest'],'window_unmasked')
        rows=m.signed(attend(short),attend(full))['row_relative_rmse']
        self.assertEqual(max(rows[:3]),0);self.assertGreater(min(rows[3:]),0)
        # Equal equations tie to the frozen one.
        self.assertEqual(m.nearest(values,dict(teacher=values,other=values))['nearest'],'teacher')

    def test_nonfinite_and_mismatched_planes_are_refused(self):
        a=np.ones((2,4))
        for bad in (np.full((2,4),np.nan),np.full((2,4),np.inf),np.ones((2,3)),np.ones(4)):
            for function in (m.distances,m.signed,m.steps):
                with self.subTest(function=function.__name__),self.assertRaises(ValueError):function(a,bad)


def shapes():
    result={'fc':(H,5*H),'candidate_selector.hidden_projection':(fmt.RANK,H)}
    for i in range(5):
        p=f'layers.{i}.'
        result.update({p+'self_attn.q_proj':(4096,H),p+'self_attn.k_proj':(1024,H),p+'self_attn.v_proj':(1024,H),
                       p+'self_attn.o_proj':(H,4096),p+'mlp.gate_proj':(3*H,H),p+'mlp.up_proj':(3*H,H),p+'mlp.down_proj':(H,3*H)})
        result.update({p+c+'.kernel_projection':(H//4,H) for c in ('attention_conv','mlp_conv')})
    return result


def drafted(tier,generator):
    weights={};logical={}
    normal=lambda shape,scale:(torch.randn(shape,generator=generator)*scale).bfloat16()
    for name,(n,k) in shapes().items():
        logical[name+'.weight']=['BF16',[n,k]]
        if tier=='nvfp4' and not name.endswith(('kernel_projection','hidden_projection')):
            weights[name+'.weight']=torch.randint(0,256,(n,k//2),dtype=torch.uint8,generator=generator)
            weights[name+'.weight_scale']=torch.randint(40,56,(n,k//16),dtype=torch.uint8,generator=generator)
            weights[name+'.weight_scale_2']=torch.tensor(1./math.sqrt(k))
        else:
            weights[name+'.weight']=normal((n,k),1/math.sqrt(k))
    ones=lambda n:(1+.1*torch.randn(n,generator=generator)).bfloat16()
    weights.update({'hidden_norm.weight':ones(H),'norm.weight':ones(H)})
    for side in ('predecessor','successor'):
        weights[f'candidate_selector.{side}_codebook']=normal((V,fmt.RANK),.1)
    for i in range(5):
        p=f'layers.{i}.'
        weights.update({p+k+'.weight':ones(H) for k in ('input_layernorm','post_attention_layernorm')})
        weights.update({p+f'self_attn.{k}_norm.weight':ones(128) for k in 'qk'})
        weights.update({p+c+'.base_kernel':normal((2,2,H),.5) for c in ('attention_conv','mlp_conv')})
    draft=model.original.OriginalDraft.__new__(model.original.OriginalDraft)
    draft.weights,draft.tier,draft.used,draft.logical=weights,tier,set(),logical
    target={'model.language_model.embed_tokens.weight':normal((V,H),1),'lm_head.weight':normal((V,H),.2)}
    if tier=='bf16':
        return draft,model.base.Reference(dict(text_config={},vision_config={}),target,torch.bfloat16)
    packed={};scalars={}
    for name in ('model.language_model.embed_tokens','lm_head'):
        packed[name+'.weight']=torch.randint(0,256,(V,H//2),dtype=torch.uint8,generator=generator)
        packed[name+'.weight_scale']=torch.randint(40,56,(V,H//16),dtype=torch.uint8,generator=generator)
        scalars[name+'.weight_scale_2']=.25
    reference=model.quant.QuantReference.__new__(model.quant.QuantReference)
    model.base.Reference.__init__(reference,dict(text_config={},vision_config={}),packed,torch.bfloat16)
    reference.build,reference.mode,reference.scalars='nvfp4','mixed-nvfp4kv',scalars
    reference.formats={name:dict(quant_algo='W4A16_NVFP4') for name in ('lm_head','model.language_model.embed_tokens')}
    reference.dense={name+'.weight':['BF16',[V,H]] for name in reference.formats}
    # The real global scales are weights as well; keep the primary's completeness check.
    packed.update({name:torch.tensor([value]) for name,value in scalars.items()})
    return draft,reference


@contextlib.contextmanager
def tiny():
    cpu=torch.device('cpu')
    with contextlib.ExitStack() as stack:
        for module in (model,model.base,model.quant,model.original):
            stack.enter_context(mock.patch.object(module,'DEVICE',cpu))
        for name,value in dict(HIDDEN=H,VOCAB=V,MASK=5).items():
            stack.enter_context(mock.patch.object(fmt,name,value))
        for anchor,case in enumerate(fmt.CASES):
            stack.enter_context(mock.patch.dict(case,anchor=anchor+7))
        stack.enter_context(torch.inference_mode())
        yield


class Held(model.Operands if torch else object):
    """Rows held in memory while the synthetic native draft is being built."""

    def __init__(self,values):
        self.values,self.held=values,{}

    def array(self,name):
        return self.values[name]


def native_rows(draft,target,sealed,*,defect=None):
    """A synthetic native draft: the same equations summed in another order."""
    arm=model.Arm(draft,target,'order',99);result={}
    for name,case in diagnostic.CASES.items():
        view=model.View(case);values={};held=Held(values)
        for op in diagnostic.operations(case):
            if op['operation']=='layer':
                continue
            if op['name'].endswith('_attn_norm'):
                layer=int(op['name'][5]);previous='raw_embeddings' if layer==0 else f'layer{layer-1}_residual'
                values[op['inputs'][0]]=values[diagnostic.stock(case,previous)]
            if op['name']=='actual_selector_scores':
                logits=torch.from_numpy(values[diagnostic.stock(case,'raw_logits')])
                ids=torch.argsort(logits,dim=-1,descending=True,stable=True)[:,:fmt.TOPK].sort(dim=-1).values
                values[diagnostic.stock(case,'candidate_ids')]=ids.numpy().astype('<i4')
            change=defect[1] if defect and op['name']==defect[0] else {}
            values[op['output']]=model.host(model.evaluate(arm,op,held,view,sealed[name],{},**change)).copy()
            values.update(aliases(case,op['output'],values[op['output']]))
        result.update(values)
    return result


def aliases(case,output,array):
    """The ordinary planes that repeat a captured operand."""
    prefix=case['name']+'.same_'
    if not output.startswith(prefix):
        return {}
    key=output.removeprefix(prefix).removesuffix('.f32le')
    if key.startswith('context_') or '_context_' in key:
        sampled=key.replace('v_proj','v')
        if sampled.endswith('k_proj'):
            return {}
        n=len(array);return {diagnostic.stock(case,sampled):array[[0,(n-1)//2,n-1]]}
    layer,_,part=key.partition('_attn_')
    return {diagnostic.stock(case,f'{layer}_{part}'):array} if part in ('q_norm','q_rope','k_norm','k_rope') else {}


def scenario(folder,tier,**options):
    generator=torch.Generator().manual_seed(7);draft,target=drafted(tier,generator)
    reference,rows=folder/'reference',folder/'rows';reference.mkdir();rows.mkdir();sealed={}
    for name,case in diagnostic.CASES.items():
        planes=draft.forward(case,target);sealed[name]=planes['candidate_ids']
        for key,value in planes.items():
            array=value.numpy().astype('<i4') if key=='candidate_ids' else model.host(value)
            (reference/diagnostic.stock(case,key)).write_bytes(array.tobytes())
    child={};native=native_rows(draft,target,sealed,**options)
    for name,shape in diagnostic.inventory().items():
        source=name.removeprefix('workspace.').removeprefix('restored.')
        data=b'{}' if name.endswith('.json') else native[source].tobytes()
        if not name.endswith('.json') and list(native[source].shape)!=shape:
            raise AssertionError((name,native[source].shape,shape))
        (rows/name).write_bytes(data);child[name]=dict(shape=shape,sha256=hashlib.sha256(data).hexdigest())
    child=dict(rows=child,plan_sha256='c'*64);(rows/'native.json').write_text('{}')
    document=dict(source='s',request='r',draft=dict(live_tensor_bytes=64),model='m',policy=dict(
        cudaDeviceUuid='GPU-0',childGpuCapBytes=2**36,childFootprintCapBytes=2**36,deadlineSeconds=7200))
    report=dict(schema=diagnostic.REPORT_SCHEMA,accepted=False,source='s',request='r',plan_sha256='c'*64,draft=document['draft'],target='m',
                native_child_sha256='d'*64,device=None,primary={},arms={},native_signed={},orders={},same_input={})
    return draft,target,reference,rows,child,document,report


def run(folder,parts,uuid='GPU-0'):
    draft,target,reference,rows,child,_,report=parts
    def device():
        report['device']=dict(torch='2.11.0+cu130',cuda_uuid=uuid,cuda_ordinal=0,allocator='native',tf32=False,
                              bf16_reduced_precision_reduction=False,deterministic=True,draft_loaded_bytes=64,target_loaded_bytes=64,
                              peak_allocated_bytes=256,peak_reserved_bytes=256)
    steps=diagnostic.Steps(folder/'teacher.json',report)
    model.drive(steps,report,mock.Mock(),dict(draft=draft,target=target),lambda:None,reference,rows,child,device)
    return diagnostic.read_report(folder/'teacher.json')


@contextlib.contextmanager
def recorded():
    """Capture the operands every contraction actually receives."""
    calls=dict(linear=[],bmm=[],rsqrt=[])
    linear,bmm,rsqrt=model.F.linear,torch.bmm,torch.rsqrt
    def keep(name,function):
        def call(*args):
            calls[name].append([x.clone() for x in args]);return function(*args)
        return call
    with mock.patch.object(model.F,'linear',keep('linear',linear)),mock.patch.object(torch,'bmm',keep('bmm',bmm)), \
            mock.patch.object(torch,'rsqrt',keep('rsqrt',rsqrt)):
        yield calls


@unittest.skipUnless(torch,'PyTorch is not installed')
class OrderTests(unittest.TestCase):
    """Each contraction receives permuted operands, not merely a recorded order."""

    def run_both(self,tier,call):
        draft,target=drafted(tier,torch.Generator().manual_seed(11));found=[]
        for arm in (model.Arm(draft,target,'control'),model.Arm(draft,target,'order',2)):
            with recorded() as calls:
                call(arm)
            found.append(calls)
        return found

    def same(self,left,right):
        self.assertTrue(torch.equal(left,right))

    def order(self,name,size):
        order=torch.from_numpy(m.order(2,name,size));self.assertFalse(torch.equal(order,torch.arange(size)));return order

    def test_every_projection_and_head_operand_is_permuted(self):
        generator=torch.Generator().manual_seed(3)
        with tiny():
            for tier in ('bf16','nvfp4'):
                for name,(_,width) in {**shapes(),'lm_head':(V,H)}.items():
                    x=torch.randn((3,width),generator=generator).bfloat16()
                    plain,moved=self.run_both(tier,lambda arm:arm.head(x) if name=='lm_head' else arm.linear(x,name))
                    order=self.order(name,width);self.assertEqual(len(plain['linear']),len(moved['linear']))
                    self.assertTrue(moved['linear'])
                    for (a,w),(b,v) in zip(plain['linear'],moved['linear'],strict=True):
                        with self.subTest(tier=tier,name=name):
                            self.same(b,a[:,order]);self.same(v,w[:,order])

    def test_norm_reduction_is_permuted(self):
        x=(torch.randn((64,H),generator=torch.Generator().manual_seed(4))*10**torch.linspace(-3,3,H)).bfloat16()
        with tiny():
            plain,moved=self.run_both('bf16',lambda arm:arm.norm(x,'norm'))
            expected=x.float()[:,self.order('norm',H)].square().mean(-1,keepdim=True)+model.original.EPS
            self.same(moved['rsqrt'][0][0],expected);self.assertFalse(torch.equal(plain['rsqrt'][0][0],expected))

    def test_attention_keys_values_mask_and_width_are_permuted(self):
        g_=torch.Generator().manual_seed(5);make=lambda *shape:torch.randn(shape,generator=g_).bfloat16()
        q,ck,cv,k,v=make(4,32,128),make(9,8,128),make(9,8,128),make(4,8,128),make(4,8,128)
        visible=torch.ones((4,13),dtype=torch.bool);visible[1:,0]=False;visible[2:,5]=False
        with tiny():
            plain,moved=self.run_both('bf16',lambda arm:arm.attention(q,ck,cv,k,v,visible,'a'))
            rows,width=self.order('a/keys',13),self.order('a/width',128)
            (pq,pk),(pp,pv)=plain['bmm'];(mq,mk),(mp,mv)=moved['bmm']
            self.same(mq,pq[:,:,width]);self.same(mk,pk[:,:,rows][:,width]);self.same(mv,pv[:,rows])
            self.same(mp==0,pp[:,:,rows]==0);self.assertTrue(bool((pp==0).any()))

    def test_selector_rank_is_permuted(self):
        g_=torch.Generator().manual_seed(6);hidden,logits=torch.randn((3,fmt.RANK),generator=g_).bfloat16(),torch.randn((3,V),generator=g_)
        ids=torch.arange(48).reshape(3,16)
        with tiny():
            plain,moved=self.run_both('bf16',lambda arm:arm.selector(hidden,logits,ids,ids+1));order=self.order('candidate_selector/rank',fmt.RANK)
            self.same(moved['bmm'][0][0],plain['bmm'][0][0][:,:,order]);self.same(moved['bmm'][0][1],plain['bmm'][0][1][:,order])


@unittest.skipUnless(torch,'PyTorch is not installed')
class TeacherTests(unittest.TestCase):
    def test_wrong_equation_names_match_the_controller(self):
        self.assertEqual({k:list(v) for k,v in model.ALTERNATIVES.items()},diagnostic.WRONG_EQUATIONS)

    def test_synthetic_run_reaches_a_sealed_replayable_result(self):
        """Only the process guard, the source rechecks and the exact paths are replaced."""
        from scripts.ci import glimmer_native as g
        from scripts.tests import test_glimmer_draft_sensitivity as fixtures
        for tier in ('bf16','nvfp4'):
            with self.subTest(tier=tier),tempfile.TemporaryDirectory() as d,tiny():
                root=Path(d);draft,target,reference,rows,made,_,_=scenario(root,tier)
                (root/'fixture').mkdir();doc,bindings,child=fixtures.child_fixture(root/'fixture')
                doc['staged_model']={};doc['draft']['live_tensor_bytes']=64
                if tier=='bf16':
                    doc['request']=fixtures.request('glimmer-draft-native-bf16-sensitivity-gpu1-v1');doc[s.FIELD]=s.route('draft',doc['request'])
                    child['request']=doc['request']
                child['rows']=made['rows']
                out,work=root/'out',root/'glimmer-draft-native-work-1-1';out.mkdir();work.mkdir();rows=rows.rename(work/'rows')
                for name in g.BASE_OUTPUTS-{'rows/native.json'}:(out/name).write_text('')
                (out/'plan.json').write_bytes(s.canonical(doc));child['plan_sha256']=s.digest(out/'plan.json')
                (rows/'native.json').unlink();s.write(rows/'native.json',child)
                python=root/'glimmer-draft-teacher-1-1/Scripts/python.exe';python.parent.mkdir(parents=True);python.write_text('')
                def guarded(argv,backend,policy,folder,env,*,label):
                    plan=s.raw.read_json(out/'plan.json');report=dict(schema=s.REPORT_SCHEMA,accepted=False,source=plan['source'],request=plan['request'],
                        plan_sha256=child['plan_sha256'],draft=plan['draft'],target=plan['model'],native_child_sha256=s.digest(rows/'native.json'),
                        device=None,primary={},arms={},native_signed={},orders={},same_input={})
                    with (work/'teacher.stdout.log').open('w') as stream,contextlib.redirect_stdout(stream):
                        run(work,(draft,target,reference,rows,child,None,report),uuid=plan['policy']['cudaDeviceUuid'])
                    return dict(process={},device_claim={})
                rest=dict.fromkeys(('compiled','executable_sha256','toolchain','build_preparation','discovery','discovery_argv','supervision',
                                    'body_argv','execution','input_assessment'),'x')
                roots=dict(draft_reference=reference)
                with mock.patch.multiple(s,guarded=guarded,validate_teacher_command=mock.DEFAULT), \
                        mock.patch.multiple(g,reference_binding=mock.Mock(return_value=bindings),verify_source_bytes=mock.DEFAULT,verify_loaded=mock.DEFAULT,
                                            replay_execution=mock.Mock(return_value=(None,)*4)), \
                        mock.patch.multiple(g.quant_native,verify_supervision=mock.DEFAULT,verify_identity=mock.DEFAULT),mock.patch.object(g,'verify_pair'):
                    s.seal(out,work,rows,doc,roots,1,1,bindings=bindings,plan_sha=child['plan_sha256'],paths=dict(model='m',draft='d'),diagnostics={},**rest)
                    sealed=s.replay(out,doc,roots,1,1)
                self.assertIs(sealed['accepted'],False)
                self.assertEqual(sealed['result']['signed']['same_input']['nearer_to_a_wrong_equation'],[])
                self.assertEqual(sealed['result']['signed']['same_input']['displaced_rows'],[])
                self.assertEqual(sealed['result']['workspace']['explanation'],
                                 'inconclusive_stock_not_reproduced' if tier=='bf16' else 'not_tested_for_this_draft')

    def test_full_report_for_both_drafts(self):
        for tier in ('bf16','nvfp4'):
            with self.subTest(tier=tier),tempfile.TemporaryDirectory() as d,tiny():
                folder=Path(d);parts=scenario(folder,tier);report=run(folder,parts)
                _,_,reference,_,child,document,_=parts
                self.assertIsNone(diagnostic.failed_step(report),report['steps'])
                diagnostic.verify_report(document,child,report,reference,'d'*64)
                order=report['arms']['order_1']['window']['planes']
                self.assertGreater(max(map(max,order['block_hidden'])),0)
                self.assertGreater(max(map(max,report['arms']['fp32_shadow']['window']['planes']['context_fc'])),0)
                for results in report['same_input'].values():
                    for value in results:
                        self.assertEqual(value['signed']['displaced_rows'],0,value['name'])
                        self.assertEqual(value.get('nearest',dict(nearest='teacher'))['nearest'],'teacher',value['name'])
                        self.assertLess(abs(value['signed']['mean_error_over_rms']),.01,value['name'])
                self.assertEqual(len(diagnostic.table(report)),3*len(diagnostic.body.component_order(fmt.CASES[0])))
                bad=copy.deepcopy(report);bad['primary']['short']['block_hidden']='e'*64
                with self.assertRaisesRegex(ValueError,'sealed draft reference'):
                    diagnostic.verify_report(document,child,bad,reference,'d'*64)

    def test_native_position_mask_and_order_defects_are_named(self):
        for op,change,expected in (('layer3_attention',dict(window=fmt.WINDOW-1),'window_one_shorter'),
                                   ('layer2_attention',dict(causal=True),'causal_block'),
                                   ('layer1_q_rope',dict(shift=1),'one_position_late'),
                                   ('layer4_mlp_post',dict(swapped=True),'taps_swapped')):
            with self.subTest(op=op),tempfile.TemporaryDirectory() as d,tiny():
                folder=Path(d);parts=scenario(folder,'bf16',defect=(op,change));report=run(folder,parts)
                self.assertIsNone(diagnostic.failed_step(report),report['steps'])
                found={v['name']:v['nearest']['nearest'] for v in report['same_input']['window'] if 'nearest' in v}
                self.assertEqual({k:v for k,v in found.items() if v!='teacher'},{op:expected})

    def test_wrong_primary_stops_and_a_failed_arm_is_named_but_kept(self):
        with tempfile.TemporaryDirectory() as d,tiny():
            folder=Path(d);parts=scenario(folder,'bf16');_,_,reference,_,child,document,_=parts
            file=reference/diagnostic.stock(diagnostic.CASES['budget'],'layer2_residual');data=file.read_bytes()
            file.write_bytes(bytes(4)+data[4:])
            report=run(folder,parts);self.assertEqual(diagnostic.failed_step(report),'primary')
            self.assertIn('bitwise: budget/layer2_residual',report['steps'][1]['error'])
            self.assertEqual({s['status'] for s in report['steps'][2:]},{'not_run'})
            file.write_bytes(data);parts[-1].update(primary={})
            forward=model.Arm.forward
            def broken(arm,*args):
                if arm.seed==3:
                    raise RuntimeError('out of memory')
                return forward(arm,*args)
            with mock.patch.object(model.Arm,'forward',broken):
                report=run(folder,parts)
            self.assertEqual([s['name'] for s in report['steps'] if s['status']!='ok'],['order_3'])
            self.assertIn('order_4',report['arms']);self.assertEqual(set(report['same_input']),set(diagnostic.CASES))
            with self.assertRaisesRegex(diagnostic.FailedStep,'order_3'):
                diagnostic.verify_report(document,child,report,reference,'d'*64)

    def test_changed_or_nonfinite_native_rows_are_refused(self):
        with tempfile.TemporaryDirectory() as d,tiny():
            folder=Path(d);*_,rows,child,_,_=scenario(folder,'bf16')
            name=diagnostic.stock(diagnostic.CASES['short'],'block_hidden');data=bytearray((rows/name).read_bytes())
            data[:4]=np.array([np.nan],'<f4').tobytes();(rows/name).write_bytes(data)
            with self.assertRaisesRegex(ValueError,'changed'):
                model.Operands(rows,child).array(name)
            child['rows'][name]['sha256']=hashlib.sha256(data).hexdigest()
            with self.assertRaisesRegex(ValueError,'nonfinite'):
                model.Operands(rows,child).array(name)


if __name__=='__main__':
    unittest.main()
