"""Metadata and bounded raw arithmetic tests only; no model checkpoints or execution."""
import copy
import hashlib
import io
import zipfile
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.ci import glimmer_native as g, glimmer_nvfp4_draft_parity as p
from scripts.media_campaign_supervisor import canonical

SOURCE='a'*40
FIRST,SECOND=[policy for policy in p.POLICIES if policy not in (p.W8_POLICY,p.ADAPTED_POLICY)]


def request(policy=FIRST):
    pair=p.POLICIES[policy]
    build,tier=('candle_q8','bf16') if pair['mode']==p.W8_MODE else ('nvfp4','nvfp4')
    return dict(selection='glimmer-draft-native',source_sha=SOURCE,backend='candle-cuda',policy=policy,
                build=build,mode=pair['mode'],download_missing=True,layer_residency='resident',offload_policy='resident',
                bf16_reference=p.BF16,base_reference=pair['base_reference'],draft_tier=tier,draft_reference=pair['draft_reference'],
                **{k:pair.get(k) for k in ('adapter_origin','adapter_digest','adapter_reference','adapted_bf16_reference')})


def cache(positions,mode,*,changed=None):
    values=[]
    for layer in range(52):
        packed=mode=='mixed-nvfp4kv' and layer%4==3
        values.append(dict(layer=layer,key_shape=[1,2,positions,128],value_shape=[1,2,positions,16 if packed else 128],
                           key_dtype='u8' if packed else 'bf16',value_dtype='u8' if packed else 'bf16',
                           key_sha256=('b' if changed==layer else 'a')*64,value_sha256='c'*64))
    return values


def scores(token):
    return [4.0 if i==token else float(-i) for i in range(8)]


def row(position,token,*,changed=None):
    values=scores(token)
    top=sorted(range(len(values)),key=lambda i:(-values[i],i))[:2]
    return dict(position=position,sha256=hashlib.sha256(struct.pack('<8f',*values)).hexdigest(),
                batched_argmax=token,ordinary_argmax=token,max_logit=values[top[0]],second_logit=values[top[1]],
                top_ids=top,top_values=[values[i] for i in top],layer_sha256=[('b' if i==changed else 'a')*64 for i in range(52)])


def run(prompt,tokens,*,selected):
    return dict(token_ids=tokens,prompt_token_ids=prompt,finish_reason='stop',done_events=1,prompt_tokens=len(prompt),
                generated_tokens=len(tokens),target_forwards=2 if selected else 3,elapsed_ns=1000,
                proposer='block_draft' if selected else 'none',proposed_tokens=2 if selected else 0,
                accepted_tokens=1 if selected else 0,verify_steps=1 if selected else 0,prefix_hit_tokens=0,
                fallbacks=[],adapter_digest=None,requested_depth=3 if selected else None,effective_depth=3 if selected else None,
                requested_verify='linear',effective_verify='linear',draft_format='dflash2' if selected else None,
                draft_precision='nvfp4-w4a16' if selected else None,demoted_at=None,draft_forwards=1 if selected else 0)


def step(base,history,proposed,committed,accepted,rows,mode,*,selected):
    after=base+1+accepted
    return dict(base=base,history=history,draft_ids=proposed,considered_draft_ids=proposed,committed_ids=committed,
                accepted=accepted,target_before=base,target_after=after,draft_before=base if selected else None,
                draft_after=after if selected else None,rows=rows,cache_before=cache(base,mode),cache_after=cache(after,mode))


def child_fixture(folder,policy):
    req=request(policy); geometry=p.route('draft',req);mode=geometry['mode']
    case,=[c for c in p.raw.cases() if c['name']==geometry['case']]
    prompt=case['input_ids'];n=len(prompt)
    a,b=[1,2,3],[1,2,4]
    initial=dict(row=row(n-1,1),token_id=1,target_after=n,cache=cache(n,mode))
    ordinary_rows=[row(n,2),row(n+1,3)]
    baseline_steps=[step(n,[1],[],[2],0,[ordinary_rows[0]],mode,selected=False),
                    step(n+1,[1,2],[],[3],0,[ordinary_rows[1]],mode,selected=False)]
    block_rows=[row(n,2),row(n+1,4,changed=7),row(n+2,6)]
    serial_rows=[row(n,2),row(n+1,3),row(n+2,5)]
    steps=[step(n,[1],[2,5],[2,4],1,block_rows,mode,selected=True)]
    snapshot=p.verify_cache(cache(n,mode),mode,n)
    control=dict(step=0,snapshot_bytes=snapshot,mirror_bytes=snapshot+1024,cache_before=cache(n,mode),
                 clone_before=cache(n,mode),clone_after_rollback=cache(n,mode),block_cache=cache(n+3,mode,changed=7),
                 serial_cache=cache(n+3,mode),block_rows=block_rows,serial_rows=serial_rows,ordinary_rows=ordinary_rows)
    rows={}
    for arm,values in [('block',[2,4,6]),('serial',[2,3,5]),('ordinary',[2,3])]:
        name=f'parity.{arm}.f32le'; control[arm+'_file']=name
        path=folder/name; path.write_bytes(b''.join(struct.pack('<8f',*scores(token)) for token in values))
        rows[name]=dict(shape=[len(values),8],sha256=digest(path))
    baseline,selected=run(prompt,a,selected=False),run(prompt,b,selected=True)
    replay=dict(selected,elapsed_ns=2000)
    generation=dict(accepted=False,case=geometry['case'],prompt_token_ids=prompt,baseline_token_ids=a,selected_token_ids=b,
                    baseline=baseline,selected=selected,replay=replay,baseline_initial=initial,selected_initial=initial,
                    baseline_steps=baseline_steps,steps=steps,first_difference=dict(generated_index=2,ordinary_id=3,selected_id=4,step=0,row=1),
                    control=control)
    proof=dict(fqn='test',expected_devices=['candle-cuda'])
    model=dict(repo='meta-models/Muse-Glimmer-1.5-30B-NVFP4',revision='a'*40,sha256={'config.json':'d'*64})
    draft_model=dict(revision='b'*40,sha256={'model.safetensors':'e'*64})
    uuid=g.quant_native.POLICIES[f"glimmer-quant-native-gpu{p.POLICIES[policy]['card']}-v1"]['cudaDeviceUuid']
    doc=dict(request=req,source=dict(revision=SOURCE),proof=proof,model=model,
             policy=dict(childFootprintCapBytes=10*p.EXTRA_BYTES,childGpuCapBytes=10*p.EXTRA_BYTES,cudaDeviceUuid=uuid),
             draft=draft_model,adapter=None,**{p.FIELD:geometry})
    runtime=dict(build='nvfp4',mode=mode,repo=model['repo'],revision=model['revision'],config_sha256=model['sha256']['config.json'],
                 device='candle-cuda',local_kv='bf16',global_kv='bf16' if policy==FIRST else 'nvfp4',cuda_ordinal=0,
                 cuda_visibility=uuid,host_required_bytes=10,device_required_bytes=20,activation='mixed',
                 layer_residency='resident',offload_policy='resident',draft_revision=draft_model['revision'],
                 draft_sha256=draft_model['sha256']['model.safetensors'],draft_precision='nvfp4',adapter_digest=None,
                 adapter_origin=None,adapter_base_revision=None,bf16_transfer=None,adapter_transfer_refusal=None,
                 parity_extra_bytes=p.EXTRA_BYTES)
    bindings=dict(base_receipt_sha256='a'*64,draft_reference_receipt_sha256='b'*64)
    child=dict(schema='glimmer-draft-native-child-v1',request=req,source=doc['source'],proof=proof,model=model,plan_sha256='c'*64,
               bindings=bindings,inputs={},rows=rows,runtime=runtime,generation=generation)
    return doc,bindings,child


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ParityMetadata(unittest.TestCase):
    def test_exact_policy_and_release_refusal(self):
        for policy in (FIRST,SECOND):
            req=request(policy); proof,guard,runner=g.exact_request('draft',req,SOURCE)
            expected=p.POLICIES[policy]
            self.assertEqual(g.quant_native.REGISTERED_CUDA_CARDS[guard['cudaDeviceUuid']],expected['card'])
            self.assertEqual(set(runner),{'self-hosted','windows','cuda','real-weights'})
            self.assertEqual(p.route('draft',req),dict(case=expected['case'],mode=expected['mode'],depth=3,max_new_tokens=24))
            for mutation in (dict(mode='mixed-nvfp4kv' if policy==FIRST else 'mixed-bf16kv'),dict(build='int4'),
                             dict(layer_residency='sequential'),dict(draft_tier='bf16'),dict(adapter_origin='nvfp4'),
                             dict(draft_reference=dict(req['draft_reference'],artifact_id=2)),dict(base_reference=p.BF16)):
                with self.assertRaisesRegex(ValueError,'NVFP4 draft parity diagnostic|exact native Glimmer'):
                    g.exact_request('draft',dict(req,**mutation),SOURCE)
            with self.assertRaisesRegex(ValueError,'policy'):
                g.exact_request('draft',dict(req,policy='glimmer-draft-native-nvfp4-parity-gpu2-v1'),SOURCE)
            self.assertEqual(proof['fqn'],'provider::glimmer::tests::glimmer_dflash_native_provider')
            doc=dict(request=req,**{p.FIELD:p.route('draft',req)})
            with self.assertRaisesRegex(ValueError,'cannot qualify'):
                g.verify_child('draft',doc,None,None,None,None,None)
            with self.assertRaisesRegex(ValueError,'cannot qualify'):
                g.verify_directory('draft',None,doc,None,1,1)

    def test_w8a16_original_image_failure_only(self):
        req=request(p.W8_POLICY)
        proof,guard,runner=g.exact_request('draft',req,SOURCE)
        self.assertEqual(proof['fqn'],'provider::glimmer::tests::glimmer_dflash_native_provider')
        self.assertEqual(g.quant_native.REGISTERED_CUDA_CARDS[guard['cudaDeviceUuid']],1)
        self.assertEqual(set(runner),{'self-hosted','windows','cuda','real-weights'})
        geometry=p.route('draft',req)
        self.assertEqual(geometry,dict(case='image',mode='w8a16-bf16kv',depth=3,max_new_tokens=40))
        prior=p.POLICIES[p.W8_POLICY]['prior_failure']
        self.assertEqual((prior['run_id'],prior['artifact_id']),(51380198161,17683676476))
        self.assertEqual((req['base_reference']['run_id'],req['draft_reference']['run_id']),(51310186123,51310185771))
        for mutation in (dict(policy=p.W8_POLICY.replace('gpu1','gpu0')),dict(draft_tier='nvfp4'),
                         dict(build='nvfp4'),dict(mode='w8a8-bf16kv'),dict(adapter_origin='bf16'),
                         dict(offload_policy='sequential'),dict(layer_residency='sequential'),
                         dict(draft_reference=p.BF16),dict(base_reference=p.BF16),
                         dict(bf16_reference=dict(p.BF16,run_attempt=2))):
            with self.assertRaises(ValueError,msg=mutation):
                g.exact_request('draft',dict(req,**mutation),SOURCE)
        doc=dict(request=req,**{p.field(req):geometry})
        self.assertEqual(p.schema(doc),'glimmer-w8a16-draft-parity-diagnostic-v1')
        with self.assertRaisesRegex(ValueError,'cannot qualify'):
            g.verify_child('draft',doc,None,None,None,None,None)
        with self.assertRaisesRegex(ValueError,'cannot qualify'):
            g.verify_directory('draft',None,doc,None,1,1)
        with self.assertRaisesRegex(ValueError,'diagnostic plan'):
            p.verify_child(dict(doc,**{p.FIELD:geometry}),None,None,None)

    def test_w8a16_frozen_both_histories_and_precision(self):
        ordinary,selected=p.W8_HISTORY+[63798],p.W8_HISTORY+[6954]
        # Independent SHA of both first-31 slices of failed run 51380198161's body.stderr.log.
        self.assertEqual(hashlib.sha256(canonical([ordinary,selected])).hexdigest(),
                         '09a5f06a3cd63bb4d1df621efddf419fc169506e2cce9038bd2f338d384c4250')
        p.verify_w8_prefix(ordinary,selected)
        for a,b in ((ordinary,ordinary),(ordinary[:-1],selected),(ordinary,[1]+selected[1:]),
                    (ordinary+[1]*10,selected),(selected,ordinary)):
            with self.assertRaisesRegex(ValueError,'original image histories'):
                p.verify_w8_prefix(a,b)
        prompt=next(case['input_ids'] for case in p.raw.cases() if case['name']=='image')
        generated=selected+[1]*9
        actual=dict(run(prompt,generated,selected=True),finish_reason='length',draft_precision='bf16')
        p.verify_run(actual,prompt,generated,mode=p.W8_MODE,selected=True)
        with self.assertRaises(ValueError):
            p.verify_run(actual,prompt,generated,mode='mixed-bf16kv',selected=True)
        with self.assertRaises(ValueError):
            p.verify_run(dict(actual,draft_precision='nvfp4-w4a16'),prompt,generated,mode=p.W8_MODE,selected=True)
        self.assertEqual(p.verify_cache(cache(202,p.W8_MODE),p.W8_MODE,202),52*2*2*202*128*2)
        with self.assertRaises(ValueError):
            p.verify_cache(cache(203,p.W8_MODE),p.W8_MODE,203)

    def test_adapted_w8a16_exact_pair_and_frozen_selector_boundary(self):
        req=request(p.ADAPTED_POLICY)
        _,guard,_=g.exact_request('draft',req,SOURCE)
        self.assertEqual(g.quant_native.REGISTERED_CUDA_CARDS[guard['cudaDeviceUuid']],0)
        self.assertEqual(p.field(req),p.W8_FIELD)
        self.assertEqual(p.route('draft',req),dict(case='image',mode='w8a16-bf16kv',depth=3,max_new_tokens=91))
        self.assertEqual(p.POLICIES[p.ADAPTED_POLICY]['prior_failure']['run_id'],51380507209)
        for mutation in (dict(policy=p.W8_POLICY),dict(adapter_digest='sha256:'+'0'*64),dict(adapter_origin='int4'),
                         dict(adapted_bf16_reference=p.BF16),dict(adapter_reference=None),dict(draft_reference=p.BF16)):
            with self.assertRaises(ValueError):
                g.exact_request('draft',dict(req,**mutation),SOURCE)
        # Public failed image assertion from run 51380507209, strictly verifier-side.
        history=[328, 19669, 200023, 51212, 544, 26, 8198, 38, 3437, 43, 110144, 1933, 77414, 6954, 43, 97147, 18572, 100585,
                 43, 8198, 5689, 2233, 3437, 64936, 43, 29017, 25256, 38, 11680, 262, 6954, 323, 2245, 14168,
                 5259, 3437, 25328, 756, 103787, 43, 110144, 1933, 134598, 43, 18530, 38, 4242, 24, 10950,
                 24, 23324, 24, 10394, 24, 32134, 24, 52147, 1043, 40119, 310, 11796, 9790, 43, 85091, 446,
                 392, 3416, 2123, 53631, 12209, 14, 537, 392, 63915, 759, 14, 126800, 180574, 5749, 262,
                 63798, 323, 5631, 43, 38554, 446]
        left,right=history+[14926],history+[196506]
        p.verify_w8_prefix(left,right,adapted=True)
        for a,b in ((left,right[:-1]),(right,left),(left,[1]+right[1:]),(left+[1]*5,right)):
            with self.assertRaises(ValueError):
                p.verify_w8_prefix(a,b,adapted=True)
        prompt=next(c['input_ids'] for c in p.raw.cases() if c['name']=='image')
        generated=right+[1]*4
        observed=dict(run(prompt,generated,selected=True),finish_reason='length',draft_precision='bf16',
                      adapter_digest=req['adapter_digest'])
        p.verify_run(observed,prompt,generated,selected=True,mode=p.W8_MODE,adapted=True)
        with self.assertRaises(ValueError):
            p.verify_run(dict(observed,adapter_digest=None),prompt,generated,selected=True,mode=p.W8_MODE,adapted=True)
        with self.assertRaises(ValueError):
            p.verify_run(observed,prompt,generated,selected=True,mode=p.W8_MODE)
        self.assertEqual(p.verify_cache(cache(253,p.W8_MODE),p.W8_MODE,253,adapted=True),13471744)
        with self.assertRaises(ValueError):
            p.verify_cache(cache(254,p.W8_MODE),p.W8_MODE,254,adapted=True)

    def test_adapted_w8_runtime_binds_real_peft_and_transfer(self):
        with tempfile.TemporaryDirectory() as folder:
            doc,_,child=child_fixture(Path(folder),FIRST)
            doc['request']=request(p.ADAPTED_POLICY)
            doc['adapter']=dict(base_revision='c'*40)
            runtime=dict(child['runtime'],build='candle_q8',mode=p.W8_MODE,activation='w8a16',
                         adapter_origin='bf16',adapter_digest=p.ADAPTED_DIGEST,adapter_base_revision='c'*40,
                         bf16_transfer='qualified',draft_precision='bf16')
            p.verify_runtime(doc,runtime)
            for mutation in (dict(adapter_digest=None),dict(adapter_digest='sha256:'+'0'*64),dict(bf16_transfer='refused'),
                             dict(adapter_base_revision='d'*40),dict(adapter_transfer_refusal='foreign')):
                with self.assertRaises(ValueError):
                    p.verify_runtime(doc,dict(runtime,**mutation))

    def test_adapted_w8_compact_child_cap_with_three_rejected_proposals_per_step(self):
        # Worst step inventory with large token IDs, both caches and all predictor hashes.
        mode=p.W8_MODE
        def steps(selected):
            return [step(158+i,[202047]*i,[202046]*3 if selected else [],[202047],0,
                         [row(158+i+x,2) for x in range(4 if selected else 1)],mode,selected=selected)
                    for i in range(1,p.token_limit(mode,True))]
        extent=len(canonical(dict(steps=steps(True),baseline_steps=steps(False))))
        # Reserve at least 1 MiB for prefill, focused control, summary, binding and scalar metadata.
        self.assertLess(extent,7*1024**2)
        self.assertEqual(p.LOGIT_BYTES,9698304)
        self.assertLess(8*1024**2+p.LOGIT_BYTES,p.ARCHIVE_BYTES)

    def test_prior_w8_image_zip_seal_and_stderr(self):
        prior=p.POLICIES[p.W8_POLICY]['prior_failure']
        def arm(values):
            return 'Array ['+', '.join(f'Number({v})' for v in values)+']'
        stderr='\n'.join(['',r"thread 'provider::glimmer::tests::glimmer_dflash_native_provider' (12) panicked at crates\llm\candle-llm\src\provider\glimmer\tests\native.rs:675:9:",
                          'assertion `left == right` failed: image',
                          '  left: '+arm(p.W8_HISTORY+[63798]+[1]*367),
                          ' right: '+arm(p.W8_HISTORY+[6954]+[2]*349),
                          'note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace','']).encode()
        expected='09a5f06a3cd63bb4d1df621efddf419fc169506e2cce9038bd2f338d384c4250'
        self.assertEqual(p.w8_assertion(stderr),expected)
        for before,after in ((b'image',b'video'),(b'63798',b'63799'),(b'Number(328)',b'Number(0)'),
                             (b'Number(262)',b'Number(02)'),(b'Number(1)',b'Number(202048)'),(b' right:',b'  left:')):
            with self.assertRaises(ValueError):
                p.w8_assertion(stderr.replace(before,after,1))
        packet=dict(accepted=False,kind='glimmer-draft-native',outcome='failed',reason='child-exit',
                    detail='child exited with status 101',coordinate=f"{prior['source_sha']}/{prior['run_id']}/1",
                    admission=dict(cudaDeviceUuid=g.quant_native.POLICIES['glimmer-quant-native-gpu1-v1']['cudaDeviceUuid']))
        def verify(mutation):
            record=canonical(dict(packet,**mutation))
            stamp=hashlib.sha256(record).hexdigest()
            files={name:b'' for name in g.BASE_OUTPUTS-{'plan.json','rows/native.json'}}
            files['header.txt' if mutation.get('extra') else 'body.stderr.log']=stderr
            files['unaccepted.json']=record
            files['unaccepted.json.sha256']=b'wrong' if mutation.get('seal') else f'{stamp}  unaccepted.json\r\n'.encode()
            buffer=io.BytesIO()
            with zipfile.ZipFile(buffer,'w') as archive:
                for name,payload in files.items():
                    archive.writestr(name,payload)
            data=buffer.getvalue()
            with mock.patch.multiple(p,W8_ARCHIVE_BYTES=len(data),W8_UNACCEPTED=stamp,W8_STDERR=hashlib.sha256(stderr).hexdigest()):
                bound=dict(prior,artifact_sha256=hashlib.sha256(data).hexdigest())
                with self.assertRaises(ValueError):
                    p.w8_prior(bound,data[:-1])
                with self.assertRaises(ValueError):
                    p.w8_prior(bound,data[::-1])
                return p.w8_prior(bound,data)
        self.assertEqual(verify({})['first31_sha256'],expected)
        for mutation in (dict(seal=True),dict(extra=True),dict(coordinate='wrong'),dict(accepted=True),dict(reason='deadline')):
            with self.assertRaises(ValueError,msg=mutation):
                verify(mutation)

    def test_first_arithmetic_delta_uses_only_real_same_history_rows(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(p.draft,'VOCAB',8):
            _,_,child=child_fixture(Path(folder),FIRST)
            generation=child['generation']
            def result():
                return p.first_arithmetic_difference(generation,generation['first_difference'])
            self.assertEqual(result(),dict(generated_index=2,step=0,row=1,first_changed_layer=7,logits_changed=True))
            rows=generation['steps'][0]['rows']
            rows[1]=row(rows[1]['position'],3)
            self.assertIsNone(result())  # The extra rejected row has no matching committed history.
            rows[0]['layer_sha256'][3]='d'*64
            self.assertEqual(result(),dict(generated_index=1,step=0,row=0,first_changed_layer=3,logits_changed=False))

    def test_actual_first_disagreement_same_snapshot_and_raw_argmax(self):
        for policy in (FIRST,SECOND):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(p.draft,'VOCAB',8):
                output=Path(folder);doc,bindings,child=child_fixture(output,policy)
                def verify(value):
                    (output/'native.json').write_bytes(canonical(value))
                    return p.verify_child(doc,output,bindings,'c'*64)
                report=verify(child)
                self.assertIs(report['accepted'],False)
                self.assertEqual(report['first_difference']['generated_index'],2)
                result=report['comparisons']
                self.assertEqual(result['rows'][1]['first_changed_layer'],7)
                self.assertEqual(result['rows'][1]['serial_vs_ordinary']['max_abs'],0)
                self.assertEqual(result['provisional_cache_changed_layers'],[7])
                self.assertEqual(result['rows'][1]['block']['ordinary_argmax']['id'],4)
                for mutation in ('history','clone','row','digest','mode','raw_argmax','accepted'):
                    changed=copy.deepcopy(child);gen=changed['generation'];control=gen['control']
                    if mutation=='history': gen['steps'][0]['history']=[2]
                    elif mutation=='clone': control['clone_before'][0]['key_sha256']='f'*64
                    elif mutation=='row': gen['first_difference']['row']=0
                    elif mutation=='digest': control['serial_rows'][0]['sha256']='f'*64
                    elif mutation=='mode': control['serial_cache'][3]['key_dtype']='u8' if policy==FIRST else 'bf16'
                    elif mutation=='raw_argmax': control['serial_rows'][0]['ordinary_argmax']=3
                    else: gen['accepted']=True
                    with self.assertRaises(ValueError,msg=mutation): verify(changed)

    def test_raw_tie_margin_and_device_selection(self):
        values=[4.,4.,-1.,-2.,-3.,-4.,-5.,-6.]
        encoded=struct.pack('<8f',*values)
        metadata=dict(row(5,0),sha256=hashlib.sha256(encoded).hexdigest(),batched_argmax=1,ordinary_argmax=0,
                      max_logit=4.,second_logit=4.,top_ids=[0,1],top_values=[4.,4.])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(p.draft,'VOCAB',8):
            path=Path(folder)/'row.f32le';path.write_bytes(encoded)
            p.verify_row(metadata,5)
            _,result=p.row_values(path,[metadata])[0]
            self.assertEqual(result['margin'],0)
            self.assertIs(result['batched_argmax']['maximal'],True)
            self.assertIs(result['batched_argmax']['stable'],False)
            self.assertIs(result['ordinary_argmax']['stable'],True)
            with self.assertRaisesRegex(ValueError,'maximal'):
                p.row_values(path,[dict(metadata,ordinary_argmax=2)])

    def test_runtime_and_fallbacks_refuse_unreviewed_text_in_both_modes(self):
        marker='PRIVATE_RUNTIME_MARKER'
        for policy in (FIRST,SECOND):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(p.draft,'VOCAB',8):
                output=Path(folder); doc,bindings,child=child_fixture(output,policy)
                def verify(value):
                    (output/'native.json').write_bytes(canonical(value))
                    return p.verify_child(doc,output,bindings,'c'*64)
                self.assertEqual(verify(child)['runtime'],child['runtime'])
                for mutation in (dict(text=marker),dict(adapter_origin=marker),dict(adapter_transfer_refusal=marker),
                                 dict(adapter_digest=marker),dict(adapter_base_revision=marker),dict(bf16_transfer=marker),
                                 dict(host_required_bytes=True),dict(cuda_ordinal=False),dict(draft_sha256=marker),
                                 dict(repo=marker)):
                    changed=copy.deepcopy(child)
                    changed['runtime'].update(mutation)
                    with self.assertRaises(ValueError) as failure:
                        verify(changed)
                    self.assertNotIn(marker,str(failure.exception))
                changed=copy.deepcopy(child)
                changed['runtime'].pop('adapter_origin')
                with self.assertRaisesRegex(ValueError,'runtime fields'):
                    verify(changed)
                for arm in ('baseline','selected','replay'):
                    changed=copy.deepcopy(child)
                    changed['generation'][arm]['fallbacks']=[marker]
                    with self.assertRaises(ValueError) as failure:
                        verify(changed)
                    self.assertNotIn(marker,str(failure.exception))

    def test_no_disagreement_still_cannot_qualify_and_publishes_no_logits(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(p.draft,'VOCAB',8):
            output=Path(folder);doc,bindings,child=child_fixture(output,FIRST)
            for name in child['rows']:
                (output/name).unlink()
            child['rows']={}
            gen=child['generation'];baseline=gen['baseline_token_ids']
            gen['selected_token_ids']=baseline
            gen['selected']['token_ids']=baseline
            step0=gen['steps'][0]
            step0['committed_ids']=[2,3]
            step0['rows'][1]=row(step0['base']+1,3)
            gen.update(first_difference=None,control=None,replay=None)
            (output/'native.json').write_bytes(canonical(child))
            report=p.verify_child(doc,output,bindings,'c'*64)
            self.assertIs(report['accepted'],False)
            self.assertIsNone(report['comparisons'])
            self.assertIsNone(report['first_difference'])

    def test_original_failure_coordinates_are_authenticated(self):
        prior=p.POLICIES[FIRST]['prior_failure']
        run,attempt,source,aid=(prior[k] for k in ('run_id','run_attempt','source_sha','artifact_id'))
        actual=dict(id=run,run_attempt=attempt,head_sha=source,event='workflow_dispatch',path=g.CALLER,
                    status='completed',conclusion='failure',head_repository={'full_name':'SceneWorks/inference'})
        meta=dict(id=aid,expired=False,workflow_run=dict(id=run,head_sha=source),
                  name=f'glimmer-draft-native-diagnostic-{source}-{run}-{attempt}',digest='sha256:'+prior['artifact_sha256'])
        with mock.patch.object(g.bf16_art,'api',side_effect=[actual,meta]):
            self.assertEqual(p.check_prior(request()),prior)
        with mock.patch.object(g.bf16_art,'api',side_effect=[actual,dict(meta,digest='sha256:'+'0'*64)]):
            with self.assertRaisesRegex(ValueError,'original failed ordinary producer'):
                p.check_prior(request())
