"""Metadata, metric and refusal tests of the draft sensitivity diagnostic; no model."""
import contextlib
import copy
import hashlib
import importlib.util
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from unittest import mock

from scripts.ci import glimmer_draft_sensitivity as s
from scripts.ci import glimmer_native as g
from scripts.ci.sensenova_loop_assets import digest
from scripts.media_campaign_supervisor import SupervisionError
from scripts.tests import test_glimmer_nvfp4_draft_parity as fixtures

NVFP4='glimmer-draft-native-nvfp4-sensitivity-gpu1-v1'


def request(policy=NVFP4):
    tier,_=s.POLICIES[policy];pair=s.DRAFTS[tier]
    return dict(fixtures.request(s.body.ORIGINAL_POLICY),policy=policy,draft_tier=tier,**pair)


def child_fixture(folder):
    doc,bindings,child=fixtures.child_fixture(folder,s.body.ORIGINAL_POLICY)
    doc['request']=request();doc.pop(s.parity.FIELD);doc[s.FIELD]=s.route('draft',doc['request'])
    doc['policy']=g.quant_native.POLICIES['glimmer-quant-native-gpu1-v1']
    doc['draft']['live_tensor_bytes']=1024;child['request']=doc['request'];child['inputs']={}
    child['generation']=dict(accepted=False,cases=s.CASE_NAMES,layers=s.LAYERS,native_arms=s.NATIVE_ARMS,
                             handle=dict(version=120900,math=16,stream='own',proof_pool=False,config=None,tf32_override=None,
                                         workspace_bytes=32<<20,restored=True))
    child['runtime'].pop('parity_extra_bytes');child['runtime']['sensitivity_extra_bytes']=s.EXTRA_BYTES
    child['rows']={name:dict(shape=shape,sha256='a'*64) for name,shape in s.inventory().items()}
    return doc,bindings,child


def signed(shape):
    """Equal values whose bytes differ only in the sign of one zero."""
    band='row_relative_rmse' if shape[0]<=16 else 'row_band_relative_rmse'
    return dict(rows=shape[0],columns=shape[1],changed=0,sign_of_zero=1,mean_error=0.,mean_error_over_rms=0.,mean_error_t=0.,sign_balance=0.,
                magnitude_balance=0.,magnitude_ratio=1.,gain=1.,rms_error_steps=0.,worst=dict.fromkeys(s.METRICS,0.),
                worst_row=dict(index=0,relative_rmse=0.,mean_error_over_rms=0.),
                worst_channel=dict(index=0,rms_error_over_rms=0.,mean_error_over_rms=0.),
                displaced_rows=0,first_displaced_rows=[],ambiguous_rows=0,**{band:[0.]*min(16,shape[0])})


def report_fixture(doc,child,reference):
    fmt=s.body.fmt;arms={arm:{} for arm in s.ARMS};primary={};native={};same={}
    for name,case in s.CASES.items():
        shapes=fmt.matrix_shapes(case);primary[name]={}
        for key in shapes:
            path=reference/s.stock(case,key);path.write_bytes(path.name.encode());primary[name][key]=digest(path)
        keys=[key for key in shapes if key!='candidate_ids']
        for arm in arms:
            arms[arm][name]=dict(candidate_rows_changed=0,planes={key:[[0.,0.,0.] for _ in range(shapes[key][0])] for key in keys})
        native[name]={key:signed(shapes[key]) for key in keys};same[name]=[]
        for op in s.operations(case):
            row=child['rows'][op['output']]
            value=dict(name=op['name'],inputs=[dict(file=n,sha256=child['rows'][n]['sha256']) for n in op['inputs']],
                       native_sha256=row['sha256'],teacher_sha256='b'*64,signed=signed(row['shape']),
                       steps=dict(native_to_teacher=0.,native_to_fp32=0.,teacher_to_fp32=0.,order_to_teacher=0.))
            if op['operation'] in s.WRONG_EQUATIONS:
                value['nearest']=dict(rms_error=dict(teacher=0.,**dict.fromkeys(s.WRONG_EQUATIONS[op['operation']],1.)),nearest='teacher')
            same[name].append(value)
    device=dict(torch='2.11.0+cu130',cuda_uuid=doc['policy']['cudaDeviceUuid'],cuda_ordinal=0,allocator='native',tf32=False,
                bf16_reduced_precision_reduction=False,deterministic=True,draft_loaded_bytes=1024,target_loaded_bytes=1024,
                peak_allocated_bytes=4096,peak_reserved_bytes=8192)
    return dict(schema=s.REPORT_SCHEMA,accepted=False,source=doc['source'],request=doc['request'],plan_sha256=child['plan_sha256'],
                draft=doc['draft'],target=doc['model'],native_child_sha256='c'*64,device=device,
                steps=[dict(name=name,status='ok',error=None,seconds=0.) for name in s.STEPS],primary=primary,arms=arms,native_signed=native,
                orders={arm:dict(contractions=s.contractions(),sha256=hashlib.sha256(arm.encode()).hexdigest()) for arm in s.ORDER_ARMS},same_input=same)


class NumericTests(unittest.TestCase):
    def test_metrics_and_teacher_equations_in_their_own_process(self):
        # Other Glimmer tests assert that hosted planning never imports numpy or torch.
        if importlib.util.find_spec('numpy') is None:
            self.skipTest('numpy is not installed')
        done=subprocess.run([sys.executable,'-m','unittest','scripts.tests.glimmer_draft_sensitivity_numeric'],cwd=g.ROOT,
                            capture_output=True,text=True,timeout=600)
        self.assertEqual(done.returncode,0,done.stderr[-4000:]);self.assertRegex(done.stderr,r'Ran [1-9]\d* tests')


class ScopeTests(unittest.TestCase):
    def test_policies_bind_exact_pairs_and_the_ordinary_path_refuses_them(self):
        self.assertEqual(len(s.POLICIES),4)
        for policy,(tier,card) in s.POLICIES.items():
            req=request(policy);geometry=s.route('draft',req);self.assertEqual(geometry['draft'],tier)
            selected,runner=g.policy_for('draft',req)
            self.assertEqual(selected,g.quant_native.POLICIES[f'glimmer-quant-native-gpu{card}-v1']);self.assertIn('real-weights',runner)
            g.exact_request('draft',dict(req,source_sha='a'*40),'a'*40)
            for doc in ({s.FIELD:geometry,'request':req},{'request':req}):
                for call in (lambda:g.verify_child('draft',doc,None,None,None,None,None),lambda:g.verify_directory('draft',None,doc,None,1,1)):
                    with self.assertRaisesRegex(ValueError,'cannot qualify'):call()
            with self.assertRaises(ValueError):s.route('adapter',req)
            other=s.DRAFTS['nvfp4' if tier=='bf16' else 'bf16']
            for wrong in (dict(mode='mixed-bf16kv'),dict(draft_tier='int4'),dict(layer_residency='sequential'),dict(offload_policy='sequential'),
                          dict(adapter_origin='bf16'),dict(draft_reference=other['draft_reference']),dict(base_reference=other['base_reference'])):
                with self.subTest(policy=policy,wrong=wrong),self.assertRaises(ValueError):s.route('draft',dict(req,**wrong))
        self.assertIsNone(s.route('draft',dict(request(),policy='glimmer-draft-native-gpu1-v1')));s.refuse({'request':{'policy':'other'}})

    def test_fetch_refuses_before_reading_a_receipt(self):
        text=Path(g.__file__).read_text(encoding='utf-8');body=text[text.index('def fetch_verified_receipt'):text.index('def cli(')]
        self.assertLess(body.index('draft_sensitivity.refuse(document)'),body.index('verify_directory('))

    def test_inventory_operations_and_caps(self):
        names=s.inventory();size=sum(4*math.prod(v) for k,v in names.items() if not k.endswith('.json'))
        self.assertLess(size,s.RAW_BYTES);self.assertGreater(size,s.RAW_BYTES*.8)
        self.assertEqual(names['window.same_context_fc.f32le'],[2047,6656]);self.assertEqual(names['window.same_layer4_context_k_rope.f32le'],[2047,1024])
        for case in s.CASES.values():
            ops=s.operations(case);self.assertEqual(len({op['name'] for op in ops}),len(ops))
            self.assertTrue(all(name in names for op in ops for name in [op['output'],*op['inputs']]))
            # Only repeated inputs, sampled context rows and the candidate axes lack their own operation.
            rest={name for name in names if name.startswith(case['name']+'.')}-{op['output'] for op in ops}
            expected={s.stock(case,key) for key in s.body.fmt.matrix_shapes(case) if 'context_' in key}|{s.stock(case,'candidate_ids')}
            expected|={s.operand(case,f'layer{i}_attn_input') for i in s.LAYERS}|{s.body.draft.actual_selector_files(case)[0]}
            self.assertEqual(rest,expected)
        policy=s.teacher_policy(dict(policy=g.quant_native.POLICIES['glimmer-quant-native-gpu1-v1']))
        self.assertEqual((policy['childGpuCapBytes'],policy['childFootprintCapBytes'],policy['deadlineSeconds']),(32<<30,48<<30,3600))

    def test_rust_body_and_workflow_use_the_same_scope(self):
        rust=(g.ROOT/'crates/llm/candle-llm/src/provider/glimmer/tests/native.rs').read_text(encoding='utf-8')
        for text in ('"raw_bytes":640usize << 20,"extra_bytes":1usize << 30','"seeds":[1,2,3,4,5,6,7,8]','glimmer-draft-native-{tier}-sensitivity-gpu{card}-v1'):
            self.assertIn(text,rust)
        flow=(g.ROOT/'.github/workflows/glimmer-draft-native.yml').read_text(encoding='utf-8')
        publish=[line for line in flow.splitlines() if line.startswith('        if: needs.plan.outputs.')]
        self.assertEqual(sum("draft_sensitivity == 'true'" in line for line in publish),1)
        self.assertEqual(sum("draft_sensitivity == 'false'" in line for line in publish),len(publish)-1)
        self.assertTrue(all(line.count('needs.plan.outputs.')==8 for line in publish))
        for path in s.SOURCES:
            self.assertTrue((g.ROOT/path).is_file(),path)


class EvidenceTests(unittest.TestCase):
    def test_native_child_binding(self):
        with tempfile.TemporaryDirectory() as d:
            doc,bindings,child=child_fixture(Path(d));sha=child['plan_sha256'];s.verify_child(doc,child,bindings,sha)
            for change in (lambda c:c['generation'].update(accepted=True),lambda c:c['generation'].update(layers=[0,1]),
                           lambda c:c['generation']['handle'].update(restored=False),lambda c:c['rows'].pop('restored.short.block_hidden.f32le'),
                           lambda c:c['rows']['short.block_hidden.f32le'].update(shape=[1,1]),lambda c:c['runtime'].update(text='private'),
                           lambda c:c['rows']['short.same_layer3_attn_q_norm.f32le'].update(sha256='b'*64),
                           lambda c:c['runtime'].update(device_required_bytes=doc['policy']['childGpuCapBytes'])):
                wrong=copy.deepcopy(child);change(wrong)
                with self.assertRaises(ValueError):s.verify_child(doc,wrong,bindings,sha)

    def test_tampered_or_incomplete_reports_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);doc,_,child=child_fixture(root);reference=root/'reference';reference.mkdir()
            report=report_fixture(doc,child,reference);verify=lambda value:s.verify_report(doc,child,value,reference,'c'*64);verify(report)
            def op(r):return r['same_input']['window'][3]
            def near(r):return next(v for v in r['same_input']['window'] if 'nearest' in v)['nearest']
            changes=dict(accepted=lambda r:r.update(accepted=True),child=lambda r:r.update(native_child_sha256='d'*64),
                extra=lambda r:r.update(note='x'),missing_arm=lambda r:r['arms'].pop('order_8'),missing_case=lambda r:r['same_input'].pop('budget'),
                missing_plane=lambda r:r['arms']['order_1']['short']['planes'].pop('raw_logits'),
                missing_row=lambda r:r['arms']['order_1']['short']['planes']['raw_logits'].pop(),
                nonfinite=lambda r:r['arms']['order_1']['short']['planes']['raw_logits'][0].__setitem__(0,float('nan')),
                negative=lambda r:r['arms']['order_1']['short']['planes']['raw_logits'][0].__setitem__(0,-1.),
                control=lambda r:r['arms']['control']['short']['planes']['raw_logits'][0].__setitem__(0,1e-9),
                primary=lambda r:r['primary']['window'].update(block_hidden='e'*64),
                native_disagrees=lambda r:r['arms']['native']['short']['planes']['raw_logits'][0].__setitem__(0,1.),
                operand=lambda r:op(r)['inputs'][0].update(sha256='e'*64),output=lambda r:op(r).update(native_sha256='e'*64),
                hidden_change=lambda r:op(r).update(teacher_sha256=op(r)['native_sha256']),
                worst=lambda r:op(r)['signed']['worst'].update(relative_rmse=.5),
                uncounted_change=lambda r:op(r)['signed'].update(sign_of_zero=0),same_bytes=lambda r:op(r).update(teacher_sha256='a'*64),
                false_change=lambda r:op(r)['signed'].update(changed=1),zero_error=lambda r:op(r)['signed'].update(mean_error=.1),
                too_many_zeros=lambda r:op(r)['signed'].update(sign_of_zero=10**9),ambiguous=lambda r:op(r)['signed'].update(ambiguous_rows=1),
                step_disagrees=lambda r:op(r)['steps'].update(native_to_teacher=1.),
                nearest_name=lambda r:near(r).update(nearest='other'),nearest_wrong=lambda r:near(r).update(nearest=list(near(r)['rms_error'])[1]),
                nearest_hidden=lambda r:near(r)['rms_error'].update(teacher=2.),nearest_missing=lambda r:near(r)['rms_error'].popitem(),
                nearest_negative=lambda r:near(r)['rms_error'].update(teacher=-1.),
                fewer_contractions=lambda r:r['orders']['order_4']['contractions'].pop(),
                other_contraction=lambda r:r['orders']['order_4']['contractions'][0].__setitem__(1,5),order=lambda r:r['same_input']['short'].reverse(),
                repeated_order=lambda r:r['orders'].update(order_2=r['orders']['order_1']),device=lambda r:r['device'].update(cuda_uuid='GPU-x'),
                memory=lambda r:r['device'].update(peak_reserved_bytes=33<<30),dropped_step=lambda r:r['steps'].pop())
            for name,change in changes.items():
                wrong=copy.deepcopy(report);change(wrong)
                with self.subTest(name=name),self.assertRaises(ValueError):verify(wrong)
            wrong=copy.deepcopy(report);wrong['steps'][5].update(status='failed',error='RuntimeError: x')
            with self.assertRaisesRegex(s.FailedStep,s.STEPS[5]):verify(wrong)

    def test_table_and_workspace_verdicts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);doc,_,child=child_fixture(root);reference=root/'reference';reference.mkdir()
            report=report_fixture(doc,child,reference)
            for i,arm in enumerate(s.ORDER_ARMS):report['arms'][arm]['short']['planes']['block_hidden'][3]=[float(i),0.,0.]
            row,=[r for r in s.table(report) if (r['case'],r['key'])==('short','block_hidden')]
            self.assertEqual([row[k]['relative_rmse'] for k in ('order_min','order_median','order_max')],[0.,3.5,7.])
            self.assertEqual(row['limit'],s.body.fmt.limits_for('block_hidden'))
            self.assertEqual(s.workspace_result(doc,child,report)['explanation'],'not_tested_for_this_draft')
            doc['request']['draft_tier']='bf16'
            self.assertEqual(s.workspace_result(doc,child,report)['explanation'],'inconclusive_stock_not_reproduced')
            def put(arm,name):
                record=s.RECORDED[name];report['arms'][arm]['short']['planes'][record['key']][0]=[record['worst'][k] for k in s.METRICS]
            put('native','bf16_target_bf16_draft');self.assertEqual(s.workspace_result(doc,child,report)['explanation'],'refuted')
            child['rows']['workspace.short.block_hidden.f32le']['sha256']='b'*64
            self.assertEqual(s.workspace_result(doc,child,report)['explanation'],'not_reproduced')
            put('native_workspace','q8_target_bf16_draft')
            value=s.workspace_result(doc,child,report)
            self.assertEqual((value['explanation'],value['changed_by_workspace']),('confirmed',['short.block_hidden.f32le']))
            child['rows']['restored.short.block_hidden.f32le']['sha256']='b'*64
            self.assertEqual(s.workspace_result(doc,child,report)['explanation'],'inconclusive_stock_not_reproduced')

    def test_signed_and_nearest_results_name_the_planes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);doc,_,child=child_fixture(root);reference=root/'reference';reference.mkdir()
            report=report_fixture(doc,child,reference);value=next(v for v in report['same_input']['window'] if v['name']=='layer2_attention')
            value['signed'].update(changed=9,mean_error_over_rms=-.3,displaced_rows=1,first_displaced_rows=[[4,5]],ambiguous_rows=2)
            value['nearest'].update(nearest='causal_block',rms_error=dict(value['nearest']['rms_error'],teacher=3.))
            result=s.result(doc,child,report)['signed'];same=result['same_input'];place=dict(case='window',name='layer2_attention')
            self.assertEqual(same['nearer_to_a_wrong_equation'],[dict(place,**value['nearest'])])
            self.assertEqual(same['largest_bias']['mean_error_over_rms'],dict(place,value=-.3))
            self.assertEqual((same['displaced_rows'],same['ambiguous_rows']),([dict(place,count=1)],[dict(place,count=2)]))
            row,=[r for r in same['operations'] if (r['case'],r['name'])==('window','layer2_attention')]
            self.assertEqual((row['first_displaced_rows'],row['nearest'],row['steps']),([[4,5]],value['nearest'],value['steps']))
            self.assertEqual(len(same['operations']),sum(len(s.operations(c)) for c in s.CASES.values()))
            self.assertEqual(len(result['end_to_end']['planes']),sum(len(v) for v in report['native_signed'].values()))

    def test_real_step_output_passes_the_strict_marker_check(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);doc,_,child=child_fixture(root);reference=root/'reference';reference.mkdir()
            work=root/'glimmer-draft-native-work-1-1';rows=work/'rows';rows.mkdir(parents=True);s.write(rows/'native.json',child)
            python=root/'glimmer-draft-teacher-1-1/Scripts/python.exe';python.parent.mkdir(parents=True);python.write_text('')
            filled=dict(report_fixture(doc,child,reference),native_child_sha256=digest(rows/'native.json'))
            def teacher(noise,failing=None):
                def run(argv,backend,policy,folder,env,*,label):
                    (work/'teacher.json').unlink(missing_ok=True)
                    with (work/f'{label}.stdout.log').open('w') as out,(work/f'{label}.stderr.log').open('w') as err, \
                            contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
                        steps=s.Steps(work/'teacher.json',copy.deepcopy(filled))
                        for name in s.STEPS:
                            def action():
                                if name==failing:raise RuntimeError('out of memory')
                            steps.run(name,action)
                        if noise:print(noise)
                        steps.finish()
                    return dict(process={},device_claim={})
                return run
            def call(noise=None,failing=None):
                for name in ('teacher.json','teacher-stage-policy.json'):(work/name).unlink(missing_ok=True)
                diagnostics={}
                with mock.patch.object(s,'guarded',teacher(noise,failing)),mock.patch.object(s,'validate_teacher_command'), \
                        mock.patch.object(g.quant_native,'verify_supervision'):
                    try:return s.run_teacher(root,work,rows,doc,child,dict(draft_reference=reference),1,1,dict(model='m',draft='d'),diagnostics)
                    finally:self.step=diagnostics['sensitivity_step']
            self.assertEqual(set(call()),{'argv','supervision'})
            self.assertEqual((work/'teacher.stdout.log').read_bytes(),s.MARKER+b'\n')
            self.assertEqual((work/'teacher.stderr.log').read_text().count(': ok'),len(s.STEPS))
            with self.assertRaisesRegex(ValueError,'completion marker'):call('load: ok')
            with self.assertRaisesRegex(s.FailedStep,'order_3'):call(failing='order_3')
            self.assertEqual(self.step,'teacher:order_3')

    def test_raw_rows_are_retained_without_loss_within_the_cap(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'rows';folder.mkdir()
            files={'a.f32le':struct.pack('<3f',1.5,-2.,0.),'b.f32le':struct.pack('<3f',.1,2.,3.),'c.f32le':struct.pack('<3f',1.5,-2.,0.),
                   'ids.i32le':struct.pack('<2i',1,70000),'axes.json':b'{}'}
            for name,data in files.items():(folder/name).write_bytes(data)
            index=s.retain_raw(folder,root/'raw',files);child=dict(rows={k:dict(sha256=hashlib.sha256(v).hexdigest()) for k,v in files.items()})
            self.assertEqual({p.name for p in (root/'raw').iterdir()},{'a.bf16le','b.f32le','ids.i32le','axes.json'})
            self.assertEqual(index['files']['c.f32le']['file'],'a.bf16le');self.assertEqual(index['bytes'],6+12+8+2)
            s.verify_retained(root/'raw',index,child)
            (root/'raw/a.bf16le').write_bytes(bytes(6))
            with self.assertRaisesRegex(ValueError,'changed'):s.verify_retained(root/'raw',index,child)
            with mock.patch.object(s,'RETAINED_BYTES',20),self.assertRaisesRegex(ValueError,'cap'):s.retain_raw(folder,root/'small',files)

    def test_seal_publishes_one_refused_replayable_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out,work=root/'out',root/'work';rows=work/'rows';out.mkdir();rows.mkdir(parents=True)
            doc=dict(source=dict(revision='a'*40),request=request(),proof={},model={},draft={},staged_model={},
                     policy=g.quant_native.POLICIES['glimmer-quant-native-gpu1-v1'])
            data={'a.f32le':struct.pack('<2f',1.5,2.),'b.json':b'{}'}
            child=dict(runtime={},rows={k:dict(shape=[1,2],sha256=hashlib.sha256(v).hexdigest()) for k,v in data.items()})
            for name,value in data.items():(rows/name).write_bytes(value)
            s.write(rows/'native.json',child);(work/'teacher.json').write_text('{}')
            for name in g.BASE_OUTPUTS-{'rows/native.json','plan.json'}:(out/name).write_text('')
            (out/'plan.json').write_bytes(s.canonical(doc))
            extra=dict.fromkeys(('compiled','executable_sha256','toolchain','build_preparation','discovery','discovery_argv','supervision',
                                 'body_argv','execution','input_assessment'),'x')
            with mock.patch.multiple(s,verify_child=mock.DEFAULT,verify_context=mock.DEFAULT,verify_report=mock.DEFAULT,validate_teacher_command=mock.DEFAULT,
                                     run_teacher=mock.Mock(return_value=dict(argv=[],supervision={})),
                                     result=mock.Mock(return_value=dict(accepted=False,workspace=dict(explanation='refuted')))), \
                    mock.patch.multiple(g,reference_binding=mock.Mock(return_value={}),verify_source_bytes=mock.DEFAULT,verify_loaded=mock.DEFAULT,
                                        replay_execution=mock.Mock(return_value=(None,)*4)),mock.patch.object(g.quant_native,'verify_supervision'):
                call=lambda:s.replay(out,doc,dict(draft_reference=root),7,1)
                s.seal(out,work,rows,doc,dict(draft_reference=root),7,1,bindings={},plan_sha=digest(out/'plan.json'),paths={},diagnostics={},**extra)
                self.assertFalse(rows.exists());self.assertIs(call()['accepted'],False)
                self.assertEqual({p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()},
                                 g.BASE_OUTPUTS|{'diagnostic.json','report.json','raw.json','raw/a.bf16le','raw/b.json'})
                (out/'raw/foreign.bf16le').write_bytes(b'xx')
                with self.assertRaises(ValueError):call()
                (out/'raw/foreign.bf16le').unlink();receipt=s.raw.read_json(out/'diagnostic.json')
                for change in (dict(accepted=True),dict(run_id=8),dict(note='x')):
                    (out/'diagnostic.json').write_bytes(s.canonical(dict(receipt,**change)))
                    with self.subTest(change=change),self.assertRaises(ValueError):call()

    def test_failed_run_keeps_partial_evidence_and_names_the_step(self):
        for error,kept in ((ValueError('x'),False),(SupervisionError('deadline','x'),True)):
            with tempfile.TemporaryDirectory() as d:
                root=Path(d);work,out,rows,folder=(root/n for n in ('work','out','work/rows','kept'))
                for path in (work,out,rows):path.mkdir()
                (work/'teacher.json').write_text('{"steps":[]}');(rows/'native.json').write_text('{}');(rows/'a.f32le').write_bytes(bytes(8))
                s.retain(work,out,rows,folder,{'sensitivity_step':'teacher:order_3'},error)
                status=s.raw.read_json(folder/'sensitivity-status.json')
                self.assertEqual((status['failed_step'],status['accepted'],status['retention_problems']),('teacher:order_3',False,[]))
                self.assertTrue(all((folder/n).is_file() for n in ('report.json','native.json','raw.json','raw/a.bf16le')))
                self.assertEqual(rows.exists(),kept);self.assertIn('order_3',error.__notes__[0])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'work').mkdir()
            s.retain(root/'work',root/'out',root/'work/rows',root/'kept',{},ValueError('x'))
            self.assertEqual(s.raw.read_json(root/'kept/sensitivity-status.json')['failed_step'],'setup_or_build')

    def test_teacher_command_is_bound_to_owned_paths(self):
        temp=PureWindowsPath('D:/r/_temp');work=temp/'glimmer-draft-native-work-12-1'
        src=PureWindowsPath('D:/r/_work/inference/inference/glimmer-draft-native-src-12-1');paths=dict(model='E:/hub/target',draft='E:/hub/draft')
        argv=s.teacher_command(temp/'glimmer-draft-teacher-12-1/Scripts/python.exe',src/s.SCRIPT,temp/'glimmer-draft-native-12-1',paths,
                               dict(draft_reference=work/'draft-reference'),work/'rows',work)
        s.validate_teacher_command(argv,12,1,paths)
        for index in (0,1,3,4,5,6,7,8,9):
            wrong=list(argv);wrong[index]='D:/other/file'
            with self.subTest(index=index),self.assertRaises(ValueError):s.validate_teacher_command(wrong,12,1,paths)
        with self.assertRaises(ValueError):s.validate_teacher_command(argv+['--accept'],12,1,paths)


if __name__=='__main__':
    unittest.main()
