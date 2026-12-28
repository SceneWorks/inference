"""Pure source, shape, privacy, guard route and metric validation."""
import copy
import math
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from unittest import mock

from scripts.ci import glimmer_native as g, glimmer_nvfp4_draft_same_input as same
from scripts.ci.sensenova_loop_assets import digest
from scripts.tests import test_glimmer_nvfp4_draft_parity as fixtures


def request():
    return dict(fixtures.request(same.body.ORIGINAL_POLICY),policy=same.POLICY)


def child_fixture(folder):
    doc,bindings,child=fixtures.child_fixture(folder,same.body.ORIGINAL_POLICY)
    doc['request']=request();doc.pop(same.parity.FIELD);doc[same.FIELD]=same.route('draft',doc['request'])
    doc['draft']['live_tensor_bytes']=1024
    child['request']=doc['request'];child['generation']=dict(accepted=False,cases=['short'],layers=[0,1]);child['inputs']={}
    child['runtime'].pop('parity_extra_bytes');child['runtime']['same_input_extra_bytes']=same.EXTRA_BYTES
    child['rows']={name:dict(shape=shape,sha256='a'*64) for name,shape in same.inventory().items()}
    return doc,bindings,child


def teacher_fixture(doc,child):
    operations=[]
    for op in same.operations():
        shape=same.inventory()[op['output']];limits=same.body.fmt.limits_for(op['limit'])
        values=[{k:0. for k in limits} for _ in range(shape[0])]
        operations.append(dict(name=op['name'],inputs=[dict(file=name,sha256=child['rows'][name]['sha256']) for name in op['inputs']],
                               native_sha256=child['rows'][op['output']]['sha256'],teacher_sha256=child['rows'][op['output']]['sha256'],
                               rows=[dict(changed=0,max_abs=0.,**v) for v in values],**same.body.matrix_summary(values,limits)))
    device=dict(torch='2.11.0+cu130',cuda_uuid=doc['policy']['cudaDeviceUuid'],cuda_ordinal=0,allocator='native',tf32=False,
                bf16_reduced_precision_reduction=False,deterministic=True,loaded_bytes=1024,peak_allocated_bytes=2048,peak_reserved_bytes=4096)
    return dict(source=doc['source'],plan_sha256=child['plan_sha256'],draft=doc['draft'],native_child_sha256='b'*64,device=device,operations=operations)


class DiagnosticTests(unittest.TestCase):
    def test_exact_scope_and_raw_inventory(self):
        req=request();geometry=same.route('draft',req);self.assertEqual(geometry['layers'],[0,1]);self.assertEqual(geometry['block_rows'],16)
        policy,runner=g.policy_for('draft',req);self.assertEqual(policy,g.quant_native.POLICIES['glimmer-quant-native-gpu1-v1'])
        self.assertIn('real-weights',runner)
        for wrong in (dict(mode='mixed-bf16kv'),dict(draft_tier='bf16'),dict(layer_residency='sequential'),dict(adapter_origin='nvfp4')):
            with self.assertRaises(ValueError):same.route('draft',dict(req,**wrong))
        names=same.inventory();self.assertLess(sum(4*math.prod(v) for k,v in names.items() if k.endswith(('.f32le','.i32le'))),same.RAW_BYTES)
        for operation in same.operations():
            self.assertIn(operation['output'],names)
            self.assertTrue(all(name in names for name in operation['inputs']))
        self.assertEqual(len({o['name'] for o in same.operations()}),len(same.operations()))
        self.assertTrue(any(o['variant']=='same_mean_divide' for o in same.operations()))
        self.assertTrue(any(o['variant']=='addcmul' for o in same.operations()))
        doc=dict(request=req,**{same.FIELD:geometry})
        with self.assertRaisesRegex(ValueError,'cannot qualify'):g.verify_child('draft',doc,None,None,None,None,None)
        with self.assertRaisesRegex(ValueError,'cannot qualify'):g.verify_directory('draft',None,doc,None,1,1)

    def test_stock_reproduction_and_metadata_privacy(self):
        with tempfile.TemporaryDirectory() as d:
            doc,bindings,child=child_fixture(Path(d));same.verify_child(doc,child,bindings,child['plan_sha256'])
            prior=copy.deepcopy(child)
            self.assertTrue(same.stock_status(child,prior,same.body.PRIOR_WORST)['reproduced'])
            prior['rows']['short.block_hidden.f32le']['sha256']='b'*64
            self.assertFalse(same.stock_status(child,prior,same.body.PRIOR_WORST)['reproduced'])
            wrong=copy.deepcopy(child);wrong['runtime']['text']='private'
            with self.assertRaises(ValueError):same.verify_child(doc,wrong,bindings,child['plan_sha256'])
            wrong=copy.deepcopy(child);wrong['rows'][same.same(0,'attn','q_norm')]['sha256']='b'*64
            with self.assertRaises(ValueError):same.verify_child(doc,wrong,bindings,child['plan_sha256'])

    def test_teacher_input_output_and_metric_schema_refuse_mutations(self):
        with tempfile.TemporaryDirectory() as d:
            doc,_,child=child_fixture(Path(d));teacher=teacher_fixture(doc,child);same.verify_teacher(doc,child,teacher)
            for mutation in ('marker','wrong_input','digest','nonfinite','ratio','wrong_device','wrong_count','wrong_loaded'):
                value=copy.deepcopy(teacher);op=value['operations'][0]
                if mutation=='marker':op['context']='private'
                elif mutation=='wrong_input':op['inputs'][0]['sha256']='c'*64
                elif mutation=='digest':op['teacher_sha256']='c'*64
                elif mutation=='nonfinite':op['rows'][0]['relative_rmse']=float('nan')
                elif mutation=='ratio':op['ratios'][0]=1.
                elif mutation=='wrong_device':value['device']['cuda_uuid']='GPU-foreign'
                elif mutation=='wrong_count':op['rows'][0]['changed']=999999
                else:value['device']['loaded_bytes']=1024.
                with self.subTest(mutation=mutation),self.assertRaises(ValueError):same.verify_teacher(doc,child,value)

    def test_teacher_command_bound_to_owned_paths(self):
        root=PureWindowsPath('D:/runner/_temp');run=123;attempt=1
        src=PureWindowsPath('D:/runner/_work/inference/inference')/f'glimmer-draft-native-src-{run}-{attempt}'
        work=root/f'glimmer-draft-native-work-{run}-{attempt}';output=root/f'glimmer-draft-native-{run}-{attempt}'
        draft=PureWindowsPath('E:/huggingface/draft')
        argv=[str(root/f'glimmer-draft-teacher-{run}-{attempt}'/'Scripts/python.exe'),'-I','-B',str(src/same.SCRIPT),str(output/'plan.json'),str(draft),str(work/'rows'),str(work/'teacher.json')]
        same.validate_teacher_command({},argv,run,attempt,{'draft':str(draft)})
        for field in (0,3,4,5,6,7):
            wrong=list(argv);wrong[field]='D:/other/file'
            with self.subTest(field=field),self.assertRaises(ValueError):same.validate_teacher_command({},wrong,run,attempt,{'draft':str(draft)})

    def test_context_full_rows_match_stock_samples(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);width=1024*4
            data=b''.join(bytes([i])*width for i in range(11))
            for layer in range(2):
                for key,stock_key in [('context_k','context_k_rope'),('context_v','context_v')]:
                    (folder/same.same(layer,'attn',key)).write_bytes(data)
                    (folder/same.stock(layer,stock_key)).write_bytes(b''.join(data[i*width:(i+1)*width] for i in (0,5,10)))
            same.verify_context_operands(folder)
            (folder/same.stock(1,'context_v')).write_bytes(b'changed')
            with self.assertRaises(ValueError):same.verify_context_operands(folder)

    def test_verified_failure_deletes_raw_and_unverified_teacher_retains(self):
        with tempfile.TemporaryDirectory() as d:
            work=Path(d);child=work/'rows';child.mkdir();(child/'native.json').write_text('{}', encoding='utf-8')
            diagnostics={}
            with mock.patch.object(same,'verify_child',side_effect=ValueError('primary')):
                with self.assertRaisesRegex(ValueError,'primary'):
                    same.seal(work,work,child,{}, {},1,1,bindings={},plan_sha='a'*64,paths={},prior={},diagnostics=diagnostics)
            self.assertFalse(child.exists());self.assertFalse(diagnostics['same_input_scratch_retained'])
            child.mkdir();(child/'native.json').write_text('{}', encoding='utf-8')
            def unverified(*args,**kwargs):
                diagnostics['same_input_scratch_retained']=True
                raise ValueError('teacher guard unverified')
            with mock.patch.object(same,'verify_child'),mock.patch.object(same.body,'check_raw',return_value=0), \
                    mock.patch.object(same,'verify_context_operands'),mock.patch.object(same.body,'row_measurements'), \
                    mock.patch.object(same.body,'matrix_summary',return_value={'worst':same.body.PRIOR_WORST}), \
                    mock.patch.object(same,'stock_status',return_value={'reproduced':True}), \
                    mock.patch.object(same,'run_teacher',side_effect=unverified):
                with self.assertRaisesRegex(ValueError,'teacher guard unverified'):
                    same.seal(work,work,child,{}, {'draft_reference':work},1,1,bindings={},plan_sha='a'*64,paths={},prior={},diagnostics=diagnostics)
            self.assertTrue(child.exists());self.assertTrue(diagnostics['same_input_scratch_retained'])

    def test_no_raw_publication(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);doc={same.FIELD:same.route('draft',request()),'request':request()};plan=out/'plan.json';plan.write_bytes(same.canonical(doc))
            rows=out/'rows';rows.mkdir();(rows/'native.json').write_text('{}', encoding='utf-8');(rows/'synthetic.f32le').write_bytes(b'raw')
            with mock.patch.object(g,'reference_binding',return_value={}):
                with self.assertRaisesRegex(ValueError,'cannot publish raw'):same.evidence(out,doc,{}, {},digest(plan),{},None,{},1,1,{})


if __name__=='__main__':unittest.main()
