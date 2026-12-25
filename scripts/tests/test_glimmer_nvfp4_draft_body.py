"""Pure metadata and bounded numerical tests for the nonqualifying draft diagnosis."""
import copy
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.ci import glimmer_native as g, glimmer_nvfp4_draft_body as body
from scripts.ci.sensenova_loop_assets import digest
from scripts.tests import test_glimmer_nvfp4_draft_parity as fixtures


def request():
    return dict(fixtures.request(body.ORIGINAL_POLICY),policy=body.POLICY)


def fixture(folder):
    reference=folder/'reference';reference.mkdir()
    child={'rows':{name:dict(shape=shape,sha256='a'*64) for name,shape in body.inventory().items()}}
    records=[]
    for case in body.fmt.CASES:
        planes=[]
        for key in body.component_order(case):
            shape=body.fmt.matrix_shapes(case)[key];limits=body.fmt.limits_for(key)
            name=body.draft.matrix_file(case,key);file=reference/name;file.write_bytes(name.encode())
            rows=[{k:0. for k in limits} for _ in range(shape[0])]
            if case['name']=='short' and key=='layer0_attn_pre':
                rows[2]['relative_rmse']=.09
            if case['name']=='short' and key=='block_hidden':
                rows[0]=body.PRIOR_WORST.copy()
            planes.append(dict(key=key,shape=shape,limits=limits,reference_sha256=digest(file),native_sha256='a'*64,
                               rows=rows,**body.matrix_summary(rows,limits)))
        records.append(dict(case=case['name'],candidate=dict(passed=True,ambiguity=0),
                            selector=dict(passed=True,peak_bound_fraction=0.),planes=planes))
    return reference,child,records


class Nvfp4BodyDiagnosticTests(unittest.TestCase):
    def test_exact_route_and_normal_qualification_refusal(self):
        req=request(); geometry=body.route('draft',req)
        self.assertEqual(geometry,dict(mode='mixed-nvfp4kv',cases=['short','budget','window'],raw_bytes=64<<20))
        policy,runner=g.policy_for('draft',req)
        self.assertEqual(policy,g.quant_native.POLICIES['glimmer-quant-native-gpu1-v1'])
        self.assertEqual(runner,['self-hosted','windows','cuda','real-weights'])
        for mutate in (dict(mode='mixed-bf16kv'),dict(adapter_origin='nvfp4'),dict(layer_residency='sequential'),
                       dict(draft_tier='bf16'),dict(base_reference=None)):
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                body.route('draft',dict(req,**mutate))
        self.assertIsNone(body.route('draft',dict(req,policy='glimmer-draft-native-gpu1-v1')))
        document={body.FIELD:geometry,"request":req}
        with self.assertRaisesRegex(ValueError,'cannot qualify'):
            g.verify_child('draft',document,None,None,None,None,None)
        with self.assertRaisesRegex(ValueError,'cannot qualify'):
            g.verify_directory('draft',None,document,None,1,1)

    def test_exact_child_runtime_cannot_publish_extra_text(self):
        with tempfile.TemporaryDirectory() as d:
            doc,bindings,child=fixtures.child_fixture(Path(d),body.ORIGINAL_POLICY)
            doc['request']=request();doc.pop(body.parity.FIELD);doc[body.FIELD]=body.route('draft',doc['request'])
            child['request']=doc['request'];child['generation']=dict(accepted=False,cases=body.CASE_NAMES)
            child['inputs']={};child['runtime'].pop('parity_extra_bytes')
            child['rows']={name:dict(shape=shape,sha256='a'*64) for name,shape in body.inventory().items()}
            body.verify_metadata(doc,child,bindings,child['plan_sha256'])
            for key,value in [('text','private'),('adapter_origin','nvfp4')]:
                changed=copy.deepcopy(child);changed['runtime'][key]=value
                with self.subTest(key=key),self.assertRaises(ValueError):
                    body.verify_metadata(doc,changed,bindings,child['plan_sha256'])

    def test_metric_reproduction_localizes_first_component_only_when_exact(self):
        with tempfile.TemporaryDirectory() as d:
            ref,child,records=fixture(Path(d))
            verdict=body.verify_records(records,ref,child)
            self.assertTrue(verdict['reproduced_original'])
            self.assertFalse(verdict['accepted'])
            self.assertEqual(verdict['first_original_failure']['key'],'block_hidden')
            self.assertEqual(verdict['first_component_failure']['key'],'layer0_attn_pre')
            self.assertEqual(verdict['first_component_failure']['row'],2)
            matrix=next(p for p in records[0]['planes'] if p['key']=='block_hidden')
            matrix['rows'][0]['relative_rmse']+=.01
            matrix.update(body.matrix_summary(matrix['rows'],matrix['limits']))
            verdict=body.verify_records(records,ref,child)
            self.assertFalse(verdict['reproduced_original'])
            self.assertIsNone(verdict['first_component_failure'])

    def test_order_identity_metrics_and_privacy_mutations_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            ref,child,records=fixture(Path(d))
            for change in ('text','ratio','row_order','native_sha256','reference_sha256','nonfinite','first_row','foreign_case'):
                changed=copy.deepcopy(records);plane=changed[0]['planes'][0]
                if change=='text':plane['text']='private'
                elif change=='ratio':plane['ratios'][0]=100.
                elif change=='row_order':changed[0]['planes'][0],changed[0]['planes'][1]=changed[0]['planes'][1],changed[0]['planes'][0]
                elif change=='native_sha256':plane['native_sha256']='b'*64
                elif change=='reference_sha256':plane['reference_sha256']='c'*64
                elif change=='nonfinite':plane['rows'][0]['relative_rmse']=float('nan')
                elif change=='first_row':plane['first_failed_row']=0
                else:changed[0]['case']='private'
                with self.subTest(change=change),self.assertRaises(ValueError):
                    body.verify_records(changed,ref,child)

    def test_frozen_comparator_row_metrics_and_bounded_raw(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);expected=path/'ref.f32le';actual=path/'actual.f32le'
            expected.write_bytes(struct.pack('<4f',1.,2.,3.,4.));actual.write_bytes(struct.pack('<4f',1.,2.,3.,5.))
            rows=body.row_measurements(expected,actual,[2,2],'block_hidden')
            self.assertEqual(rows[0]['relative_rmse'],0.)
            self.assertGreater(rows[1]['relative_rmse'],.08)
            self.assertEqual(body.matrix_summary(rows,body.fmt.limits_for('block_hidden'))['first_failed_row'],1)
            output=path/'output';output.mkdir();file=output/'x.f32le';file.write_bytes(actual.read_bytes());(output/'native.json').write_text('{}', encoding='utf-8')
            child=dict(rows={file.name:dict(shape=[2,2],sha256=digest(file))})
            self.assertEqual(body.check_raw(output,child),16)
            (output/'foreign.raw').write_bytes(b'foreign')
            with self.assertRaises(ValueError):body.check_raw(output,child)

    def test_published_diagnostic_will_not_include_a_raw_row(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);document={body.FIELD:body.route('draft',request()),'request':request()};bindings={}
            plan=root/'plan.json';plan.write_bytes(body.canonical(document));rows=root/'rows';rows.mkdir()
            (rows/'native.json').write_text('{}', encoding='utf-8');(rows/'short.block_hidden.f32le').write_bytes(b'raw')
            with mock.patch.object(g,'reference_binding',return_value=bindings):
                with self.assertRaisesRegex(ValueError,'only child digest metadata'):
                    body.evidence(root,document,{},bindings,digest(plan),[])

    def test_prior_refuses_unrelated_artifact(self):
        prior=body.PRIOR
        actual=dict(id=prior['run_id'],run_attempt=prior['run_attempt'],head_sha=prior['source_sha'],event='workflow_dispatch',
                    path=g.CALLER,status='completed',conclusion='failure',head_repository={'full_name':'SceneWorks/inference'})
        meta=dict(id=prior['artifact_id'],expired=False,workflow_run={'id':prior['run_id'],'head_sha':prior['source_sha']},
                  name=f"glimmer-draft-native-diagnostic-{prior['source_sha']}-{prior['run_id']}-1",digest='sha256:'+'a'*64,size_in_bytes=10)
        with mock.patch.object(g.bf16_art,'api',side_effect=[actual,meta]):
            with self.assertRaisesRegex(ValueError,'wrong original failed'):
                body.authenticate_prior()


if __name__=='__main__':unittest.main()
