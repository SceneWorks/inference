"""Pure source, matrix identity, scope and diagnostic refusal checks."""
import copy
import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.ci import glimmer_native as g, glimmer_nvfp4_draft_arithmetic as arithmetic
from scripts.tests import test_glimmer_nvfp4_draft_body as body_fixture
from scripts.tests import test_glimmer_nvfp4_draft_parity as fixtures


def request():
    return dict(fixtures.request(arithmetic.body.ORIGINAL_POLICY), policy=arithmetic.POLICY)


def child_fixture(folder):
    doc, bindings, child = fixtures.child_fixture(folder, arithmetic.body.ORIGINAL_POLICY)
    doc['request'] = request()
    doc.pop(arithmetic.parity.FIELD)
    doc[arithmetic.FIELD] = arithmetic.route('draft', doc['request'])
    doc['policy']['childFootprintCapBytes'] = 2 * arithmetic.EXTRA_BYTES
    doc['policy']['childGpuCapBytes'] = 2 * arithmetic.EXTRA_BYTES
    child['request'] = doc['request']
    child['inputs'] = {}
    child['generation'] = dict(accepted=False, cases=arithmetic.body.CASE_NAMES, stock_digest=arithmetic.STOCK_DIGEST,
                               arms=[dict(arm=arm, operator_counts=[count]*3)
                                     for arm,count in zip(arithmetic.ARMS, arithmetic.COUNTS, strict=True)])
    child['runtime'].pop('parity_extra_bytes')
    child['runtime']['arithmetic_extra_bytes'] = arithmetic.EXTRA_BYTES
    child['rows'] = {name: dict(shape=shape, sha256='a'*64) for name,shape in arithmetic.inventory().items()}
    prior = dict(rows=arithmetic.arm_rows(child,'stock'), bindings=bindings)
    return doc, bindings, child, prior


class DraftArithmeticTests(unittest.TestCase):
    def test_exact_scope_and_ordinary_refusal(self):
        req = request()
        doc = dict(request=req, **{arithmetic.FIELD:arithmetic.route('draft',req)})
        self.assertEqual(doc[arithmetic.FIELD]['arms'],['stock','dense','packed','attention'])
        policy, runner = g.policy_for('draft',req)
        self.assertEqual(policy,g.quant_native.POLICIES['glimmer-quant-native-gpu1-v1'])
        self.assertEqual(runner,['self-hosted','windows','cuda','real-weights'])
        for changed in (dict(mode='mixed-bf16kv'),dict(draft_tier='bf16'),dict(layer_residency='sequential'),
                        dict(adapter_origin='nvfp4'),dict(base_reference=None)):
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                arithmetic.route('draft',dict(req,**changed))
        self.assertIsNone(arithmetic.route('draft',dict(req,policy='glimmer-draft-native-gpu1-v1')))
        for func,args in ((g.verify_child,('draft',doc,None,None,None,None,None)),
                          (g.verify_directory,('draft',None,doc,None,1,1))):
            with self.assertRaisesRegex(ValueError,'cannot qualify'):
                func(*args)

    def test_raw_inventory_extent_and_arm_path(self):
        inv=arithmetic.inventory()
        self.assertEqual(len(inv),840)
        size=sum(4*math.prod(shape) if name.endswith(('.f32le','.i32le')) else 65536 for name,shape in inv.items())
        self.assertLess(size,arithmetic.RAW_BYTES)
        rows=arithmetic.ArmRows(Path('owned'), 'packed')
        self.assertEqual(rows/'short.block_hidden.f32le',Path('owned/packed.short.block_hidden.f32le'))
        with self.assertRaises(ValueError):
            _=rows/'private'
        with self.assertRaises(ValueError):
            arithmetic.ArmRows(Path('owned'),'foreign')
        data={'a':dict(shape=[2,3],sha256='a'*64),'b':dict(shape=[1,2],sha256='b'*64)}
        expected=hashlib.sha256((f"a|{'a'*64}|[2,3]\nb|{'b'*64}|[1,2]\n").encode()).hexdigest()
        self.assertEqual(arithmetic.matrix_identity(data),expected)
        self.assertEqual(arithmetic.matrix_identity(dict(reversed(list(data.items())))),expected)

    def test_exact_native_counts_stock_and_embedding_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            dummy={name:dict(shape=shape,sha256='a'*64) for name,shape in arithmetic.body.inventory().items()}
            with mock.patch.object(arithmetic,'STOCK_DIGEST',arithmetic.matrix_identity(dummy)):
                doc,bindings,child,prior=child_fixture(Path(tmp))
                arithmetic.verify_metadata(doc, child, bindings, child['plan_sha256'], prior)
                for change in ('counts','runtime_text','stock_hash','missing','embedding','guard','foreign_generation','adapter'):
                    wrong=copy.deepcopy(child)
                    if change=='counts':wrong['generation']['arms'][2]['operator_counts'][0]=45
                    elif change=='runtime_text':wrong['runtime']['text']='private'
                    elif change=='stock_hash':wrong['rows']['short.block_hidden.f32le']['sha256']='b'*64
                    elif change=='missing':wrong['rows'].pop('dense.short.block_hidden.f32le')
                    elif change=='embedding':wrong['rows']['packed.window.raw_embeddings.f32le']['sha256']='b'*64
                    elif change=='guard':wrong['runtime']['device_required_bytes']=2*arithmetic.EXTRA_BYTES
                    elif change=='foreign_generation':wrong['generation']['text']='private'
                    else:wrong['runtime']['adapter_origin']='nvfp4'
                    with self.subTest(change=change),self.assertRaises(ValueError):
                        arithmetic.verify_metadata(doc,wrong,bindings,child['plan_sha256'],prior)

    def test_arm_order_metrics_and_stock_failure_reproduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, stock, records=body_fixture.fixture(Path(tmp))
            child=dict(rows={arithmetic.arm_prefix(arm)+name:row for arm in arithmetic.ARMS for name,row in stock['rows'].items()})
            arms=[dict(arm=arm,cases=copy.deepcopy(records)) for arm in arithmetic.ARMS]
            plane=next(p for p in arms[1]['cases'][0]['planes'] if p['key']=='block_hidden')
            plane['rows'][0]={k:0. for k in plane['limits']}
            plane.update(arithmetic.body.matrix_summary(plane['rows'],plane['limits']))
            verdict=arithmetic.verify_arms(arms,ref,child)
            self.assertFalse(verdict['accepted'])
            self.assertTrue(verdict['stock_reproduced'])
            self.assertEqual(verdict['arms'][1]['cases'][0]['block_hidden_ratio'],0.)
            for change in ('order','stock','metric','marker','wrong_digest','missing_case'):
                wrong=copy.deepcopy(arms)
                if change=='order':wrong[1],wrong[2]=wrong[2],wrong[1]
                elif change=='stock':
                    plane=next(p for p in wrong[0]['cases'][0]['planes'] if p['key']=='block_hidden')
                    plane['rows'][0]['relative_rmse']+=.01
                    plane.update(arithmetic.body.matrix_summary(plane['rows'],plane['limits']))
                elif change=='metric':wrong[2]['cases'][0]['planes'][0]['ratios'][0]=1.
                elif change=='marker':wrong[3]['text']='private'
                elif change=='wrong_digest':wrong[2]['cases'][0]['planes'][0]['native_sha256']='b'*64
                else:wrong[3]['cases'].pop()
                with self.subTest(change=change),self.assertRaises(ValueError):
                    arithmetic.verify_arms(wrong,ref,child)

    def test_prior_refuses_unrelated_same_input_artifact(self):
        prior=arithmetic.PRIOR
        rows={'example':dict(shape=[1,1],sha256='a'*64)}
        actual=dict(id=prior['run_id'],run_attempt=prior['run_attempt'],head_sha=prior['source_sha'],
                    event='workflow_dispatch',path=g.CALLER,status='completed',conclusion='success',
                    head_repository={'full_name':'SceneWorks/inference'})
        meta=dict(id=prior['artifact_id'],expired=False,workflow_run={'id':prior['run_id'],'head_sha':prior['source_sha']},
                  name=f"glimmer-nvfp4-draft-same-input-{prior['source_sha']}-{prior['run_id']}-1",
                  digest='sha256:'+'a'*64,size_in_bytes=10)
        with mock.patch.object(arithmetic,'STOCK_DIGEST',arithmetic.matrix_identity(rows)), \
                mock.patch.object(arithmetic.same,'authenticate_prior',return_value={'rows':rows}), \
                mock.patch.object(g.bf16_art,'api',side_effect=[actual,meta]):
            with self.assertRaisesRegex(ValueError,'wrong original guarded same-input'):
                arithmetic.authenticate_prior(request())

    def test_raw_scratch_refuses_foreign_member_and_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=root/'dense.short.block_hidden.f32le'
            data.write_bytes(bytes(16))
            (root/'native.json').write_text('{}')
            child=dict(rows={data.name:dict(shape=[2,2],sha256=arithmetic.digest(data))})
            self.assertEqual(arithmetic.check_raw(root,child),16)
            data.write_bytes(b'a'*16)
            with self.assertRaises(ValueError):
                arithmetic.check_raw(root,child)
            data.write_bytes(bytes(16))
            (root/'foreign.raw').write_bytes(b'private')
            with self.assertRaises(ValueError):
                arithmetic.check_raw(root,child)

    def test_published_archive_refuses_a_raw_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            document={arithmetic.FIELD:arithmetic.route('draft',request()),'request':request()}
            (out/'plan.json').write_bytes(arithmetic.canonical(document))
            rows=out/'rows';rows.mkdir()
            (rows/'native.json').write_text('{}')
            (rows/'packed.short.block_hidden.f32le').write_bytes(b'raw')
            with mock.patch.object(g,'reference_binding',return_value={}):
                with self.assertRaisesRegex(ValueError,'only child metadata'):
                    arithmetic.evidence(out,document,{}, {},arithmetic.digest(out/'plan.json'),[],{})


if __name__=='__main__':
    unittest.main()
