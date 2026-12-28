"""Tensor-free contract and scalar-only diagnostic witness tests."""
import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.ci import glimmer_native as g, glimmer_nvfp4_draft_components as c
from scripts.media_campaign_supervisor import canonical
from scripts.tests import test_glimmer_nvfp4_draft_parity as fixtures

FIRST,SECOND=c.POLICIES


def request(policy):
    value=fixtures.request(c.POLICIES[policy]['parity_policy'])
    value['policy']=policy
    return value


def packet(plane,visible,changed=False):
    if plane in c.CACHE:
        return dict(dtype='bf16',shape=[2*visible*128],block_sha256='a'*64,serial_sha256='b'*64 if changed else 'a'*64,
                    changed=int(changed))
    shape=[32,visible] if plane in ('scores','probabilities') else [c.WIDTHS[plane]]
    return dict(dtype='f32' if plane in c.F32 else 'bf16',shape=shape,block_sha256='a'*64,
                serial_sha256='b'*64 if changed else 'a'*64,changed=int(changed),max_abs=float(changed),
                rmse=1/math.sqrt(math.prod(shape)) if changed else 0.,first_changed=0 if changed else None,
                peak_index=0,block_at_peak=1.,serial_at_peak=0. if changed else 1.)


def fixture(output,policy):
    old_policy=c.POLICIES[policy]['parity_policy']
    doc,bindings,child=fixtures.child_fixture(output,old_policy)
    mode=doc['request']['mode'];gen=child['generation'];step=gen['steps'][0];base=step['base'];control=gen['control']
    # The new diagnostic fixes the actual original step to four rows. The
    # synthetic parity fixture simulates two proposals; extend only its unused
    # tail to make a three-proposal first-block metadata example.
    step['draft_ids']=step['draft_ids']+[6];step['considered_draft_ids']=step['considered_draft_ids']+[6]
    step['rows'].append(fixtures.row(base+3,7))
    control['serial_rows'].append(fixtures.row(base+3,7))
    gen['selected']['proposed_tokens']=gen['replay']['proposed_tokens']=3
    control['block_rows']=step['rows']
    control['block_cache']=fixtures.cache(base+4,mode,changed=7)
    control['serial_cache']=fixtures.cache(base+4,mode)
    previous=copy.deepcopy(child)
    for name in child['rows']:
        (output/name).unlink()
    child['rows']={}
    for arm in ('block','serial','ordinary'):
        control.pop(arm+'_file')
    doc['request']=request(policy);child['request']=doc['request'];doc.pop(c.parity.FIELD)
    doc[c.FIELD]=c.route('draft',doc['request'])
    observed=[];matched=[]
    for layer in (0,1):
        for row in range(4):
            visible=base+row+1
            planes={name:packet(name,visible,changed=layer==1 and row==0 and name=='scores') for name in c.ORDER}
            observed.append(dict(layer=layer,row=row,planes=planes))
            matched.append(dict(layer=layer,row=row,q_sha256=planes['q_rope']['block_sha256'],
                                visible_key_sha256=planes['cache_keys']['block_sha256'],visible_value_sha256=planes['cache_values']['block_sha256'],
                                future_nonzero=0,planes={name:copy.deepcopy(planes[name]) for name in c.ATTENTION}))
    control.update(components=observed,same_input_attention=matched,
                   component_capture_bytes=4*(2*sum(math.prod(v['shape']) for x in observed for v in x['planes'].values())+
                                               sum(math.prod(v['shape']) for x in matched for v in x['planes'].values())))
    return doc,bindings,child,previous


class NativeComponentMetadata(unittest.TestCase):
    def test_exact_standalone_route_and_no_ordinary_admission(self):
        for policy in (FIRST,SECOND):
            q=request(policy);proof,guard,runner=g.exact_request('draft',q,fixtures.SOURCE)
            self.assertEqual(proof['fqn'],'provider::glimmer::tests::glimmer_dflash_native_provider')
            self.assertEqual(g.quant_native.REGISTERED_CUDA_CARDS[guard['cudaDeviceUuid']],c.card(q))
            self.assertEqual(set(runner),{'self-hosted','windows','cuda','real-weights'})
            geometry=c.route('draft',q)
            self.assertEqual((geometry['layers'],geometry['focus_step'],geometry['depth'],geometry['max_new_tokens']),([0,1],0,3,24))
            self.assertIsNone(c.parity.route('draft',q))
            for changed in (dict(adapter_origin='nvfp4'),dict(mode='w4a16-bf16kv'),dict(draft_tier='bf16'),
                            dict(base_reference=fixtures.request(c.POLICIES[policy]['parity_policy'])['bf16_reference']),
                            dict(layer_residency='sequential')):
                with self.assertRaises(ValueError):g.exact_request('draft',dict(q,**changed),fixtures.SOURCE)
            doc=dict(request=q,**{c.FIELD:geometry})
            with self.assertRaisesRegex(ValueError,'cannot qualify'):g.verify_child('draft',doc,None,None,None,None,None)
            with self.assertRaisesRegex(ValueError,'cannot qualify'):g.verify_directory('draft',None,doc,None,1,1)

    def test_prior_identity_refuses_different_authenticated_archive(self):
        q=request(FIRST);prior=c.POLICIES[FIRST];coord=prior['coordinate'];run=coord['run_id'];source=coord['source_sha']
        actual=dict(id=run,run_attempt=1,head_sha=source,event='workflow_dispatch',path=g.CALLER,status='completed',
                    conclusion='success',head_repository={'full_name':'SceneWorks/inference'})
        meta=dict(id=coord['artifact_id'],expired=False,workflow_run=dict(id=run,head_sha=source),
                  name=f'glimmer-nvfp4-draft-parity-{source}-{run}-1',digest='sha256:'+'0'*64,size_in_bytes=100)
        with mock.patch.object(c.parity,'check_prior'),mock.patch.object(g.bf16_art,'api',side_effect=[actual,meta]):
            with self.assertRaisesRegex(ValueError,'original NVFP4 parity diagnostic Actions provenance'):
                c.authenticate_prior(q)

    def test_first_block_scalar_witness_refuses_context_and_foreign_planes(self):
        for policy in (FIRST,SECOND):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(c.parity.draft,'VOCAB',8):
                output=Path(folder); doc,bindings,child,previous=fixture(output,policy)
                def verify(value,prior=previous):
                    (output/'native.json').write_bytes(canonical(value))
                    return c.verify_child(doc,output,bindings,'c'*64,prior)
                result=verify(child)
                self.assertIs(result['accepted'],False)
                self.assertEqual(result['control']['comparisons'][4]['first_changed'],'scores')
                self.assertEqual(result['control']['comparisons'][4]['first_same_input_attention_change'],'scores')
                for mutation in ('runtime_text','cache_peak','foreign_plane','same_input_hash','visible_shape','row','scalar','scratch','accounting',
                                 'tap','future','history','prior','raw'):
                    value=copy.deepcopy(child);prior=copy.deepcopy(previous);control=value['generation']['control']
                    first=control['components'][0]['planes']; matched=control['same_input_attention'][0]
                    if mutation=='runtime_text':value['runtime']['text']='PRIVATE_MARKER'
                    elif mutation=='cache_peak':first['cache_keys']['block_at_peak']=1.
                    elif mutation=='foreign_plane':first['unknown']='PRIVATE_MARKER'
                    elif mutation=='same_input_hash':matched['planes']['scores']['block_sha256']='c'*64
                    elif mutation=='visible_shape':first['cache_keys']['shape']=[256]
                    elif mutation=='row':control['components'][0]['row']=1
                    elif mutation=='scalar':first['norm']['max_abs']=.5
                    elif mutation=='scratch':control['component_capture_bytes']=c.SCRATCH_BYTES+1
                    elif mutation=='accounting':control['component_capture_bytes']+=4
                    elif mutation=='tap':first['tap']['block_sha256']=first['tap']['serial_sha256']='f'*64
                    elif mutation=='future':matched['future_nonzero']=1
                    elif mutation=='history':control['clone_before'][0]['key_sha256']='f'*64
                    elif mutation=='prior':prior['generation']['steps'][0]['rows'][0]['sha256']='f'*64
                    elif mutation=='raw':(output/'cache.f32le').write_bytes(b'abc')
                    with self.assertRaises(ValueError,msg=mutation) as error:
                        verify(value,prior)
                    self.assertNotIn('PRIVATE_MARKER',str(error.exception))
                    if mutation=='raw':(output/'cache.f32le').unlink()
