"""Frozen metadata, synthetic scalar-only comparisons and refusal checks."""
import copy
import unittest
from unittest import mock

from scripts.ci import glimmer_native as g, glimmer_mlx_q8_parity as q
from scripts.media_campaign_supervisor import canonical
from scripts.tests.test_glimmer_native import request

SHA = 'a'*64


def selected(paired):
    req = request('draft','mlx','mlx_q8','native-bf16kv',with_adapter=paired)
    req.update(policy=q.POLICY, bf16_reference=g.parity.BF16)
    def coord(run, artifact, digest, source='b44c730d7a52d4ab8de05535bfa2c7ad2fb15780'):
        return dict(source_sha=source,run_id=run,run_attempt=1,artifact_id=artifact,artifact_sha256=digest)
    req.update(base_reference=coord(51328014545,17662297490,'b5570148f12622b38a3d0bccbc7b766604e0a4507b870b1d561fb84cd18c5ae8'),
               draft_reference=coord(51328014974,17660588591,'2bb9778ca92e7a97478b69bf6f1c4ff5db8e0aa17638458d6ceb62a64af1a1db'))
    if paired:
        req.update(adapter_reference=coord(51333626167,17664206689,'6592d5e547868d84b66ca109b063e02c00e0bfc5ca300b991fbe22d2ea6d4f0a'),
                   adapted_bf16_reference=coord(51250596694,17628636202,'a3888a3fc9ed9d3116c324e786e5b6b6bc59af034ce898153a4333a92cfa4fbe',
                                                'bdac9ad52ce2cbd41e899c333a10598292b0b593'))
    return dict(request=req, mlx_q8_parity=q.route('draft',req))


def probe(pos, index):
    delta = dict(batch=SHA,serial=SHA,changed=0,max_abs=0.,rmse=0.)
    rows = [dict(position=pos+i,logits=delta,top_equal=True,
               batch_top_off=pos+i+1-q.PROMPT!=index,serial_top_off=pos+i+1-q.PROMPT!=index,
               batch_first_max=True,serial_first_max=True,batch_at_max=True,serial_at_max=True,
               batch_emitted=True if i==0 else None,serial_emitted=True if i==0 else None,batch_margin=1.,serial_margin=1.,taps=[delta]*5) for i in range(2)]
    return dict(base=pos,input_sha256=SHA,history_sha256=SHA,kv_sha256=SHA,
                batch_kv=SHA,serial_kv=SHA,cache_bytes=[32<<20]*3,rows=rows,kv=[[delta]*4 for _ in range(52)])


def video(paired):
    case, = [c for c in q.raw.cases() if c['name']=='video']
    prior=q.PRIOR[paired]
    index=prior['index']
    a,b=prior['counts']
    off=dict(count=a,sha256=prior['off'],target_forwards=a,verify_steps=0,pairs=0,proposed=0,accepted_tokens=0,
             incompatible_prefix=False,restored=False,hit=0,committed=None,steps=[],probes=[])
    def control(n, serial):
        end=q.PROMPT+n-1
        return dict(off,count=n,sha256=prior['off' if serial else 'batch'],target_forwards=(n-1)*(1+serial)+1,
                    verify_steps=(n-1)*(1+serial),pairs=n-1,proposed=n-1,incompatible_prefix=True,committed=[end]*3,
                    steps=[[x,x+1,x,x+1] for x in range(q.PROMPT,end)],
                    probes=[] if serial else [probe(q.PROMPT+i,index) for i in (0,index-2,index-1)])
    return dict(prompt_sha256=q.ids_hash(case['input_ids']),media_key_sha256=q.ids_hash(g.mlx_media_key(case,False)),
                shared_prefix_sha256=prior['shared'],off=off,batch=control(b,False),serial=control(a,True),
                stock_difference=index,serial_difference=None)


class Q8Parity(unittest.TestCase):
    def test_exact_cv_pairing_and_manual_nonadmission(self):
        for paired in (False,True):
            doc=selected(paired)
            req=doc['request']
            _, policy, runner=g.exact_request('draft',req,req['source_sha'])
            self.assertEqual(policy,g.quant_native.MLX_Q8_POLICY)
            self.assertEqual((policy['childFootprintCapBytes'], policy['hostFreeReserveBytes']), (66<<30,8<<30))
            self.assertIn('cv-validation',runner)
            for patch in (dict(backend='candle-cuda'),dict(build='int4'),dict(layer_residency='sequential'),
                          dict(mode='native-q4kv'),dict(base_reference=req['bf16_reference']),dict(draft_tier='int4'),
                          dict(adapter_digest='other'),dict(draft_reference=dict(req['draft_reference'],run_attempt=2))):
                with self.assertRaises(ValueError):
                    q.route('draft',dict(req,**patch))
            with self.assertRaisesRegex(ValueError,'cannot qualify'):
                g.verify_child('draft',doc,None,None,None,None,None)
            with self.assertRaisesRegex(ValueError,'cannot qualify'):
                g.verify_directory('draft',None,doc,None,1,1)
            with mock.patch.object(q.mlx,'failed_archive',return_value=({},dict(accepted=True),'')):
                with self.assertRaisesRegex(ValueError,'original MLX draft rejection'):
                    q.authenticate_prior(doc)

    def test_exact_stock_control_and_drift_probes(self):
        for paired in (False,True):
            doc=selected(paired)
            result=video(paired)
            prefixes=dict.fromkeys(range(150),SHA)
            decision=q.verify_video(doc,result,prefixes)
            self.assertEqual(decision['base'],q.PROMPT+q.PRIOR[paired]['index']-1)
            self.assertIs(decision['selector_discrepancy'],False)
            mismatch=copy.deepcopy(result)
            focus=mismatch['batch']['probes'][-1]['rows'][0]
            focus.update(batch_top_off=True,serial_top_off=True,batch_emitted=False,serial_emitted=False)
            self.assertIs(q.verify_video(doc,mismatch,prefixes)['selector_discrepancy'],True)
            self.assertLess(len(canonical(result)),512<<10)
            for change in (
                lambda v:v.update(stock_difference=0), lambda v:v['batch'].update(sha256=SHA),
                lambda v:v['off'].update(count=True), lambda v:v['serial'].update(verify_steps=0),
                lambda v:v['batch']['steps'][0].__setitem__(2,177), lambda v:v['batch']['probes'].pop(),
                lambda v:v['batch']['probes'][0]['rows'][0].update(top_equal=1),
                lambda v:v['batch'].update(proposed=1),
                lambda v:v['batch']['probes'][0]['rows'][1].update(batch_emitted=True),
                lambda v:v['batch']['probes'][0]['rows'][0].update(batch_first_max=False),
                lambda v:v['batch']['probes'][-1]['rows'][0].update(batch_top_off=True),
                lambda v:v['batch']['probes'][0]['rows'][1]['taps'].pop(),
                lambda v:v['batch']['probes'][1]['kv'].pop(),
                lambda v:v['batch']['probes'][1].update(history_sha256='f'*64),
                lambda v:v['batch']['probes'][1]['kv'][0][0].update(max_abs=float('nan')),
                lambda v:v['batch']['probes'][1]['kv'][0][0].update(text='do not echo private output'),
                lambda v:v['batch']['probes'][2]['cache_bytes'].__setitem__(0,(32<<20)+1),
            ):
                altered=copy.deepcopy(result)
                change(altered)
                with self.assertRaises(ValueError) as caught:
                    q.verify_video(doc,altered,prefixes)
                self.assertNotIn('do not echo',str(caught.exception))

    def test_runtime_guard_and_inventory(self):
        doc=selected(False)
        doc.update(model=dict(repo='test',revision='r',sha256={'config.json':SHA}),
                   draft=dict(revision='r',sha256={'model.safetensors':SHA}),adapter=None,
                   proof=dict(expected_devices=['mlx-metal']),policy=g.quant_native.MLX_Q8_POLICY)
        runtime=dict(build='mlx_q8',mode='native-bf16kv',repo='test',revision='r',config_sha256=SHA,
                     device='mlx-metal',local_kv='bf16',global_kv='bf16',activation='native',
                     layer_residency='resident',offload_policy='resident',load_required_bytes=(66<<30)-q.EXTRA_BYTES,
                     working_room_bytes=0,peak_allocated_bytes=1,settled_load_footprint_bytes=None,
                     draft_revision='r',draft_sha256=SHA,draft_precision='bf16',supports_lora_adapter=False,
                     bf16_transfer=None,adapter_transfer_refusal=None,adapter_digest=None,adapter_origin=None,adapter_base_revision=None)
        q.verify_runtime(doc,runtime)
        for change in (dict(working_room_bytes=1),dict(supports_lora_adapter=0),dict(adapter_digest='foreign'),
                       dict(draft_sha256='other'),dict(settled_load_footprint_bytes=0),dict(unknown='private')):
            with self.assertRaises(ValueError):
                q.verify_runtime(doc,dict(runtime,**change))
