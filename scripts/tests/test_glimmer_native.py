"""Tensor-free exact plan, raw witness, profile and receipt replay regressions."""
import copy
import hashlib
import io
import math
import re
import sys
from types import SimpleNamespace
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile
from unittest import mock

from scripts.ci import glimmer_native as controller
from scripts.ci import glimmer_draft_reference_formats as draft
from scripts.ci import glimmer_adapter_reference_formats as adapter
from scripts.ci import glimmer_adapter_reference as adapter_ref, glimmer_draft_reference as draft_ref
from scripts.ci import glimmer_quant_reference as quant_ref, glimmer_training_reference as training_ref

SOURCE='a'*40
COORD=dict(source_sha=SOURCE,run_id=1,run_attempt=1,artifact_id=2,artifact_sha256='b'*64)


def request(kind,backend,build,mode,with_draft=True,with_adapter=True):
    origin=adapter.ORIGINS[build]
    p='gpu0-v1' if backend=='candle-cuda' else 'mlx-nax-v1'
    return dict(selection=controller.selection(kind),source_sha=SOURCE,backend=backend,policy=controller.selection(kind)+'-'+p,
                build=build,mode=mode,download_missing=True,layer_residency='resident',offload_policy='resident',
                bf16_reference=COORD,base_reference=COORD,draft_tier=draft.DRAFT_PAIRING[build] if with_draft else None,
                draft_reference=COORD if with_draft else None,adapter_origin=origin if with_adapter else None,
                adapter_digest=adapter.FIXTURE_DIGESTS[origin] if with_adapter else None,adapter_reference=COORD if with_adapter else None,
                adapted_bf16_reference=COORD if with_adapter and build.endswith('_q8') else None)


def run(drafter=False, hit=0, prompt=20, ids=None, *, depth=3, adapter_digest=None):
    ids = [0]*prompt if ids is None else list(ids)
    return dict(token_ids=[0,1],text='ok',finish_reason='stop',done_events=1,prompt_tokens=len(ids),generated_tokens=2,
                target_forwards=2,elapsed_ns=1000,proposer='block_draft' if drafter else 'none',
                proposed_tokens=3 if drafter else 0,accepted_tokens=1 if drafter else 0,verify_steps=1 if drafter else 2,
                prefix_hit_tokens=hit,fallbacks=[],tool_calls=[],prompt_token_ids=ids,adapter_digest=adapter_digest,
                requested_depth=depth if drafter else None,effective_depth=depth if drafter else None,
                requested_verify='linear',effective_verify='linear',draft_format='dflash2' if drafter else None,
                draft_precision='bf16' if drafter else None,demoted_at=None,draft_forwards=1 if drafter else 0)


class NativeGlimmerMetadata(unittest.TestCase):
    def test_mlx_proof_caps_bind_exact_placements_and_components(self):
        for route in ('nax', 'nax-cv-validation'):
            for kind in controller.KINDS:
                prefix = f'{controller.selection(kind)}-mlx-{route}'
                for build in ('mlx_q8', 'int4'):
                    for mode in draft.TARGET_MODES[build]:
                        for combined in (False, True):
                            value = request(kind, 'mlx', build, mode, kind == 'draft' or combined,
                                            kind == 'adapter' or combined)
                            suffix, wrong, cap = (('-q8-resident-v3','-packed-resident-v1',66) if build=='mlx_q8'
                                                  else ('-packed-resident-v1','-q8-resident-v3',56))
                            value['policy'] = prefix + suffix
                            _, policy, runner = controller.exact_request(kind, value, SOURCE)
                            self.assertEqual(policy, dict(controller.quant_native.MLX_POLICY, childFootprintCapBytes=cap << 30))
                            self.assertEqual(runner, controller.exact_request(kind, dict(value, policy=prefix+'-v1'), SOURCE)[2])
                            if build == 'mlx_q8':
                                staged = dict(value, layer_residency='sequential', offload_policy='sequential',
                                              policy=prefix+'-q8-staged-v3')
                                _, staged_policy, route_labels = controller.exact_request(kind, staged, SOURCE)
                                self.assertEqual(route_labels, runner)
                                self.assertEqual(staged_policy, dict(controller.quant_native.MLX_STAGED_POLICY,
                                                                     childFootprintCapBytes=34 << 30))
                                with self.assertRaises(ValueError):
                                    controller.exact_request(kind, dict(staged, policy=prefix+'-staged-v1'), SOURCE)
                            for change in (dict(layer_residency='sequential'), dict(offload_policy='sequential'),
                                           dict(backend='candle-cuda'), dict(policy=prefix+wrong),
                                           dict(policy=prefix+'-bf16-adapter-v1')):
                                with self.assertRaises(ValueError):
                                    controller.exact_request(kind, dict(value, **change), SOURCE)
                dense = request(kind, 'mlx', 'bf16', 'native-bf16kv')
                with self.assertRaises(ValueError):
                    controller.exact_request(kind, dict(dense, policy=prefix+'-packed-resident-v1'), SOURCE)
                with self.assertRaises(ValueError):
                    controller.exact_request(kind, dict(dense, policy=prefix+'-bf16-adapter-v1', offload_policy='sequential'), SOURCE)
            value = request('adapter', 'mlx', 'bf16', 'native-bf16kv', with_draft=False)
            base = f'glimmer-adapter-native-mlx-{route}'
            value.update(policy=base+'-bf16-adapter-v1', offload_policy='sequential')
            _, policy, runner = controller.exact_request('adapter', value, SOURCE)
            limits = {controller.variants.FIELD: value['bf16_reference']}
            self.assertEqual(policy, controller.exact_request('adapter', value | limits, SOURCE)[1])
            self.assertEqual(policy, dict(controller.quant_native.MLX_POLICY, childFootprintCapBytes=70 << 30))
            self.assertEqual(runner, controller.exact_request('adapter', dict(value, policy=base+'-v1'), SOURCE)[2])
            for change in (dict(backend='candle-cuda'), dict(layer_residency='sequential'), dict(offload_policy='resident'),
                           dict(adapter_digest='sha256:'+'0'*64), dict(adapter_origin='int4'), dict(draft_reference=COORD)):
                with self.assertRaises(ValueError):
                    controller.exact_request('adapter', dict(value, **change), SOURCE)

    def test_image_diagnostic_is_bound_to_cv_bf16_and_cannot_pass_as_native(self):
        value=request('adapter','mlx','bf16','native-bf16kv',with_draft=False)
        value.update(policy=controller.image.POLICY,offload_policy='sequential')
        _,policy,runner=controller.exact_request('adapter',value,SOURCE)
        self.assertEqual(policy,controller.MLX_BF16_ADAPTER_POLICY)
        self.assertIn('cv-validation',runner)
        for change in (dict(build='mlx_q8'),dict(backend='candle-cuda'),dict(offload_policy='resident'),
                       dict(layer_residency='sequential'),dict(draft_tier='bf16',draft_reference=COORD),
                       dict(adapter_digest='sha256:'+'0'*64)):
            with self.assertRaises(ValueError):
                controller.exact_request('adapter',dict(value,**change),SOURCE)
        with self.assertRaisesRegex(ValueError,'cannot qualify'):
            controller.verify_child('adapter',dict(request=value),None,None,None,None,None)

    def test_image_diagnostic_requires_complete_bounded_scratch_and_immutable_rows(self):
        image=controller.image
        sizes=image.inventory()
        self.assertEqual((len(sizes),sum(sizes.values())),(210,7484928))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for key,size in sizes.items():
                path=root/key
                path.parent.mkdir(exist_ok=True,parents=True)
                with path.open('xb') as stream:
                    stream.truncate(size)
            image.check_files(root)
            (root/'native'/'tap25.f32le').write_bytes(b'x')
            with self.assertRaises(ValueError):
                image.check_files(root)
            reference=root/'primary'
            actual=root/'observed'
            reference.write_bytes(struct.pack('<4f',1,2,1,2))
            actual.write_bytes(struct.pack('<4f',1,2,1,3))
            record=dict(file='primary',shape=[2,2],dtype='f32le',sha256=controller.digest(reference),
                        limits=dict(max_abs=.5))
            bound=image.matrix(actual,root,record,[2,2])
            self.assertEqual((bound['rows'][1]['channel'],bound['rows'][1]['errors']['max_abs'],bound['limits']['max_abs']),(1,1.,.5))
            reference.write_bytes(actual.read_bytes())
            with self.assertRaises(ValueError):
                image.matrix(actual,root,record,[2,2])

    def test_bf16_draft_phase_policy_and_footprint(self):
        for route in ('nax', 'nax-cv-validation'):
            for kind,with_adapter in (('draft', False), ('draft', True), ('adapter', True)):
                prefix=f'{controller.selection(kind)}-mlx-{route}'
                value=request(kind,'mlx','bf16','native-bf16kv',with_adapter=with_adapter)
                value.update(policy=prefix+'-bf16-draft-v1',offload_policy='sequential')
                _,policy,runner=controller.exact_request(kind,value,SOURCE)
                self.assertEqual(policy,dict(controller.quant_native.MLX_POLICY,childFootprintCapBytes=75<<30))
                self.assertEqual(runner,controller.exact_request(kind,dict(value,policy=prefix+'-v1'),SOURCE)[2])
                for change in (dict(backend='candle-cuda'),dict(layer_residency='sequential'),
                               dict(offload_policy='resident'),dict(build='mlx_q8'),dict(draft_tier='int4'),
                               dict(draft_tier=None,draft_reference=None),dict(draft_reference=None),
                               dict(adapter_digest='sha256:'+'0'*64)):
                    with self.assertRaises(ValueError):
                        controller.exact_request(kind,dict(value,**change),SOURCE)
        doc=dict(request=value,draft=dict(revision='a',sha256={'model.safetensors':'b'}),adapter=dict(base_revision='c'))
        row=dict(token_ids=[],text='',finish_reason='',done_events=1,prompt_tokens=1,generated_tokens=1,target_forwards=1)
        runs=dict(greedy=[dict(selected=row)])
        runtime=dict(draft_revision='a',draft_sha256='b',draft_precision='bf16',adapter_digest=value['adapter_digest'],
                     adapter_origin='bf16',adapter_base_revision='c',bf16_transfer='qualified',adapter_transfer_refusal=None)
        with mock.patch.object(controller.quant_native,'verify_runtime'):
            for observed in (None,False,0,-1,63_066_205_569):
                with self.assertRaisesRegex(ValueError,'verified room'):
                    controller.verify_runtime(doc,dict(runtime,settled_load_footprint_bytes=observed),runs)
            controller.verify_runtime(doc,dict(runtime,settled_load_footprint_bytes=63_066_205_568),runs)
        proof=(controller.ROOT/'crates/llm/mlx-llm/src/provider/glimmer_proof.rs').read_text(encoding='utf-8')
        limit,=re.findall(r'BF16_DRAFT_SETTLED_MAX: u64 = ([0-9_]+);',proof)
        self.assertEqual(int(limit),controller.BF16_DRAFT_SETTLED_MAX)
        for name,policy in (('ADAPTER',controller.MLX_BF16_ADAPTER_POLICY),('DRAFT',controller.MLX_BF16_DRAFT_POLICY)):
            cap,=re.findall(rf'BF16_{name}_CAP: u64 = ([0-9]+) << 30;',proof)
            self.assertEqual(int(cap)<<30,policy['childFootprintCapBytes'])

    def test_exact_compositions_all_backend_tiers_modes_and_policies(self):
        total=0
        for build,backends in draft.PAIRINGS.items():
            for backend in backends:
                for mode in draft.TARGET_MODES[build]:
                    for kind in controller.KINDS:
                        for other in (False,True):
                            value=request(kind,backend,build,mode,kind=='draft' or other,kind=='adapter' or other)
                            if controller.layer_checked(value) and build=='nvfp4':
                                # The vision tower and the top token still need the v2 limits, so the plan needs them.
                                with self.assertRaisesRegex(ValueError,'v2 limits'):
                                    controller.exact_request(kind,value,SOURCE)
                                value['limits_reference']=COORD
                            proof,policy,runner=controller.exact_request(kind,value,SOURCE)
                            self.assertEqual(proof['backend'],backend)
                            self.assertTrue(runner)
                            policies=('gpu0-v1','gpu1-v1') if backend=='candle-cuda' else ('mlx-nax-v1','mlx-nax-cv-validation-v1')
                            for p in policies:
                                controller.exact_request(kind,dict(value,policy=controller.selection(kind)+'-'+p),SOURCE)
                                total+=1
        self.assertEqual(total,112)
        for kind in controller.KINDS:
            value=request(kind,'candle-cuda','candle_q8','w8a16-bf16kv')
            controller.exact_request(kind,value,SOURCE)
            for prior in ('native-bf16kv','w8a8-bf16kv'):
                with self.assertRaises(ValueError):
                    controller.exact_request(kind,dict(value,mode=prior),SOURCE)
        value=request('adapter','candle-cuda','int4','w4a16-bf16kv')
        for change in (dict(selection='glimmer-draft-native'),dict(draft_tier='bf16'),dict(adapter_origin='bf16'),
                       dict(adapter_digest=adapter.FIXTURE_DIGESTS['bf16']),dict(policy='glimmer-adapter-native-mlx-nax-v1'),
                       dict(adapted_bf16_reference=COORD),dict(adapter_reference=None),dict(download_missing=1),dict(extra=True)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                controller.exact_request('adapter',dict(value,**change),SOURCE)
        with self.assertRaises(ValueError):
            controller.exact_request('draft',request('draft','mlx','bf16','native-bf16kv',False,True),SOURCE)
        with self.assertRaises(ValueError):
            controller.exact_request('adapter',dict(request('adapter','mlx','mlx_q8','native-bf16kv'),adapted_bf16_reference=None),SOURCE)

    def test_the_q8_adapter_alone_can_run_with_the_kernels_of_an_older_mac(self):
        app=controller.app_build
        value=dict(request('adapter','mlx','mlx_q8','native-bf16kv',False),policy=app.OLDER_ADAPTER_POLICY)
        self.assertEqual(app.requested(value),'applegpu_g16s')
        normal=dict(value,policy='glimmer-adapter-native-mlx-nax-q8-resident-v3')
        self.assertIsNone(app.requested(normal))
        self.assertEqual(controller.exact_request('adapter',value,SOURCE),controller.exact_request('adapter',normal,SOURCE))
        for change in (dict(layer_residency='sequential'),dict(offload_policy='sequential'),
                       dict(draft_tier='bf16',draft_reference=COORD),dict(backend='candle-cuda',build='candle_q8',mode='w8a16-bf16kv'),
                       dict(build='bf16',adapted_bf16_reference=None)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                controller.exact_request('adapter',dict(value,**change),SOURCE)
        with self.assertRaises(ValueError):
            controller.exact_request('draft',dict(request('draft','mlx','mlx_q8','native-bf16kv',True,False),
                                                  policy=app.OLDER_ADAPTER_POLICY),SOURCE)
        # The replay reads the architecture from the request, so a normal log never passes for this one.
        proof,=[row for row in controller.registry('adapter') if row['backend']=='mlx']
        from scripts.tests import test_glimmer_app_build as lines
        for policy,architecture,passes in ((value,'applegpu_g16s',True),(value,None,False),(normal,None,True),(normal,'applegpu_g16s',False)):
            with tempfile.TemporaryDirectory() as temporary, mock.patch.object(controller.native,'verify_discovery',return_value=dict(executable='x',features=proof['cargo_features'])), \
                    mock.patch.object(controller.native,'verify_execution',return_value={}), mock.patch.object(controller,'assess_inputs',return_value={}), \
                    mock.patch.object(controller,'metadata_policy_payload'), mock.patch.multiple(controller.quant_native,verify_event_streams=mock.DEFAULT,
                    verify_process=mock.DEFAULT,verify_supervision=mock.DEFAULT):
                out=Path(temporary)
                for name,text in (('discovery.stdout',''),('body.stderr',''),('body.stdout','\n'.join(lines.lines(architecture=architecture)))):
                    (out/(name+'.log')).write_text(text,encoding='utf-8')
                receipt=dict(compiled=dict(executable='x',features=proof['cargo_features']),discovery_argv=controller.native.command(proof,True),
                             body_argv=['x',proof['fqn'],'--exact','--ignored','--nocapture','--test-threads=1'],executable_sha256='a'*64,
                             toolchain=dict(declaration_sha256='d'),build_preparation=lines.PREPARED,execution={},input_assessment={},discovery={},supervision={})
                def replay():
                    controller.replay_execution(out,dict(proof=proof,policy={},request=policy,native_files={'rust-toolchain.toml':'d'}),receipt)
                with self.subTest(policy=policy['policy'],architecture=architecture):
                    if passes:
                        replay()
                    else:
                        with self.assertRaisesRegex(ValueError,"exactly one|app's build"):
                            replay()

    def test_profiles_and_shared_request_discriminator(self):
        text=(controller.ROOT/controller.CALLER).read_text(encoding='utf-8')
        for kind in controller.KINDS:
            name=controller.selection(kind)
            expected=controller.caller_fragment(kind,text)
            self.assertEqual(expected['profile'],name)
            memory="        github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-memory-terminal' &&\n        format('inference-glimmer-memory-{0}-{1}', github.run_id, github.run_attempt) ||\n"
            self.assertEqual(1,text.count(memory))
            without_memory=text.replace(memory,"")
            self.assertEqual(expected,controller.caller_fragment(kind,without_memory))
            first="        github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-draft-native' &&"
            with self.assertRaises(ValueError):
                controller.caller_fragment(kind,without_memory.replace(first,memory+first))
            with self.assertRaises(ValueError):
                controller.caller_fragment(kind,text.replace("inputs.profile == '"+name+"'","inputs.profile == 'all'"))
            with self.assertRaises(ValueError):
                controller.caller_fragment(kind,text.replace('request: ${{ inputs.glimmer_qualification_request }}','request: ${{ inputs.glimmer_quant_native_request }}'))
            with self.assertRaises(ValueError):
                controller.caller_fragment(kind,text.replace('cancel-in-progress: false','cancel-in-progress: true'))
        for route in (quant_ref.caller_route_fragment,training_ref.caller_route,draft_ref.caller_fragment,adapter_ref.caller_route):
            before=route(text)
            changed=text.replace('glimmer-draft-native, glimmer-adapter-native, ','')
            self.assertEqual(before,route(changed))
        with tempfile.TemporaryDirectory() as temporary:
            event=Path(temporary)/'event.json';value=request('draft','mlx','bf16','native-bf16kv')
            ref='refs/heads/feature/sw-f411-glimmer-1-5'
            env=dict(GITHUB_ACTIONS='true',GITHUB_EVENT_NAME='workflow_dispatch',GITHUB_REPOSITORY='SceneWorks/inference',
                     GITHUB_SHA=SOURCE,GITHUB_WORKFLOW_SHA=SOURCE,GITHUB_REF=ref,GITHUB_WORKFLOW_REF=f'SceneWorks/inference/{controller.CALLER}@{ref}',GITHUB_EVENT_PATH=str(event))
            event.write_text(json.dumps(dict(inputs=dict(profile=controller.selection('draft'),glimmer_qualification_request=json.dumps(value)))), encoding='utf-8')
            controller.require_caller('draft',env,value,SOURCE)
            with self.assertRaises(ValueError): controller.require_caller('adapter',env,value,SOURCE)
            with self.assertRaises(ValueError): controller.require_caller('draft',dict(env,GITHUB_EVENT_NAME='push'),value,SOURCE)

    def test_plan_binds_full_shared_source_closure_objects(self):
        value=request('draft','mlx','bf16','native-bf16kv',True,False)
        paths=('Cargo.toml','Cargo.lock','vendor','crates','scripts',' .github'.strip())
        identity=dict(revision=SOURCE,tree='c'*40)
        shared=SimpleNamespace(SOURCE_CLOSURE_PATHS=paths,source_identity=mock.Mock(return_value=identity))
        read_text=Path.read_text
        caller=controller.ROOT/controller.CALLER
        def windows_read(path,encoding=None,**kwargs):
            return read_text(path,encoding=encoding or 'cp1252',**kwargs)
        def git(*args):
            if args==('rev-parse','HEAD'):return SOURCE
            if args[:3]==('ls-tree','HEAD','--'):return 'tree-object:'+args[3]
            raise AssertionError(args)
        with mock.patch.dict(sys.modules,{'scripts.ci.glimmer_source_closure':shared}),mock.patch.object(controller,'git',side_effect=git), \
                mock.patch.object(controller.native,'repository_identity',return_value=identity),mock.patch.object(controller,'metadata',return_value={}) as metadata, \
                mock.patch.object(controller.snapshots,'staged_model',return_value={}),mock.patch.object(controller,'digest',return_value='d'*64), \
                mock.patch.object(Path,'read_text',windows_read):
            planned=controller.plan('draft',value,SOURCE)
            metadata.assert_called_once_with(value,SOURCE,read_text(caller,encoding='utf-8'))
            shared.source_identity.assert_called_once_with(SOURCE,controller.ROOT)
            for path in paths:self.assertEqual(planned['native_files'][path+'#git-object'],'tree-object:'+path)
            # A receipt that waits for a step check also binds the code that lists its misses.
            for mode,bound in (('w4a8-q4kv',True),('w4a16-q4kv',False)):
                planned=controller.plan('draft',request('draft','candle-cuda','int4',mode,True,False),SOURCE)
                self.assertIs(set(controller.misses.SOURCES)<=set(planned['native_files']),bound)
            shared.source_identity.side_effect=ValueError('changed shared kernel or supervisor closure')
            with self.assertRaises(ValueError):controller.plan('draft',value,SOURCE,replay=True)

    def test_packed_base_recheck_binds_consumer_and_requires_fidelity(self):
        value=request('draft','mlx','mlx_q8','native-bf16kv',True,False)
        doc=dict(request=value,source=dict(revision='c'*40),draft=None,adapter=None)
        roots=dict(bf16_reference=Path('bf16'),base_reference=Path('base'))
        decision=dict(passed=True)
        with mock.patch.object(controller.bf16_art,'verify_directory',return_value='bf16'), \
                mock.patch.object(controller.quant_art,'verify_directory',return_value='packed') as verify, \
                mock.patch.object(controller.quant_art,'read_json',side_effect=lambda path:
                                  dict(request=value,bf16_fidelity_decision=decision)):
            self.assertEqual(controller.reference_binding(doc,roots)['base_receipt_sha256'],'packed')
            verify.assert_called_once_with(Path('base'),SOURCE,1,1,Path('bf16'),consumer='c'*40)
            decision['passed']=False
            with self.assertRaisesRegex(ValueError,'fidelity'):
                controller.reference_binding(doc,roots)

    def test_raw_matrix_inventory_requires_both_components_and_exact_axes(self):
        doc=dict(request=request('draft','mlx','bf16','native-bf16kv'),draft={},adapter={})
        values=controller.matrix_inventory(doc,2)
        self.assertEqual(values['short.actual_selector_axes.json'],[15,2,16])
        self.assertEqual(values['short.actual_selector_scores.f32le'],[15,256])
        self.assertEqual(values['sampled.selected.f32le'],[2,202048])
        self.assertIn('target.short.tap1.native.f32le',values)
        self.assertTrue(any(k.startswith('witness.') for k in values))
        plain=controller.matrix_inventory(dict(doc,draft=None,adapter=None),2)
        self.assertNotIn('short.actual_selector_axes.json',plain)
        self.assertNotIn('target.short.tap1.native.f32le',plain)
        with self.assertRaises(ValueError): controller.matrix_inventory(doc,65)

    def test_rejected_adapter_records_bounded_exact_row_errors_only_after_inventory_check(self):
        case=dict(name='short',input_ids=[1],forced_ids=[1,2],media=[])
        shapes={'tap1':[3,2],'tap49':[3,2]}
        inventory={f'target.short.{key}.native.f32le':shape for key,shape in shapes.items()}
        req=request('adapter','mlx','bf16','native-bf16kv',with_draft=False)
        doc=dict(request=req,draft=None,adapter={},source={},model={},proof={})
        with (tempfile.TemporaryDirectory() as folder,
              mock.patch.multiple(controller.quant_art,cases=lambda:[case],matrix_shapes=lambda _:shapes),
              mock.patch.multiple(controller.adapter_art,cases=lambda:[case],matrix_shapes=lambda _:shapes),
              mock.patch.object(controller,'matrix_inventory',return_value=inventory),
              mock.patch.object(controller,'expected_inputs',return_value={}),
              mock.patch.object(controller,'verify_runtime'),mock.patch.object(controller,'verify_generation')):
            oracle=Path(folder)
            output=oracle/'rows';output.mkdir()
            rows={};record={}
            for key,shape in shapes.items():
                for name in ('primary','shadow'):
                    values=struct.pack('<6f',1,2,1,2,1,2.125 if name=='shadow' else 2)
                    (oracle/f'short.{key}.{name}.f32le').write_bytes(values)
                record[key]=controller.adapter_art.matrix_record(oracle,req,case,key,shape,oracle,None)
                path=output/f'target.short.{key}.native.f32le'
                path.write_bytes(struct.pack('<6f',1,2,1,3,1,5))
                rows[path.name]=dict(shape=shape,sha256=controller.digest(path))
            controller.write(oracle/'manifest.json',dict(request=req,cases=[record]))
            controller.write(oracle/'receipt.json',dict(request=req,manifest_sha256=controller.digest(oracle/'manifest.json')))
            bindings=dict(adapter_reference_receipt_sha256=controller.digest(oracle/'receipt.json'))
            roots=dict(adapter_reference=oracle,base_reference=oracle,adapted_bf16_reference=None)
            controller.write(output/'native.json',dict(schema='glimmer-adapter-native-child-v1',request=req,
                source={},model={},proof={},plan_sha256='plan',bindings=bindings,inputs={},rows=rows,runtime={},
                generation=dict(sampled=dict(rows=1))))
            diagnostics={}
            def compare():
                return controller.verify_child('adapter',doc,output,roots,bindings,'plan',None,diagnostics=diagnostics)
            with mock.patch.object(controller.adapter_fmt,'witness_shapes',return_value={}):
                with self.assertRaisesRegex(ValueError,'exceeds independent bound') as failure:
                    compare()
            self.assertEqual([(entry['matrix'],entry['row'],entry['value'],entry['limits']) for entry in failure.exception.limit_misses
                              if entry['metric']=='max_abs'],[(key,row,value,dict(v1=.25)) for key in shapes for row,value in ((1,1.),(2,3.))])
            summary=diagnostics.pop('adapter_bound_failures')
            self.assertEqual(set(summary),{'short.tap1','short.tap49'})
            self.assertEqual(summary['short.tap1']['max_abs'],dict(first_row=1,first_observed=1.,limit=.25,
                                                                   worst_row=2,worst_observed=3.))
            self.assertIn('First short.tap1',failure.exception.__notes__[0])
            self.assertLess(len(json.dumps(summary,allow_nan=False)),64*1024)
            with mock.patch.object(controller,'adapter_bound_failures') as replay:
                with mock.patch.object(controller,'target_comparison'),mock.patch.object(controller,'compare_draft'):
                    compare()
                path.write_bytes(struct.pack('<6f',1,2,1,3,1,math.nan))
                with self.assertRaisesRegex(ValueError,'byte digest'):
                    compare()
                replay.assert_not_called()
            # An invalid subsequent matrix cannot replace the first failure or
            # publish a partial, non-finite summary.
            child=controller.quant_art.read_json(output/'native.json')
            child['rows'][path.name]['sha256']=controller.digest(path)
            (output/'native.json').write_bytes(controller.canonical(child))
            with self.assertRaisesRegex(ValueError,'exceeds independent bound') as failure:
                compare()
            self.assertIn('diagnostic unavailable',failure.exception.__notes__[0])
            self.assertEqual(diagnostics,{})

    def test_rejected_draft_lists_every_case_and_plane_and_keeps_timings(self):
        misses,art,fmt=controller.misses,controller.draft_art,controller.draft_fmt
        cases=[dict(name=name) for name in ('short','image')]
        shapes=dict(layer1_attn_post=[2,2],block_hidden=[1,2],candidate_ids=[1,2])
        source='a'*40
        req=dict(request('draft','candle-cuda','bf16','native-bf16kv',with_adapter=False),source_sha=source)
        doc=dict(request=req,draft={},adapter=None,source=dict(revision=source),model={},proof={})
        plan_sha=controller.hashlib.sha256(controller.canonical(doc)).hexdigest()
        inventory={f"{case['name']}.{key}.{'i32le' if key=='candidate_ids' else 'f32le'}":shape for case in cases for key,shape in shapes.items()}
        speed=dict(baseline=dict(elapsed_ns=900,generated_tokens=8),
                   selected=dict(elapsed_ns=400,generated_tokens=8,proposed_tokens=9,accepted_tokens=6))
        with (tempfile.TemporaryDirectory() as folder,
              mock.patch.multiple(fmt,CASES=cases,matrix_shapes=lambda _:shapes),
              mock.patch.multiple(controller.quant_art,cases=lambda:[],matrix_shapes=lambda _:{}),
              mock.patch.object(controller,'matrix_inventory',return_value=inventory),
              mock.patch.object(controller,'expected_inputs',return_value={}),
              mock.patch.object(controller,'verify_runtime'),mock.patch.object(controller,'verify_generation'),
              mock.patch.object(controller,'target_comparison')):
            root=Path(folder);oracle,output=root/'oracle',root/'rows'
            oracle.mkdir();output.mkdir()
            def compare_draft(*_):
                # The frozen comparison stops at the first plane and names no case.
                for case in cases:
                    for key in ('layer1_attn_post','block_hidden'):
                        name=art.matrix_file(case,key)
                        art.compare_native_matrix(oracle/name,output/name,shapes[key],key)
            def run(**changed):
                rows={}
                for name,shape in inventory.items():
                    values=[1.]*(shape[0]*shape[1])
                    (oracle/name).write_bytes(struct.pack(f'<{len(values)}f',*values))
                    values=changed.get(name.rsplit('.',1)[0].replace('.','_'),values)
                    (output/name).write_bytes(struct.pack(f'<{len(values)}f',*values))
                    rows[name]=dict(shape=shape,sha256=controller.digest(output/name))
                (output/'native.json').unlink(missing_ok=True)
                controller.write(output/'native.json',dict(schema='glimmer-draft-native-child-v1',request=req,source=doc['source'],model={},
                    proof={},plan_sha256=plan_sha,bindings={},inputs={},rows=rows,runtime={},generation=dict(sampled=dict(rows=1),speed=speed)))
                with mock.patch.object(controller,'compare_draft',side_effect=compare_draft):
                    return controller.verify_child('draft',doc,output,dict(draft_reference=oracle,bf16_reference=oracle),{},plan_sha,None)
            run()
            bad=dict(short_layer1_attn_post=[1.,1.,1.,3.],short_block_hidden=[5.,1.],image_layer1_attn_post=[3.,1.,1.,1.])
            with self.assertRaisesRegex(ValueError,'native DFlash2 layer1_attn_post exceeds') as failure:
                run(**bad)
            peaks=[(entry['case'],entry['matrix'],entry['row'],entry['value'],entry['limits']) for entry in failure.exception.limit_misses
                   if entry['metric']=='peak_relative_abs']
            limit=lambda key:dict(fixed=fmt.limits_for(key)['peak_relative_abs'])
            self.assertEqual(peaks,[('short','draft.layer1_attn_post',1,2.,limit('layer1_attn_post')),
                                    ('short','draft.block_hidden',0,4.,limit('block_hidden')),
                                    ('image','draft.layer1_attn_post',0,2.,limit('layer1_attn_post'))])
            coordinate=dict(source_sha=source,run_id=7,run_attempt=1)
            kept,small=root/'kept',root/'small'
            misses.retain(failure.exception,kept,output,doc,7,1)
            _,_,child=misses.verify_retained(kept,coordinate)
            self.assertEqual(child['generation']['speed'],speed)
            with mock.patch.dict(misses.MAX_BYTES,{'glimmer-draft-native':8}):
                misses.retain(failure.exception,small,output,doc,7,1)
            record=controller.quant_art.read_json(small/'misses.json')
            self.assertEqual((record['rows']['retained'],len(record['misses'])),(False,len(failure.exception.limit_misses)))
            # The timings and counts survive an oversized row set.
            self.assertEqual(record['generation']['speed'],speed)
            timing=kept/'rows/native.json'
            timing.write_text(timing.read_text(encoding='utf-8').replace('400','100'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'bytes changed'):
                misses.verify_retained(kept,coordinate)
            with self.assertRaises(ValueError) as failure:
                run(**dict(bad,image_layer1_attn_post=[3.,1.,1.,math.nan]))
            self.assertFalse(hasattr(failure.exception,'limit_misses'))

    def test_only_plain_step_checked_drafting_proofs_wait_for_a_step_receipt(self):
        limits={controller.variants.FIELD:COORD}
        scopes=[(backend,build,mode) for backend in ('mlx','candle-cuda') for build in ('bf16','mlx_q8' if backend=='mlx' else 'candle_q8','int4','nvfp4')
                for mode in draft.TARGET_MODES[build] if (backend,build)!=('mlx','nvfp4')]
        checked=0
        for kind,with_adapter in (('draft',False),('draft',True),('adapter',True)):
            for backend,build,mode in scopes:
                value=request(kind,backend,build,mode,with_draft=kind=='draft',with_adapter=with_adapter)
                if backend=='mlx' and build!='bf16':
                    value['policy']=value['policy'].removesuffix('-v1')+('-q8-resident-v3' if build=='mlx_q8' else '-packed-resident-v1')
                expected=(build,with_adapter)==('int4',False) and (
                    mode in ('w4a8-q4kv','w4a8-bf16kv') or (backend,mode) in (('mlx','w4a16-q4kv'),('mlx','w4a16-bf16kv')))
                with self.subTest(kind=kind,backend=backend,mode=mode,adapter=with_adapter):
                    self.assertIs(controller.step_checked(value),expected)
                    layers=controller.layer_checked(value)
                    controller.exact_request(kind,value|(limits if layers and build=='nvfp4' else {}),SOURCE)
                    receipt=self.receipt_acceptance(kind,value)
                    pending=dict(accepted=False,target_parity=False,
                                 whole_model_limits=controller.whole_model(value) if layers else dict(
                                     controller.quant_native.WHOLE_MODEL,requires='glimmer-w4a16-steps-v1' if 'w4a16' in mode else 'glimmer-w4a8-steps-v2'))
                    self.assertEqual({key:receipt[key] for key in pending if key in receipt},
                                     pending if expected or layers else dict(accepted=True,target_parity=True))
                    if expected:
                        checked+=1
                        self.assertIs(receipt['draft_parity'],True)
                        with self.assertRaisesRegex(ValueError,'takes no v2 limits'):
                            controller.exact_request(kind,value|limits,SOURCE)
        self.assertEqual(checked,6)

    def receipt_acceptance(self,kind,value):
        document=dict(request=value,source=dict(revision=SOURCE),model=dict(revision=SOURCE,sha256={'config.json':'c'*64}),
                      draft=dict(revision=SOURCE) if value['draft_tier'] else None,adapter=dict() if value['adapter_origin'] else None)
        result=dict(draft=[],generation=dict(rollback={}),target=dict(bf16_transfer='refused',transfer_parity=False))
        return controller.acceptance(kind,document,result,1,1,dict(actual_devices=['x'],body_completed=1))

    def test_rejected_adapter_plane_names_exact_witness_without_publishing_rows(self):
        target,planes=next(iter(adapter.witness_shapes().items()))
        plane='residual'
        shape=planes[plane]
        filename=controller.adapter_art.witness_file(target,plane)
        inventory={filename:shape}
        with (tempfile.TemporaryDirectory() as folder,
              mock.patch.object(controller.quant_art,'cases',return_value=[]),
              mock.patch.object(controller.adapter_fmt,'witness_shapes',return_value={target:{plane:shape}}),
              mock.patch.object(controller.adapter_art,'verify_witnesses',return_value={target:{}}),
              mock.patch.object(controller,'matrix_inventory',return_value=inventory),
              mock.patch.object(controller,'expected_inputs',return_value={}),
              mock.patch.object(controller,'verify_runtime'),mock.patch.object(controller,'verify_generation')):
            oracle=Path(folder)
            output=oracle/'rows';output.mkdir()
            reference,candidate=oracle/filename,output/filename
            reference.write_bytes(struct.pack('<f',1.)*shape[1])
            candidate.write_bytes(struct.pack('<f',1.5)*shape[1])
            rows={filename:dict(shape=shape,sha256=controller.digest(candidate))}
            record=dict(file=filename,shape=shape,sha256=controller.digest(reference))
            controller.write(oracle/'manifest.json',dict(witnesses={target:dict(planes={plane:record})}))
            controller.write(oracle/'receipt.json',dict(manifest_sha256=controller.digest(oracle/'manifest.json')))
            bindings=dict(adapter_reference_receipt_sha256=controller.digest(oracle/'receipt.json'))
            roots=dict(adapter_reference=oracle)
            for kind in ('adapter','draft'):
                req=request(kind,'candle-cuda','nvfp4','mixed-nvfp4kv',with_draft=kind=='draft')
                doc=dict(request=req,adapter=dict(origin='nvfp4'),source={},model={},proof={})
                (output/'native.json').write_bytes(controller.canonical(dict(schema=controller.selection(kind)+'-child-v1',request=req,
                    source={},model={},proof={},plan_sha256='plan',bindings=bindings,inputs={},rows=rows,runtime={},
                    generation=dict(sampled=dict(rows=1)))))
                def compare(diagnostics):
                    return controller.verify_child(kind,doc,output,roots,bindings,'plan',None,diagnostics=diagnostics)
                with mock.patch.object(controller,'adapter_witness_failure') as diagnostic:
                    with self.assertRaisesRegex(ValueError,'selector_hidden exceeds frozen') as failure:
                        compare(None)
                    original=str(failure.exception)
                    diagnostic.assert_not_called()
                diagnostics={}
                with self.assertRaisesRegex(ValueError,'selector_hidden exceeds frozen') as failure:
                    compare(diagnostics)
                self.assertEqual(str(failure.exception),original)
                observed=diagnostics['adapter_witness_failure']
                self.assertEqual(set(observed),{'target','plane','row','shape','metrics','reference_receipt_sha256',
                                                'reference_sha256','native_sha256'})
                self.assertEqual((observed['target'],observed['plane'],observed['row'],observed['shape']),
                                 (target,plane,0,shape))
                self.assertEqual(observed['metrics']['relative_rmse'],dict(observed=.5,limit=.1,ratio=5.))
                self.assertEqual(observed['reference_sha256'],record['sha256'])
                self.assertEqual(observed['native_sha256'],rows[filename]['sha256'])
                self.assertLess(len(json.dumps(observed,allow_nan=False)),2048)
                # Changed independent witness bytes must not permit diagnostic replay
                # or replace the primary comparator failure.
                reference.write_bytes(struct.pack('<f',.75)*shape[1])
                diagnostics={}
                with self.assertRaisesRegex(ValueError,'selector_hidden exceeds frozen') as failure:
                    compare(diagnostics)
                self.assertIn('diagnostic unavailable',failure.exception.__notes__[0])
                self.assertEqual(diagnostics,{})
                reference.write_bytes(struct.pack('<f',1.)*shape[1])
                receipt=oracle/'receipt.json'
                sealed=receipt.read_bytes()
                receipt.write_bytes(sealed+b' ')
                with self.assertRaisesRegex(ValueError,'selector_hidden exceeds frozen') as failure:
                    compare(diagnostics)
                self.assertEqual(str(failure.exception),original)
                self.assertEqual(diagnostics,{})
                receipt.write_bytes(sealed)
                with mock.patch.object(controller,'adapter_witness_failure',side_effect=RuntimeError):
                    with self.assertRaisesRegex(ValueError,'selector_hidden exceeds frozen') as failure:
                        compare(diagnostics)
                    self.assertEqual(str(failure.exception),original)
                    self.assertEqual(diagnostics,{})

    def test_actual_sampled_rows_reject_wrong_same_length_prompt_history_and_source(self):
        doc=dict(request=request('draft','mlx','bf16','native-bf16kv',True,False),draft={},adapter=None)
        prompt=[0]*20
        # Tiny raw arithmetic fixture, no model/model block execution.
        payload_rows=[[3.,2.,1.,0.],[2.,3.,1.,0.]]
        def records(sources):
            return [dict(position=19+i,history=[0,1][:i],token_id=i,
                         processed_logprob=math.log(controller.processed(row,keep_ties=True)[i]),source=source)
                    for i,(row,source) in enumerate(zip(payload_rows,sources,strict=True))]
        sampled=dict(baseline=run(),selected=run(True),policy=controller.SAMPLE_POLICY,prompt_token_ids=prompt,
                     committed_token_ids=[0,1],rows=2,distribution_path='actual_verify',
                     decision_rows=records(['initial_target','actual_verify']),baseline_rows=records(['ordinary_replay']*2))
        with tempfile.TemporaryDirectory() as temporary,mock.patch.object(draft,'VOCAB',4),mock.patch.object(controller.quant_art,'cases',return_value=[dict(name='short',input_ids=prompt)]):
            root=Path(temporary);payload=struct.pack('<8f',*(v for row in payload_rows for v in row))
            for label in ('baseline','selected'):(root/f'sampled.{label}.f32le').write_bytes(payload)
            actual=controller.sampled_comparison(doc,root,sampled)
            self.assertEqual(actual['errors']['js'],0.)
            self.assertEqual(actual['actual_verify_rows'],1)
            for change in ('same_length_prompt','both_wrong_same_length','teacher_forced_label','wrong_history','wrong_position','wrong_token','wrong_logprob','missing_verifier','non_neutral_penalty'):
                bad=copy.deepcopy(sampled)
                if change=='same_length_prompt':bad['selected']['prompt_token_ids']=[1]*20
                elif change=='both_wrong_same_length':
                    bad['selected']['prompt_token_ids']=bad['baseline']['prompt_token_ids']=bad['prompt_token_ids']=[1]*20
                elif change=='teacher_forced_label':bad['decision_rows'][1]['source']='ordinary_replay'
                elif change=='wrong_history':bad['decision_rows'][1]['history']=[1]
                elif change=='wrong_position':bad['decision_rows'][1]['position']=21
                elif change=='wrong_token':bad['decision_rows'][1]['token_id']=0
                elif change=='wrong_logprob':bad['decision_rows'][1]['processed_logprob']+=.5
                elif change=='missing_verifier':bad['decision_rows'].pop()
                else:bad['policy']=dict(bad['policy'],repetition_penalty=2.)
                with self.subTest(change=change),self.assertRaises(ValueError):controller.sampled_comparison(doc,root,bad)
            (root/'sampled.selected.f32le').write_bytes(struct.pack('<8f',-100.,3.,1.,0.,2.,3.,1.,0.))
            with self.assertRaises(ValueError):controller.sampled_comparison(doc,root,sampled)

    def test_mlx_sampled_rows_keep_tokens_tied_at_the_nucleus_edge(self):
        # Row 10 of MLX Q8 draft run 51605608552: its 66 largest logits in token order. Tokens 3096
        # and 22621 tie, and the first of them already reaches top-p. MLX kept both.
        row=[15.192173957824707,8.212428092956543,6.91068172454834,8.971837043762207,7.759133338928223,6.2992167472839355,
             6.255016803741455,8.212428092956543,7.71744441986084,7.842274188995361,12.101502418518066,5.78690242767334,
             6.431404113769531,9.47360897064209,7.125637054443359,13.5414400100708,13.326188087463379,10.644598960876465,
             8.615907669067383,6.953820705413818,6.343348026275635,6.255016803741455,6.255016803741455,8.615907669067383,
             7.039876461029053,6.780828475952148,9.320792198181152,8.048724174499512,7.168404579162598,8.334343910217285,
             7.591904640197754,17.58663558959961,9.282367706298828,10.78442668914795,6.2992167472839355,9.700182914733887,
             5.988409996032715,12.586992263793945,9.47360897064209,9.625014305114746,9.923547744750977,8.495739936828613,
             9.35912799835205,7.296257019042969,8.73531723022461,15.150541305541992,6.693897724151611,13.5414400100708,
             8.171624183654785,8.695598602294922,6.737399101257324,5.966085433959961,6.737399101257324,6.4753289222717285,
             6.953820705413818,13.646949768066406,9.39737606048584,6.953820705413818,5.899012565612793,7.082794189453125,
             10.36054515838623,5.899012565612793,8.932631492614746,8.575935363769531,7.082794189453125,7.633829116821289]
        first,second,token=15,47,31
        device,host=-0.20960476360817987,-0.1953071492133654
        ties,count=(controller.processed(row,keep_ties=keep) for keep in (True,False))
        self.assertEqual(ties.keys()-count.keys(),{second})
        self.assertIn(first,count)
        self.assertEqual(ties[first],ties[second])
        self.assertAlmostEqual(math.log(ties[token]),device,delta=1e-5)
        self.assertAlmostEqual(math.log(count[token]),host,delta=1e-5)
        # A tie at the top-k edge stays too; an untied row is the same under both rules.
        with mock.patch.dict(controller.SAMPLE_POLICY,top_k=2,top_p=1.):
            self.assertEqual(controller.processed([1.,0.,0.,-1.],keep_ties=True).keys(),{0,1,2})
            self.assertEqual(controller.processed([1.,0.,0.,-1.],keep_ties=False).keys(),{0,1})
        self.assertEqual(*(controller.processed([3.,2.,1.,0.],keep_ties=keep) for keep in (True,False)))

        prompt=[0]*20
        def compare(backend,build,mode,recorded,drawn=token):
            doc=dict(request=request('draft',backend,build,mode,True,False),draft={},adapter=None)
            entry=lambda source:dict(position=19,history=[],token_id=drawn,processed_logprob=recorded,source=source)
            def one(drafter):return dict(run(drafter),token_ids=[drawn],generated_tokens=1)
            sampled=dict(baseline=one(False),selected=one(True),policy=controller.SAMPLE_POLICY,prompt_token_ids=prompt,
                         committed_token_ids=[drawn],rows=1,distribution_path='actual_verify',
                         decision_rows=[entry('actual_verify')],baseline_rows=[entry('ordinary_replay')])
            with (tempfile.TemporaryDirectory() as temporary,mock.patch.object(draft,'VOCAB',len(row)),
                  mock.patch.object(controller,'verify_run',side_effect=lambda value,*_,**__:value),
                  mock.patch.object(controller.quant_art,'cases',return_value=[dict(name='short',input_ids=prompt)])):
                for label in ('baseline','selected'):
                    (Path(temporary)/f'sampled.{label}.f32le').write_bytes(struct.pack(f'<{len(row)}f',*row))
                return controller.sampled_comparison(doc,Path(temporary),sampled)
        mlx=('mlx','mlx_q8','native-mlx-q8');cuda=('candle-cuda','bf16','native-bf16kv')
        self.assertLess(compare(*mlx,device)['errors']['observed_logprob_abs'],1e-5)
        self.assertLess(compare(*cuda,host)['errors']['observed_logprob_abs'],1e-5)
        # Either sampler may draw the first tied token; only MLX's may draw the second.
        compare(*mlx,math.log(ties[second]),second)
        for arm,recorded,drawn,message in (
                (mlx,host,token,'logprob differs'),(cuda,device,token,'logprob differs'),
                (mlx,device-.002,token,'logprob differs'),(mlx,device+.002,token,'logprob differs'),
                (cuda,math.log(ties[second]),second,'outside'),(mlx,-5.,16,'outside')):
            with self.subTest(arm=arm,recorded=recorded,drawn=drawn),self.assertRaisesRegex(ValueError,message):
                compare(*arm,recorded,drawn)

    def test_every_mandatory_case_and_actual_cache_rollback_control(self):
        doc=dict(request=request('draft','mlx','bf16','native-bf16kv',True,False),draft={},adapter=None)
        frozen={case['name']:case for case in controller.quant_art.cases()}
        records=[]
        for case in controller.GREEDY_CASES:
            ids=frozen[case]['input_ids'];a,b=run(ids=ids),run(True,ids=ids)
            if case=='tool':a['tool_calls']=b['tool_calls']=[dict(name='test',arguments={})]
            if case=='schema':a['text']=b['text']='{"value":"OK"}'
            records.append(dict(case=case,baseline=a,selected=b))
        video=frozen['video'];raw=video['input_ids']
        key=controller.mlx_media_key(video,False);foreign_key=controller.mlx_media_key(video,True)
        boundary=controller.prefix_length(key,foreign_key)
        prefix=dict(case='video',cold=run(True,ids=raw),warm=run(True,hit=5,ids=raw),fresh=run(True,ids=raw),
                    foreign=run(True,ids=raw),foreign_fresh=run(True,ids=raw),cold_key=key,warm_key=key,fresh_key=key,
                    foreign_key=foreign_key,foreign_fresh_key=foreign_key,foreign_identity=controller.key_hash(foreign_key),
                    foreign_max_hit_tokens=boundary,active_adapter_key=None,foreign_adapter_key='foreign-adapter',foreign_adapter_hit_tokens=0)
        ids=frozen['short']['input_ids'];end=len(ids)+1
        rollback=dict(case='short',proposed=3,accepted=1,rejected=2,target_end=end,draft_end=end,draft_rows=min(end,2047),cached_generated_ids=[0],
                      rejected_step=dict(target_before=len(ids),draft_before=len(ids),target_after=end,draft_after=end,proposed=2,accepted=0,committed_ids=[0]),
                      restored_target_end=5,restored_draft_end=5,restored_draft_rows=5)
        generation=dict(greedy=records,sampled={},prefix=prefix,rollback=rollback,
                        cancellation=dict(status='cancelled',done_events=0,recovered=run(True,ids=ids),recovered_fresh=run(True,ids=ids)),
                        fallback=dict(requested='tree',actual='linear',reason='windowed tree unavailable'),speed=dict(baseline=run(ids=ids),selected=run(True,ids=ids)))
        with tempfile.TemporaryDirectory() as temporary,mock.patch.object(controller,'sampled_comparison',return_value={'actual_verify_rows':1}):
            root=Path(temporary)
            self.assertEqual(controller.verify_generation(doc,root,generation)['accepted_draft_tokens'],6)
            for case in ('image','video','tool','schema','long'):
                bad=copy.deepcopy(generation);row=next(x for x in bad['greedy'] if x['case']==case)
                row['selected']=dict(row['baseline'],fallbacks=['block draft fell back'])
                with self.subTest(case=case),self.assertRaises(ValueError):controller.verify_generation(doc,root,bad)
            for change in ('both_ends_advance','rejected_both_advance','false_boundary','false_media_hash','foreign_fresh_differs','recovery_differs','wrong_restored_length','wrong_adapter_namespace','demoted','wrong_depth'):
                bad=copy.deepcopy(generation)
                if change=='both_ends_advance':bad['rollback']['target_end']+=1;bad['rollback']['draft_end']+=1
                elif change=='rejected_both_advance':bad['rollback']['rejected_step']['target_after']+=1;bad['rollback']['rejected_step']['draft_after']+=1
                elif change=='false_boundary':bad['prefix']['foreign_max_hit_tokens']+=1
                elif change=='false_media_hash':bad['prefix']['foreign_key'][1]^=1
                elif change=='foreign_fresh_differs':bad['prefix']['foreign_fresh']['token_ids']=[1,0]
                elif change=='recovery_differs':bad['cancellation']['recovered_fresh']['token_ids']=[1,0]
                elif change=='wrong_restored_length':bad['rollback']['restored_draft_rows']+=1
                elif change=='wrong_adapter_namespace':bad['prefix']['foreign_adapter_key']=None
                elif change=='demoted':bad['greedy'][0]['selected']['demoted_at']=2
                else:bad['greedy'][0]['selected']['effective_depth']=1
                with self.subTest(change=change),self.assertRaises(ValueError):controller.verify_generation(doc,root,bad)

    def test_tiled_snapshots_need_a_warm_second_turn_equal_to_an_empty_cache(self):
        first,image=({case['name']:case['input_ids'] for case in controller.quant_art.cases()}[name] for name in ('window','image'))
        prompt=first[:2350]+image
        for build,mode in (('bf16','native-bf16kv'),('candle_q8','w8a16-bf16kv'),('int4','w4a8-q4kv'),('nvfp4','mixed-nvfp4kv')):
            doc=dict(request=request('draft','candle-cuda',build,mode,True,False),draft={},adapter=None)
            order=((None,False,0),('plain',False,2304),(None,True,0),('plain',True,0),('draft',False,2304),('draft',True,2304))
            tier=doc['request']['draft_tier'];precision=tier if tier=='bf16' else tier+'-w4a16'
            def entry(before,draft,hits):
                value=run(draft,hits,ids=prompt)
                if draft:value['draft_precision']=precision
                return dict(first=before,second=value,restored=[hits,hits,min(hits,2047)] if draft else None)
            turns=dict(case='window',runs=[entry(*row) for row in order],wave_token_ids=[0,1],wave_prompt_token_ids=prompt)
            self.assertEqual(controller.verify_second_turn(doc,turns),2304)
            plain=dict(doc,draft=None)
            self.assertEqual(controller.verify_second_turn(plain,dict(turns,runs=turns['runs'][:2])),2304)
            for change in ('tokens','not_reused','off_grid','undrafted_state_reused','wrong_draft_state','missing_run','wave_tokens','wave_prompt','no_image'):
                bad=copy.deepcopy(turns);rows=bad['runs']
                if change=='tokens':rows[5]['second']['token_ids']=[1,0]
                elif change=='not_reused':
                    for row in rows:
                        row['second']['prefix_hit_tokens']=0
                        if row['restored']:row['restored']=[0,0,0]
                elif change=='off_grid':
                    for i in (1,4,5):rows[i]['second']['prefix_hit_tokens']=2300
                    rows[5]['restored']=[2300,2300,2047]
                elif change=='undrafted_state_reused':rows[3]['second']['prefix_hit_tokens']=2304;rows[3]['restored']=[2304,2304,2047]
                elif change=='wrong_draft_state':rows[5]['restored'][1]-=256
                elif change=='missing_run':rows.pop(3)
                elif change=='wave_tokens':bad['wave_token_ids']=[1,0]
                elif change=='wave_prompt':bad['wave_prompt_token_ids']=prompt[:-1]
                else:
                    for row in rows:row['second']['prompt_token_ids']=[0 if t==200080 else t for t in prompt]
                    bad['wave_prompt_token_ids']=rows[0]['second']['prompt_token_ids']
                with self.subTest(build=build,change=change),self.assertRaises(ValueError):controller.verify_second_turn(doc,bad)
        # The image prompt has less than one tile of text, so its warm run reuses nothing.
        key=controller.candle_lookup_key(image);changed=[image[0]+1,*image[1:]];foreign_key=controller.candle_lookup_key(changed)
        def warm(hits,build,mode):
            doc=dict(request=request('draft','candle-cuda',build,mode,False,False),draft=None,adapter=None)
            value=dict(case='image',cold=run(ids=image),warm=run(hit=hits,ids=image),fresh=run(ids=image),foreign=run(ids=changed),foreign_fresh=run(ids=changed),
                       cold_key=key,warm_key=key,fresh_key=key,foreign_key=foreign_key,foreign_fresh_key=foreign_key,foreign_identity=controller.key_hash(foreign_key),
                       foreign_max_hit_tokens=0,active_adapter_key=None,foreign_adapter_key='foreign-adapter',foreign_adapter_hit_tokens=0)
            return controller.verify_prefix(doc,value)
        for build,mode in (('bf16','native-bf16kv'),('nvfp4','mixed-nvfp4kv')):
            self.assertEqual(warm(0,build,mode),0)
            with self.assertRaises(ValueError):warm(5,build,mode)
        for backend in ('candle-cuda','mlx'):
            self.assertEqual(controller.tiled_snapshots(dict(request=dict(backend=backend))),backend!='mlx')

    def test_layer_checked_mode_records_misses_but_keeps_exact_arithmetic_vision_and_top_tokens(self):
        req=dict(request('adapter','candle-cuda','nvfp4','mixed-bf16kv',with_draft=False),limits_reference=COORD)
        self.assertTrue(controller.layer_checked(req))
        for change in (dict(mode='mixed-nvfp4kv'),dict(adapter_origin=None),dict(draft_tier='bf16'),dict(backend='mlx'),dict(build='int4')):
            self.assertFalse(controller.layer_checked(dict(req,**change)),change)
        def grade(*rejected):
            return dict(v1=dict(accepted=False,rejected_by=['max_abs']),v2=dict(accepted=not rejected,rejected_by=list(rejected)))
        def compare(rows,witness=None,value=req):
            document=dict(request=value,adapter=dict(origin='nvfp4',bf16_origin_transfer='refused'),draft=None)
            def one(document,path,roots,case,key,limits):
                return dict(versions=rows.get(f'{case["name"]}.{key}',grade()))
            witnesses={name:{} for name in controller.adapter_fmt.witness_shapes()}
            with (mock.patch.object(controller,'versioned_rows',side_effect=one),
                  mock.patch.object(controller.variants,'require_bound'),
                  mock.patch.object(controller,'limit_misses',return_value=['recorded']) as misses,
                  mock.patch.object(controller.adapter_art,'verify_witnesses',side_effect=witness,return_value=witnesses) as exact,
                  mock.patch.object(controller.draft_art,'compare_native_matrix') as planes,
                  mock.patch.object(controller.adapter_art,'decisions',return_value=dict(adapted_bf16_fidelity=dict(passed=None)))):
                result=controller.target_comparison(document,Path('/x'),{'adapter_reference':Path('/r')},limits={})
                exact.assert_called_once()
                return result,misses,planes
        case=controller.quant_art.cases()[0]
        names=list(controller.target_shapes(dict(request=req,adapter={}),case))
        label=next(f'{c["name"]}.{key}' for c in controller.quant_art.cases()
                   for key in controller.target_shapes(dict(request=req,adapter={}),c) if key.startswith('tap'))
        result,misses,planes=compare({label:grade('max_abs','rms'),case['name']+'.logits':grade('cosine')})
        self.assertEqual(result['whole_model_misses'],['recorded'])
        misses.assert_called_once()
        planes.assert_not_called()
        # A plain whole-model miss still fails the other modes.
        with self.assertRaisesRegex(ValueError,'v2 limits'):
            compare({label:grade('max_abs')},value=dict(req,mode='mixed-nvfp4kv'))
        with self.assertRaises(ValueError):
            compare({case['name']+'.logits':grade('top_id')})
        vision=[f'{c["name"]}.{key}' for c in controller.quant_art.cases()
                for key in controller.target_shapes(dict(request=req,adapter={}),c) if key=='projection']
        self.assertTrue(vision,names)
        with self.assertRaises(ValueError):
            compare({vision[0]:grade('rms')})
        with self.assertRaisesRegex(ValueError,'exact adapter arithmetic'):
            compare({},witness=ValueError('exact adapter arithmetic'))

    def test_layer_checked_receipt_is_never_accepted_alone(self):
        def receipt(mode):
            req=request('adapter','candle-cuda','nvfp4',mode,with_draft=False)
            document=dict(request=req,model=dict(revision='c'*40,sha256={'config.json':'d'*64}),draft=None,adapter={},source=dict(revision=SOURCE))
            result=dict(target=dict(bf16_transfer='refused',transfer_parity=False))
            return controller.acceptance('adapter',document,result,7,1,dict(actual_devices=['candle-cuda'],body_completed=1))
        value=receipt('mixed-bf16kv')
        self.assertEqual((value['accepted'],value['target_parity'],value['whole_model_limits']),(False,False,controller.WHOLE_MODEL))
        value=receipt('mixed-nvfp4kv')
        self.assertEqual((value['accepted'],value['target_parity']),(True,True))
        self.assertNotIn('whole_model_limits',value)

    def test_archived_selector_rows_fail_closed(self):
        doc=dict(draft={'revision':'exact','sha256':{'model.safetensors':'c'*64}})
        bindings={'draft_reference_receipt_sha256':'d'*64}
        data=dict(draft=doc['draft'],reference_receipt_sha256='d'*64,rows=[dict(direction='predecessor',token=1,values=[1.,2.])])
        with tempfile.TemporaryDirectory() as temporary,mock.patch.object(draft,'RANK',2):
            path=Path(temporary)/'rows.json';path.write_text(json.dumps(data), encoding='utf-8')
            def open_books():return controller.ArchivedCodebooks(doc,bindings,path)
            books=open_books()
            with self.assertRaises(ValueError):books.finish()
            self.assertEqual(books.row('predecessor',1),[1.,2.]);books.finish()
            with self.assertRaises(ValueError):books.row('successor',1)
            wrong=copy.deepcopy(data);wrong['rows'][0]['values'][0]=1.00001;path.write_text(json.dumps(wrong), encoding='utf-8')
            with self.assertRaises(ValueError):open_books()

    def test_exact_native_reader_paths_include_selected_components(self):
        doc=dict(request=request('draft','mlx','bf16','native-bf16kv'),staged_model={'sha256':{'one.safetensors':'x'}},draft={},adapter={})
        paths=dict(model='/model',draft='/draft',adapter='/adapter')
        def receipt(role,*names):
            return dict(role=role,items=[dict(absolute_lexical_path=dict(display=name,os_encoded_hex=name.encode().hex())) for name in names])
        rows=[receipt('model-weights','/model/one.safetensors','/draft/model.safetensors','/adapter/adapter_model.safetensors'),
              receipt('tokenizer','/model/tokenizer.json'),receipt('artifact-input','/model/config.json','/draft/config.json')]
        controller.verify_loaded(doc,dict(actual_inputs=rows),paths)
        with self.assertRaises(ValueError):controller.verify_loaded(doc,dict(actual_inputs=rows[1:]),paths)
        bad=copy.deepcopy(rows);bad[0]['items'].pop()
        with self.assertRaises(ValueError):controller.verify_loaded(doc,dict(actual_inputs=bad),paths)


    def test_release_fetch_replays_actual_profile_and_composite_seal(self):
        """Synthetic archive metadata only: no execution or external requests."""
        document=dict(request=request('draft','mlx','bf16','native-bf16kv'),draft={'tier':'bf16'},adapter={'origin':'bf16'})
        receipt=dict(schema='glimmer-draft-receipt-v1',accepted=True,draft_parity=True,rollback=True,exact_base_reference=True,peft_parity=True)
        contents={'plan.json':json.dumps(document),'rows/native.json':'{}','receipt.json':json.dumps(receipt)}
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as archive:
            for name,value in contents.items():archive.writestr(name,value)
        data=stream.getvalue();co=dict(COORD,artifact_sha256=hashlib.sha256(data).hexdigest())
        run=dict(id=1,run_attempt=1,head_sha=SOURCE,event='workflow_dispatch',path=controller.CALLER,status='completed',conclusion='success',head_repository={'full_name':'SceneWorks/inference'})
        meta=dict(id=2,expired=False,workflow_run={'id':1,'head_sha':SOURCE},name=f'glimmer-draft-{SOURCE}-1-1',digest='sha256:'+co['artifact_sha256'])
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(controller,'git',return_value=SOURCE), \
                mock.patch.object(controller.native,'repository_identity'), mock.patch.object(controller.adapter_ctrl,'verify_ancestor'), \
                mock.patch.object(controller.bf16_art,'api',side_effect=(run,meta)), mock.patch.object(controller,'archive_bytes',return_value=data), \
                mock.patch.object(controller,'plan',return_value=document) as plan, \
                mock.patch.object(controller,'expected_names',return_value=set(contents)-{'receipt.json'}), \
                mock.patch.object(controller,'get_references',return_value=({},{})) as refs, \
                mock.patch.object(controller,'verify_directory',return_value=receipt) as replay:
            out=Path(temporary)/'verified'
            observed=controller.fetch_verified_receipt('adapter',co,out)
            self.assertEqual(observed,receipt)
            self.assertEqual((out/'receipt.json').read_bytes(),contents['receipt.json'].encode())
            plan.assert_called_once_with('draft',document['request'],SOURCE,replay=True)
            refs.assert_called_once()
            replay.assert_called_once_with('draft',out,document,{},1,1,None,None)
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(controller,'git',return_value=SOURCE), \
                mock.patch.object(controller.native,'repository_identity'), mock.patch.object(controller.adapter_ctrl,'verify_ancestor'), \
                mock.patch.object(controller.bf16_art,'api',side_effect=(run,meta)), mock.patch.object(controller,'archive_bytes',return_value=data), \
                mock.patch.object(controller,'plan',return_value=dict(document,adapter=None)), mock.patch.object(controller,'verify_directory') as replay:
            with self.assertRaisesRegex(ValueError,'standalone'):
                controller.fetch_verified_receipt('adapter',co,Path(temporary)/'refused')
            replay.assert_not_called()

if __name__=='__main__':
    unittest.main()
