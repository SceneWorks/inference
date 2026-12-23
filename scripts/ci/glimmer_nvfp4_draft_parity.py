"""Bounded NVFP4 target verification diagnostic. It never qualifies serving."""
from pathlib import Path
import hashlib
import heapq
import io
import math
import re
import zipfile

from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import glimmer_draft_reference_formats as draft
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-nvfp4-draft-parity-diagnostic-v1'
FIELD = 'nvfp4_draft_parity'
DEPTH = 3
MAX_TOKENS = 24
EXTRA_BYTES = 256 * 1024**2
CACHE_BYTES = 128 * 1024**2
LOGIT_BYTES = 3 * (DEPTH + 1) * draft.VOCAB * 4
ARCHIVE_BYTES = 32 * 1024**2


def coordinate(source, run, artifact, sha):
    return dict(source_sha=source, run_id=run, run_attempt=1, artifact_id=artifact, artifact_sha256=sha)


BF16 = coordinate('b8025f7f5ead38930859bd1f0ae575ce833af110', 51218531251, 17614912489,
                  '514acfe85f7710fb7de0cff2d810ecc099db6842194e04c2994722734c5ecfe5')
BASE_SOURCE = 'a4e510aa24d74e8b14cc9a9db7ab29c5624908ef'
DRAFT_SOURCE = 'bdac9ad52ce2cbd41e899c333a10598292b0b593'
FAILED_SOURCE = 'b3e43389e02d3091664df1f5dcae3fba2b888389'
POLICIES = {
    'glimmer-draft-native-nvfp4-parity-gpu0-v1': dict(
        card=0, mode='mixed-bf16kv', case='image', prompt_tokens=159,
        base_reference=coordinate(BASE_SOURCE, 51235997014, 17622429166,
                                  'ea0517da12c5110dd9811d2992151173c950f48bfae53136ae1dd08a4dd9d885'),
        draft_reference=coordinate(DRAFT_SOURCE, 51250649854, 17631319491,
                                   '22a7042f4ac8e824354fa020f7f609273b872a5e9cf6336606a9133c2dff0c04'),
        prior_failure=coordinate(FAILED_SOURCE, 51322152094, 17661290416,
                                 '3c624775a423e617b940d32f88ffb098b49b7f3e099f053d62e2ac4ddfd0948a')),
    'glimmer-draft-native-nvfp4-parity-gpu1-v1': dict(
        card=1, mode='mixed-nvfp4kv', case='short', prompt_tokens=156,
        base_reference=coordinate(BASE_SOURCE, 51236001333, 17621943393,
                                  '2c49b6ae8d939f66eb981124170a2562ecb0288b85fae94989ab0cf2eb3b8891'),
        draft_reference=coordinate(DRAFT_SOURCE, 51250654127, 17631037383,
                                   '0912b76e01f0680012bcb4402b6211a0cd7e19df717fda1dae623ac7bc871e2d'),
        prior_failure=coordinate(FAILED_SOURCE, 51322151917, 17661880079,
                                 '8faf0bf74e39cee57a058bc430bd774338fa338754ac9d5b1cbf457e254c53e5')),
}


def route(kind, request):
    policy = POLICIES.get(request['policy'])
    if policy is None:
        return None
    if (kind != 'draft' or request['selection'] != 'glimmer-draft-native'
            or (request['backend'], request['build'], request['mode'], request['draft_tier'])
            != ('candle-cuda', 'nvfp4', policy['mode'], 'nvfp4')
            or (request['layer_residency'], request['offload_policy']) != ('resident', 'resident')
            or any(request[k] is not None for k in ('adapter_origin', 'adapter_digest', 'adapter_reference', 'adapted_bf16_reference'))
            or request['bf16_reference'] != BF16
            or any(request[k] != policy[k] for k in ('base_reference', 'draft_reference'))):
        raise ValueError('NVFP4 draft parity diagnostic requires its exact original failure mode, source pairing and resident policy')
    case, = [value for value in raw.cases() if value['name'] == policy['case']]
    if len(case['input_ids']) != policy['prompt_tokens']:
        raise ValueError('wrong frozen NVFP4 diagnostic prompt geometry')
    return dict(case=policy['case'], mode=policy['mode'], depth=DEPTH, max_new_tokens=MAX_TOKENS)


def check_prior(request):
    """Authenticate the exact failed ordinary producer coordinate retained for this A/B."""
    from scripts.ci import glimmer_native as g

    prior = POLICIES[request['policy']]['prior_failure']
    source, run, attempt, aid = (prior[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    actual = g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta = g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','failure')
            or actual['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or meta['id'] != aid or meta['expired'] is not False or meta['workflow_run']['id'] != run
            or meta['workflow_run']['head_sha'] != source
            or meta['name'] != f'glimmer-draft-native-diagnostic-{source}-{run}-{attempt}'
            or meta['digest'] != 'sha256:'+prior['artifact_sha256']):
        raise ValueError('NVFP4 parity diagnostic does not bind its original failed ordinary producer')
    return prior


def exact_keys(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError('wrong NVFP4 parity '+label+' fields')


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def ids(value, low=0, high=MAX_TOKENS):
    return isinstance(value, list) and low <= len(value) <= high and all(integer(token,0,draft.VOCAB-1) for token in value)


def same_f32(value, expected):
    import struct

    if type(value) not in (int,float) or not math.isfinite(value):
        return False
    try:
        return struct.pack('<f',value) == struct.pack('<f',expected)
    except OverflowError:
        return False


def verify_cache(value, mode, positions):
    """Every live layer uses the exact BF16 or packed NVFP4 representation."""
    if not isinstance(value,list) or len(value)!=52 or not integer(positions,1,159+MAX_TOKENS+DEPTH):
        raise ValueError('wrong bounded NVFP4 parity cache positions or layer inventory')
    length=0
    for layer,entry in enumerate(value):
        exact_keys(entry, ('layer','key_shape','value_shape','key_sha256','value_sha256','key_dtype','value_dtype'), 'cache layer')
        packed=mode=='mixed-nvfp4kv' and layer%4==3
        dtype='u8' if packed else 'bf16'
        key_shape=[1,2,positions,128]
        value_shape=[1,2,positions,16 if packed else 128]
        if (entry['layer']!=layer or type(entry['layer']) is not int
                or entry['key_shape']!=key_shape or entry['value_shape']!=value_shape
                or any(type(n) is not int for key in ('key_shape','value_shape') for n in entry[key])
                or entry['key_dtype']!=dtype or entry['value_dtype']!=dtype
                or not all(sha(entry[k]) for k in ('key_sha256','value_sha256'))):
            raise ValueError('wrong NVFP4 parity cache storage shape, mode or hash')
        length+=(math.prod(key_shape)+math.prod(value_shape))*(1 if packed else 2)
    if length>CACHE_BYTES:
        raise ValueError('NVFP4 parity cache exceeds bounded clone size')
    return length


def verify_row(row, position):
    exact_keys(row, ('position','sha256','batched_argmax','ordinary_argmax','max_logit','second_logit','top_ids','top_values','layer_sha256'), 'predictor row')
    if (not integer(row['position'],position,position) or not sha(row['sha256'])
            or any(not integer(row[k],0,draft.VOCAB-1) for k in ('batched_argmax','ordinary_argmax'))
            or not ids(row['top_ids'],2,2) or len(set(row['top_ids']))!=2
            or not isinstance(row['top_values'],list) or len(row['top_values'])!=2
            or any(type(v) not in (float,int) or not math.isfinite(v) for v in row['top_values'])
            or row['top_values'][0]<row['top_values'][1]
            or row['top_values'][0]==row['top_values'][1] and row['top_ids'][0]>row['top_ids'][1]
            or not same_f32(row['max_logit'],row['top_values'][0]) or not same_f32(row['second_logit'],row['top_values'][1])):
        raise ValueError('wrong NVFP4 parity predictor row identity, top IDs or finite scores')
    layers=row['layer_sha256']
    if not isinstance(layers,list) or len(layers)!=52 or not all(sha(x) for x in layers):
        raise ValueError('wrong NVFP4 parity per-layer predictor digest inventory')


def row_values(path, rows):
    """Replay original bounded F32 logits, including both actual selector IDs and ties."""
    if path.stat().st_size!=4*len(rows)*draft.VOCAB:
        raise ValueError('wrong NVFP4 parity raw logit shape')
    values=[]
    with path.open('rb') as stream:
        for record in rows:
            payload=stream.read(4*draft.VOCAB)
            if hashlib.sha256(payload).hexdigest()!=record['sha256']:
                raise ValueError('NVFP4 parity raw predictor digest differs')
            row=raw.row(io.BytesIO(payload),draft.VOCAB)
            top=heapq.nlargest(2,range(draft.VOCAB),key=lambda i:(row[i],-i))
            if record['top_ids']!=top or any(not same_f32(value,row[token]) for token,value in zip(top,record['top_values'],strict=True)):
                raise ValueError('NVFP4 parity actual top-score witness differs from raw logits')
            scalar=dict(position=record['position'],top_ids=top,top_values=[row[i] for i in top],margin=row[top[0]]-row[top[1]])
            for kind in ('batched_argmax','ordinary_argmax'):
                token=record[kind]
                scalar[kind]=dict(id=token,score=row[token],maximal=row[token]==row[top[0]],stable=token==top[0])
            values.append((row,scalar))
    return values


RUN_KEYS = {'token_ids','finish_reason','done_events','prompt_tokens','generated_tokens','target_forwards','elapsed_ns','proposer',
            'proposed_tokens','accepted_tokens','verify_steps','prefix_hit_tokens','fallbacks','prompt_token_ids','adapter_digest',
            'requested_depth','effective_depth','requested_verify','effective_verify','draft_format','draft_precision','demoted_at','draft_forwards'}


def verify_run(run, prompt, generated, *, selected):
    exact_keys(run,RUN_KEYS,'generation summary')
    if (run['prompt_token_ids']!=prompt or run['token_ids']!=generated or not ids(generated,1,MAX_TOKENS)
            or not integer(run['prompt_tokens'],len(prompt),len(prompt))
            or not integer(run['generated_tokens'],len(generated),len(generated))
            or not integer(run['done_events'],1,1) or run['finish_reason'] not in ('stop','length')
            or run['finish_reason']=='length' and len(generated)!=MAX_TOKENS
            or not integer(run['elapsed_ns'],1,2**63-1) or not integer(run['target_forwards'],1,len(prompt)+MAX_TOKENS+DEPTH)
            or not integer(run['verify_steps'],0,MAX_TOKENS) or not integer(run['prefix_hit_tokens'],0,0)
            or run['adapter_digest'] is not None or run['demoted_at'] is not None
            or run['requested_verify']!='linear' or run['effective_verify']!='linear'
            or not isinstance(run['fallbacks'],list) or len(run['fallbacks'])>8
            or any(not isinstance(reason,str) or not reason or len(reason)>256 for reason in run['fallbacks'])):
        raise ValueError('wrong bounded actual NVFP4 parity generation observation')
    if selected:
        if (run['proposer']!='block_draft' or not integer(run['requested_depth'],DEPTH,DEPTH)
                or not integer(run['effective_depth'],DEPTH,DEPTH) or run['draft_format']!='dflash2'
                or run['draft_precision']!='nvfp4-w4a16' or not integer(run['draft_forwards'],1,MAX_TOKENS)
                or not integer(run['proposed_tokens'],1,MAX_TOKENS*DEPTH)
                or not integer(run['accepted_tokens'],0,min(run['proposed_tokens'],MAX_TOKENS))
                or run['verify_steps']==0):
            raise ValueError('NVFP4 parity diagnostic did not execute actual depth-three block draft')
    elif (run['proposer']!='none' or any(run[k] is not None for k in ('requested_depth','effective_depth','draft_format','draft_precision'))
            or any(not integer(run[k],0,0) for k in ('proposed_tokens','accepted_tokens','draft_forwards'))):
        raise ValueError('NVFP4 parity diagnostic ordinary control did not execute plain generation')


def verify_steps(steps, initial, generated, prompt, mode, *, selected):
    exact_keys(initial, ('row','token_id','target_after','cache'), 'initial decision')
    verify_row(initial['row'],len(prompt)-1)
    if (generated[0]!=initial['row']['ordinary_argmax'] or initial['token_id']!=generated[0]
            or not integer(initial['target_after'],len(prompt),len(prompt))):
        raise ValueError('NVFP4 parity initial generated token differs from ordinary row selection')
    verify_cache(initial['cache'],mode,len(prompt))
    if not isinstance(steps,list) or len(steps)>MAX_TOKENS-1:
        raise ValueError('wrong bounded NVFP4 parity verifier step inventory')
    history=[generated[0]]
    previous_cache=initial['cache']
    discontinuities=[]
    for index,step in enumerate(steps):
        exact_keys(step, ('base','history','draft_ids','considered_draft_ids','committed_ids','accepted','target_before','target_after','draft_before','draft_after','rows','cache_before','cache_after'), 'step')
        base=len(prompt)+len(history)-1
        proposed=step['draft_ids']; considered=step['considered_draft_ids']; committed=step['committed_ids']; accepted=step['accepted']
        if (step['history']!=history or not integer(step['base'],base,base) or not integer(step['target_before'],base,base)
                or not ids(proposed,0,DEPTH if selected else 0) or not ids(committed,1,DEPTH+1)
                or not ids(considered,0,len(proposed)) or proposed[:len(considered)]!=considered
                or not integer(accepted,0,len(considered)) or not isinstance(step['rows'],list)
                or len(step['rows'])!=len(proposed)+1 or not integer(step['target_after'],base+1+accepted,base+1+accepted)):
            raise ValueError('wrong NVFP4 parity positions, actual proposal or committed step extent')
        if selected:
            if step['draft_before']!=base or step['draft_after']!=step['target_after']:
                raise ValueError('NVFP4 parity target and draft cache positions differ')
        elif step['draft_before'] is not None or step['draft_after'] is not None:
            raise ValueError('ordinary NVFP4 parity step has a draft cache')
        verify_cache(step['cache_before'],mode,base)
        verify_cache(step['cache_after'],mode,step['target_after'])
        changed=changed_layers(previous_cache,step['cache_before'])
        if changed:
            discontinuities.append(dict(step=index,layers=changed))
        previous_cache=step['cache_after']
        for offset,row in enumerate(step['rows']):
            verify_row(row,base+offset)
        # All emitted tokens must come from the actual greedy selection; a
        # stop inside the final step may truncate the accepted sequence.
        target_key='batched_argmax' if selected and proposed else 'ordinary_argmax'
        chosen=[row[target_key] for row in step['rows']]
        expected_accept=next((r for r,t in enumerate(considered) if chosen[r]!=t),len(considered))
        expected_commit=considered[:expected_accept]+[chosen[expected_accept]]
        if accepted!=expected_accept or committed!=expected_commit[:len(committed)] or index+1<len(steps) and committed!=expected_commit:
            raise ValueError('NVFP4 parity step emission differs from actual verifier selection')
        history.extend(committed)
        if history[:len(generated)]!=generated[:len(history)] or index+1<len(steps) and len(history)>=len(generated):
            raise ValueError('NVFP4 parity step history differs from streamed committed tokens')
    if history[:len(generated)]!=generated or not 0<=len(history)-len(generated)<=DEPTH:
        raise ValueError('NVFP4 parity did not preserve exact generation emission order')
    return discontinuities


def changed_layers(left, right):
    return [layer for layer,(a,b) in enumerate(zip(left,right,strict=True)) if a!=b]


def first_difference(baseline, selected, steps):
    for index,(ordinary,observed) in enumerate(zip(baseline,selected)):
        if ordinary!=observed:
            if index==0:
                raise ValueError('NVFP4 parity changed the initial prefill decision before any target block')
            for step_index,step in enumerate(steps):
                before=len(step['history'])
                if before<=index<before+len(step['committed_ids']):
                    return dict(generated_index=index,ordinary_id=ordinary,selected_id=observed,
                                step=step_index,row=index-before)
            raise ValueError('NVFP4 parity first mismatch has no actual verifier step')
    if baseline!=selected:
        raise ValueError('NVFP4 parity stopped at a different length without a matched decision row')
    return None


def raw_inventory(control):
    if control is None:
        return {}
    names={'block':'parity.block.f32le','serial':'parity.serial.f32le','ordinary':'parity.ordinary.f32le'}
    inventory={}
    for arm,name in names.items():
        rows=control[arm+'_rows']
        if control[arm+'_file']!=name or not isinstance(rows,list) or not 1<=len(rows)<=DEPTH+1:
            raise ValueError('wrong bounded NVFP4 parity raw matrix filename or extent')
        inventory[name]=[len(rows),draft.VOCAB]
    if sum(4*math.prod(shape) for shape in inventory.values())>LOGIT_BYTES:
        raise ValueError('NVFP4 parity raw logits exceed the bounded three-arm extent')
    return inventory


def verify_control(control, difference, generation, output, mode):
    exact_keys(control, ('step','cache_before','clone_before','clone_after_rollback','snapshot_bytes','mirror_bytes',
                         'block_cache','serial_cache','block_rows','serial_rows','ordinary_rows',
                         'ordinary_file','block_file','serial_file'), 'same-cache control')
    step_index=difference['step']; mismatch=difference['row']
    selected=generation['steps'][step_index]
    before=selected['base']
    if (control['step']!=step_index or control['cache_before']!=selected['cache_before']
            or control['clone_before']!=control['cache_before'] or control['clone_after_rollback']!=control['clone_before']
            or control['block_rows']!=selected['rows'] or len(control['serial_rows'])!=len(selected['rows'])
            or len(control['ordinary_rows'])!=mismatch+1):
        raise ValueError('NVFP4 parity did not replay actual block with identical pre-step cache and exact rollback')
    snapshot=verify_cache(control['clone_before'],mode,before)
    if (not integer(control['snapshot_bytes'],snapshot,snapshot)
            or not integer(control['mirror_bytes'],snapshot,CACHE_BYTES-snapshot)):
        raise ValueError('NVFP4 parity trial snapshot and mirror exceed their bounded geometry')
    end=before+len(control['block_rows'])
    for key in ('block_cache','serial_cache'):
        verify_cache(control[key],mode,end)
    baseline={generation['baseline_initial']['row']['position']:generation['baseline_initial']['row']}
    for ordinary in generation['baseline_steps']:
        baseline[ordinary['rows'][0]['position']]=ordinary['rows'][0]
    expected=[baseline[before+r] for r in range(mismatch+1)]
    if control['ordinary_rows']!=expected:
        raise ValueError('NVFP4 parity ordinary predictor is not the actual same-history row')
    for r,row in enumerate(control['serial_rows']):
        verify_row(row,before+r)
    matrices={arm:row_values(output/control[arm+'_file'],control[arm+'_rows']) for arm in ('block','serial','ordinary')}
    comparisons=[]
    for r,((block,block_select),(serial,serial_select)) in enumerate(zip(matrices['block'],matrices['serial'],strict=True)):
        layer_changes=changed_layers(control['block_rows'][r]['layer_sha256'],control['serial_rows'][r]['layer_sha256'])
        result=dict(row=r,position=before+r,block=block_select,serial=serial_select,
                    block_vs_serial=dict(zip(raw.METRICS,raw.distances(block,serial)[0],strict=True)),
                    first_changed_layer=layer_changes[0] if layer_changes else None,
                    changed_layer_count=len(layer_changes))
        if r<=mismatch:
            ordinary,ordinary_select=matrices['ordinary'][r]
            result.update(ordinary=ordinary_select,
                          block_vs_ordinary=dict(zip(raw.METRICS,raw.distances(block,ordinary)[0],strict=True)),
                          serial_vs_ordinary=dict(zip(raw.METRICS,raw.distances(serial,ordinary)[0],strict=True)))
        comparisons.append(result)
    return dict(rows=comparisons,provisional_cache_changed_layers=changed_layers(control['block_cache'],control['serial_cache']))


def verify_child(document, output, bindings, plan_sha):
    from scripts.ci import glimmer_native as g

    request=document['request']; geometry=route('draft',request)
    if document.get(FIELD)!=geometry or geometry is None:
        raise ValueError('wrong exact NVFP4 parity diagnostic plan')
    child=raw.read_json(output/'native.json')
    expected=dict(schema='glimmer-draft-native-child-v1',request=request,source=document['source'],proof=document['proof'],
                  model=document['model'],plan_sha256=plan_sha,bindings=bindings,inputs={})
    if set(child)!=set(expected)|{'rows','runtime','generation'} or any(child[k]!=v for k,v in expected.items()):
        raise ValueError('NVFP4 parity child does not bind exact guarded source, plan and references')
    runtime=child['runtime']
    g.quant_native.verify_identity(document,runtime)
    g.verify_pair(document,runtime)
    if (runtime.get('parity_extra_bytes')!=EXTRA_BYTES or type(runtime['parity_extra_bytes']) is not int
            or runtime['host_required_bytes']+EXTRA_BYTES>document['policy']['childFootprintCapBytes']
            or runtime['device_required_bytes']+EXTRA_BYTES>document['policy']['childGpuCapBytes']):
        raise ValueError('NVFP4 parity snapshot does not fit the exact host/device guard')
    generation=child['generation']
    exact_keys(generation, ('accepted','case','prompt_token_ids','baseline_token_ids','selected_token_ids','baseline','selected','replay',
                            'baseline_initial','selected_initial','baseline_steps','steps','first_difference','control'), 'child generation')
    frozen,=[case for case in raw.cases() if case['name']==geometry['case']]
    prompt=frozen['input_ids']; mode=geometry['mode']; baseline=generation['baseline_token_ids']; selected=generation['selected_token_ids']
    if generation['accepted'] is not False or generation['case']!=geometry['case'] or generation['prompt_token_ids']!=prompt:
        raise ValueError('NVFP4 parity diagnostic used a different actual frozen prompt or acceptance state')
    verify_run(generation['baseline'],prompt,baseline,selected=False)
    verify_run(generation['selected'],prompt,selected,selected=True)
    continuity={arm:verify_steps(generation[steps],generation[initial],generated,prompt,mode,selected=is_selected)
                for arm,steps,initial,generated,is_selected in (('ordinary','baseline_steps','baseline_initial',baseline,False),
                                                                ('selected','steps','selected_initial',selected,True))}
    diagnostic_steps=generation['steps']; run=generation['selected']
    if (run['verify_steps']!=len(diagnostic_steps) or run['proposed_tokens']!=sum(len(step['considered_draft_ids']) for step in diagnostic_steps)
            or run['accepted_tokens']!=sum(step['accepted'] for step in diagnostic_steps)):
        raise ValueError('NVFP4 parity proposal, acceptance and verification counts differ from actual steps')
    difference=first_difference(baseline,selected,diagnostic_steps)
    if generation['first_difference']!=difference:
        raise ValueError('NVFP4 parity did not identify the first actual greedy token mismatch')
    control=generation['control']
    if difference is None:
        if control is not None or generation['replay'] is not None:
            raise ValueError('NVFP4 parity supplied foreign same-cache control without mismatch')
    else:
        replay=generation['replay']; verify_run(replay,prompt,selected,selected=True)
        if any(replay[k]!=run[k] for k in RUN_KEYS-{'elapsed_ns'}):
            raise ValueError('NVFP4 parity diagnostic control changed actual selected generation')
        if not isinstance(control,dict):
            raise ValueError('NVFP4 parity mismatch lacks the exact same-cache trial')
    inventory=raw_inventory(control)
    if set(child['rows'])!=set(inventory) or {path.name for path in output.iterdir()}!=set(inventory)|{'native.json'}:
        raise ValueError('unexpected NVFP4 parity raw witness files')
    for name,shape in inventory.items():
        path=output/name
        if (native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size!=4*math.prod(shape)
                or child['rows'][name]!=dict(shape=shape,sha256=digest(path))):
            raise ValueError('NVFP4 parity raw matrix differs from sealed native inventory')
    comparisons=verify_control(control,difference,generation,output,mode) if control is not None else None
    ordinary_cache={step['base']:step['cache_before'] for step in generation['baseline_steps']}
    matched=[]
    for index,step in enumerate(diagnostic_steps):
        if step['history']==baseline[:len(step['history'])] and step['base'] in ordinary_cache:
            matched.append(dict(step=index,base=step['base'],
                                changed_layers=changed_layers(step['cache_before'],ordinary_cache[step['base']])))
    return dict(accepted=False,case=geometry['case'],runtime=runtime,first_difference=difference,
                generation=dict(baseline_tokens=len(baseline),selected_tokens=len(selected),verified_steps=len(diagnostic_steps)),
                cache_discontinuities=continuity,matched_history_cache=matched,comparisons=comparisons)
