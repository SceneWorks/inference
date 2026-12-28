"""Bounded CUDA target verification diagnostic. It never qualifies serving."""
from pathlib import Path
import hashlib
import heapq
import io
import json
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
SOURCES = ('scripts/ci/glimmer_nvfp4_draft_parity.py',
           'crates/llm/candle-llm/src/glimmer_parity.rs',
           'crates/llm/candle-llm/src/provider/glimmer/tests/native/parity.rs',
           'crates/llm/candle-llm/src/decode/engine.rs')


def coordinate(source, run, artifact, sha):
    return dict(source_sha=source, run_id=run, run_attempt=1, artifact_id=artifact, artifact_sha256=sha)


BF16 = coordinate('b8025f7f5ead38930859bd1f0ae575ce833af110', 51218531251, 17614912489,
                  '514acfe85f7710fb7de0cff2d810ecc099db6842194e04c2994722734c5ecfe5')
BASE_SOURCE = 'a4e510aa24d74e8b14cc9a9db7ab29c5624908ef'
DRAFT_SOURCE = 'bdac9ad52ce2cbd41e899c333a10598292b0b593'
FAILED_SOURCE = 'b3e43389e02d3091664df1f5dcae3fba2b888389'
W8_POLICY = 'glimmer-draft-native-w8a16-parity-gpu1-v1'
ADAPTED_POLICY = 'glimmer-draft-native-w8a16-adapted-parity-gpu0-v1'
ADAPTED_DIGEST = 'sha256:502883fbd922181f4c334a5e6fbb4c9993eea576f7ef16d3768ba0a36479ff57'
ADAPTED_ARCHIVE_BYTES = 22218
ADAPTED_UNACCEPTED = '5b5da67fd0e84b4316e5ca6bf5395292e8487cf1a603c7f72cf499c00125af40'
ADAPTED_STDERR = '04cf737b3b127de6db802b90b7fde1ccabfb5f6261c50e513a6a8899a5527083'
ADAPTED_FIRST87 = '1e555152a7167d61824ef8e3f3f30ca3604d71a448bd5dc8c5e48c4cb1ebb48f'
W8_FIELD = 'w8a16_draft_parity'
W8_MODE = 'w8a16-bf16kv'
W8_ARCHIVE_BYTES = 23704
W8_UNACCEPTED = 'f1f9e043ab4ef06800a30543b52024c3b9e09f603af30413829af0ddbef074c7'
W8_STDERR = '0faded0d4b134b601469883550041351eafaefe50ef67c825df627913136035b'
W8_SOURCE = '5f0d71480ea49515ab3dafd0852c673e16a7c143'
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
    W8_POLICY: dict(
        card=1, mode=W8_MODE, case='image', prompt_tokens=159,
        base_reference=coordinate(W8_SOURCE, 51310186123, 17653910369,
                                  '64a29cc9e190ed53ab9f46311fc8346158306ec664616af79fcb28643cde87b1'),
        draft_reference=coordinate(W8_SOURCE, 51310185771, 17652892682,
                                   '2eb2b85844b1b849fe45755fe25cfdbccf825a4d0e762ed57672aeab3503721d'),
        prior_failure=coordinate('31d4c63314ec3805638a58a6a3c802c3b33647d3', 51380198161, 17683676476,
                                 'dd3ef0b78ce8f9a68b0d47c022476f5d657a7b8a1534a8c45d92fe5df7d39e50')),
}
POLICIES[ADAPTED_POLICY] = dict(
    POLICIES[W8_POLICY], card=0,
    prior_failure=coordinate('31d4c63314ec3805638a58a6a3c802c3b33647d3', 51380507209, 17688327578,
                             'dd5043a9fdad2c062690f9bd021959cfb31d89cdbe97cdd8e6774b943bfd6256'),
    adapter_origin='bf16', adapter_digest=ADAPTED_DIGEST,
    adapter_reference=coordinate(W8_SOURCE, 51311637970, 17654098348,
                                 'c1a4f1a520a4d914623e2c9de59058efed333848fb66a5419198163b52c5a00b'),
    adapted_bf16_reference=coordinate(DRAFT_SOURCE, 51250596694, 17628636202,
                                      'a3888a3fc9ed9d3116c324e786e5b6b6bc59af034ce898153a4333a92cfa4fbe'))

# Frozen public image case, failed ordinary producer's body.stderr.log,
# left/right token arrays through the first mismatch. Never feed these to the model.
W8_HISTORY = [328, 19669, 200023, 51212, 544, 26, 8198, 38, 3437, 43, 110144, 1933, 77414, 6954, 43,
              97147, 18572, 100585, 43, 8198, 5689, 2233, 3437, 64936, 43, 29017, 25256, 38, 11680, 262]


def verify_w8_prefix(ordinary, selected, *, adapted=False):
    if adapted:
        if (not ids(ordinary,87,91) or not ids(selected,87,91) or ordinary[:86]!=selected[:86]
                or (ordinary[86],selected[86])!=(14926,196506)
                or hashlib.sha256(canonical([ordinary[:87],selected[:87]])).hexdigest()!=ADAPTED_FIRST87):
            raise ValueError('adapted W8A16 parity did not reproduce both original image histories through the first mismatch')
        return
    if (not ids(ordinary,31,token_limit(W8_MODE)) or not ids(selected,31,token_limit(W8_MODE))
            or ordinary[:31]!=W8_HISTORY+[63798] or selected[:31]!=W8_HISTORY+[6954]):
        raise ValueError('W8A16 parity did not reproduce both original image histories through the first mismatch')


def field(request):
    return W8_FIELD if request['policy'] in (W8_POLICY,ADAPTED_POLICY) else FIELD


def active(document):
    return FIELD in document or W8_FIELD in document


def schema(document):
    return 'glimmer-w8a16-draft-parity-diagnostic-v1' if W8_FIELD in document else SCHEMA


def token_limit(mode, adapted=False):
    if adapted:
        if mode!=W8_MODE:
            raise ValueError('only W8A16 exposes the exact adapted CUDA parity profile')
        return 91
    return 40 if mode==W8_MODE else MAX_TOKENS


def route(kind, request):
    policy = POLICIES.get(request['policy'])
    if policy is None:
        return None
    w8 = policy['mode']==W8_MODE
    build, tier = ('candle_q8', 'bf16') if w8 else ('nvfp4', 'nvfp4')
    if (kind != 'draft' or request['selection'] != 'glimmer-draft-native'
            or (request['backend'], request['build'], request['mode'], request['draft_tier'])
            != ('candle-cuda', build, policy['mode'], tier)
            or (request['layer_residency'], request['offload_policy']) != ('resident', 'resident')
            or any(request[k]!=policy.get(k) for k in ('adapter_origin', 'adapter_digest', 'adapter_reference', 'adapted_bf16_reference'))
            or request['bf16_reference'] != BF16
            or any(request[k] != policy[k] for k in ('base_reference', 'draft_reference'))):
        raise ValueError(('W8A16' if w8 else 'NVFP4')+' draft parity diagnostic requires its exact original failure mode, source pairing and resident policy')
    case, = [value for value in raw.cases() if value['name'] == policy['case']]
    if len(case['input_ids']) != policy['prompt_tokens']:
        raise ValueError('wrong frozen CUDA diagnostic prompt geometry')
    return dict(case=policy['case'], mode=policy['mode'], depth=DEPTH, max_new_tokens=token_limit(policy['mode'], request['policy']==ADAPTED_POLICY))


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
        raise ValueError('CUDA parity diagnostic does not bind its original failed ordinary producer')
    if request['policy'] in (W8_POLICY,ADAPTED_POLICY):
        adapted=request['policy']==ADAPTED_POLICY
        size=ADAPTED_ARCHIVE_BYTES if adapted else W8_ARCHIVE_BYTES
        if not integer(meta['size_in_bytes'],size,size):
            raise ValueError('wrong W8A16 failure archive size')
        return w8_prior(prior,g.archive_bytes(aid,limit=size),adapted=adapted)
    return prior


def w8_prior(prior,data,*,adapted=False):
    from scripts.ci import glimmer_native as g

    size=ADAPTED_ARCHIVE_BYTES if adapted else W8_ARCHIVE_BYTES
    packet_sha=ADAPTED_UNACCEPTED if adapted else W8_UNACCEPTED
    stderr_sha=ADAPTED_STDERR if adapted else W8_STDERR
    card=POLICIES[ADAPTED_POLICY if adapted else W8_POLICY]['card']
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=prior['artifact_sha256']:
        raise ValueError('wrong W8A16 failure archive digest or extent')
    names=(g.BASE_OUTPUTS-{'plan.json','rows/native.json'})|{'unaccepted.json','unaccepted.json.sha256'}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist()
        if (len(entries)!=len(names) or set(archive.namelist())!=names or sum(e.file_size for e in entries)>512*1024
                or archive.getinfo('unaccepted.json').file_size>4096 or archive.getinfo('unaccepted.json.sha256').file_size>128
                or archive.getinfo('body.stderr.log').file_size>16*1024):
            raise ValueError('unexpected W8A16 failure inventory or extent')
        packet=archive.read('unaccepted.json')
        seal=archive.read('unaccepted.json.sha256')
        stderr=archive.read('body.stderr.log')
    if (hashlib.sha256(packet).hexdigest()!=packet_sha or seal!=f'{packet_sha}  unaccepted.json\r\n'.encode()
            or hashlib.sha256(stderr).hexdigest()!=stderr_sha):
        raise ValueError('wrong sealed W8A16 failure record or stderr digest')
    record=json.loads(packet)
    coordinate=f"{prior['source_sha']}/{prior['run_id']}/{prior['run_attempt']}"
    if (record.get('accepted') is not False or record.get('coordinate')!=coordinate
            or record.get('kind')!='glimmer-draft-native' or record.get('outcome')!='failed'
            or record.get('reason')!='child-exit' or record.get('detail')!='child exited with status 101'
            or record['admission']['cudaDeviceUuid']!=g.quant_native.POLICIES[f'glimmer-quant-native-gpu{card}-v1']['cudaDeviceUuid']):
        raise ValueError('wrong W8A16 failed child identity')
    key='first87_sha256' if adapted else 'first31_sha256'
    return dict(coordinate=prior,unaccepted_sha256=packet_sha,stderr_sha256=stderr_sha,
                **{key:w8_assertion(stderr,adapted=adapted)})


def w8_assertion(stderr,*,adapted=False):
    lines=stderr.decode('utf-8').splitlines()
    header=r"thread 'provider::glimmer::tests::glimmer_dflash_native_provider' \([1-9][0-9]*\) panicked at "
    location=r"crates\llm\candle-llm\src\provider\glimmer\tests\native.rs:675:9:"
    if (len(lines)!=6 or lines[0] or not re.fullmatch(header+re.escape(location),lines[1])
            or lines[2]!='assertion `left == right` failed: image'
            or lines[5]!='note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace'):
        raise ValueError('wrong W8A16 failed image assertion')
    prefixes=[]
    left,right,through=(352,414,87) if adapted else (398,380,31)
    for line,header,size in ((lines[3],'  left: Array [',left),(lines[4],' right: Array [',right)):
        if not line.startswith(header) or not line.endswith(']'):
            raise ValueError('wrong W8A16 greedy token array')
        values=line[len(header):-1].split(', ')
        if len(values)!=size or any(not re.fullmatch(r'Number\((?:0|[1-9][0-9]{0,5})\)',v) for v in values):
            raise ValueError('wrong W8A16 greedy token array syntax or length')
        tokens=[int(v[7:-1]) for v in values]
        if not ids(tokens,size,size):
            raise ValueError('W8A16 greedy token outside vocabulary')
        prefixes.append(tokens[:through])
    verify_w8_prefix(*prefixes,adapted=adapted)
    return hashlib.sha256(canonical(prefixes)).hexdigest()


def exact_keys(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError('wrong CUDA parity '+label+' fields')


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


def verify_cache(value, mode, positions, *, adapted=False):
    """Every live layer uses the exact BF16 or packed NVFP4 representation."""
    if not isinstance(value,list) or len(value)!=52 or not integer(positions,1,159+token_limit(mode,adapted)+DEPTH):
        raise ValueError('wrong bounded CUDA parity cache positions or layer inventory')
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
            raise ValueError('wrong CUDA parity cache storage shape, mode or hash')
        length+=(math.prod(key_shape)+math.prod(value_shape))*(1 if packed else 2)
    if length>CACHE_BYTES:
        raise ValueError('CUDA parity cache exceeds bounded clone size')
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
        raise ValueError('wrong CUDA parity predictor row identity, top IDs or finite scores')
    layers=row['layer_sha256']
    if not isinstance(layers,list) or len(layers)!=52 or not all(sha(x) for x in layers):
        raise ValueError('wrong CUDA parity per-layer predictor digest inventory')


def row_values(path, rows):
    """Replay original bounded F32 logits, including both actual selector IDs and ties."""
    if path.stat().st_size!=4*len(rows)*draft.VOCAB:
        raise ValueError('wrong CUDA parity raw logit shape')
    values=[]
    with path.open('rb') as stream:
        for record in rows:
            payload=stream.read(4*draft.VOCAB)
            if hashlib.sha256(payload).hexdigest()!=record['sha256']:
                raise ValueError('CUDA parity raw predictor digest differs')
            row=raw.row(io.BytesIO(payload),draft.VOCAB)
            top=heapq.nlargest(2,range(draft.VOCAB),key=lambda i:(row[i],-i))
            if record['top_ids']!=top or any(not same_f32(value,row[token]) for token,value in zip(top,record['top_values'],strict=True)):
                raise ValueError('CUDA parity actual top-score witness differs from raw logits')
            scalar=dict(position=record['position'],top_ids=top,top_values=[row[i] for i in top],margin=row[top[0]]-row[top[1]])
            for kind in ('batched_argmax','ordinary_argmax'):
                token=record[kind]
                if row[token]!=row[top[0]]:
                    raise ValueError('CUDA parity actual device selector did not choose a maximal raw score')
                scalar[kind]=dict(id=token,score=row[token],maximal=row[token]==row[top[0]],stable=token==top[0])
            values.append((row,scalar))
    return values


RUN_KEYS = {'token_ids','finish_reason','done_events','prompt_tokens','generated_tokens','target_forwards','elapsed_ns','proposer',
            'proposed_tokens','accepted_tokens','verify_steps','prefix_hit_tokens','fallbacks','prompt_token_ids','adapter_digest',
            'requested_depth','effective_depth','requested_verify','effective_verify','draft_format','draft_precision','demoted_at','draft_forwards'}

# Only the exact W8A16 combined case reports a loaded adapter. No free-form
# text or transfer refusal belongs to either diagnostic.
RUNTIME_STRINGS = {'build','mode','repo','revision','config_sha256','device','local_kv','global_kv','cuda_visibility',
                   'activation','layer_residency','offload_policy','draft_revision','draft_sha256','draft_precision'}
RUNTIME_INTEGERS = {'cuda_ordinal','host_required_bytes','device_required_bytes','parity_extra_bytes'}
RUNTIME_NULLS = {'adapter_digest','adapter_origin','adapter_base_revision','bf16_transfer','adapter_transfer_refusal'}


def verify_runtime(document, runtime):
    from scripts.ci import glimmer_native as g

    exact_keys(runtime,RUNTIME_STRINGS|RUNTIME_INTEGERS|RUNTIME_NULLS,'runtime')
    adapted=document['request']['policy']==ADAPTED_POLICY
    nulls={'adapter_transfer_refusal'} if adapted else RUNTIME_NULLS
    if (any(type(runtime[key]) is not str for key in RUNTIME_STRINGS|(RUNTIME_NULLS-nulls))
            or any(type(runtime[key]) is not int for key in RUNTIME_INTEGERS)
            or any(runtime[key] is not None for key in nulls)
            or any(re.fullmatch('[0-9a-f]{40}',runtime[key]) is None for key in ('revision','draft_revision'))
            or not all(sha(runtime[key]) for key in ('config_sha256','draft_sha256'))):
        raise ValueError('wrong exact CUDA parity runtime field types or draft pairing')
    g.quant_native.verify_identity(document,runtime)
    g.verify_pair(document,runtime)
    if (runtime['parity_extra_bytes']!=EXTRA_BYTES
            or runtime['host_required_bytes']+EXTRA_BYTES>document['policy']['childFootprintCapBytes']
            or runtime['device_required_bytes']+EXTRA_BYTES>document['policy']['childGpuCapBytes']):
        raise ValueError('CUDA parity snapshot does not fit the exact host/device guard')


def verify_run(run, prompt, generated, *, selected, mode=None, adapted=False):
    limit=token_limit(mode,adapted)
    precision='bf16' if mode==W8_MODE else 'nvfp4-w4a16'
    exact_keys(run,RUN_KEYS,'generation summary')
    # Both stock requests resolve directly to their explicit linear route.
    # DecodeReport.fallbacks only adds resolution and tree fallback messages.
    # A nonempty list is therefore a diagnostic refusal, never free-form output.
    if (run['prompt_token_ids']!=prompt or any(type(token) is not int for token in run['prompt_token_ids'])
            or run['token_ids']!=generated or not ids(generated,1,limit) or not ids(run['token_ids'],1,limit)
            or not integer(run['prompt_tokens'],len(prompt),len(prompt))
            or not integer(run['generated_tokens'],len(generated),len(generated))
            or not integer(run['done_events'],1,1) or run['finish_reason'] not in ('stop','length')
            or run['finish_reason']=='length' and len(generated)!=limit
            or not integer(run['elapsed_ns'],1,2**63-1) or not integer(run['target_forwards'],1,len(prompt)+limit+DEPTH)
            or not integer(run['verify_steps'],0,limit) or not integer(run['prefix_hit_tokens'],0,0)
            or run['adapter_digest']!=(ADAPTED_DIGEST if adapted else None) or run['demoted_at'] is not None
            or run['requested_verify']!='linear' or run['effective_verify']!='linear'
            or run['fallbacks']!=[]):
        raise ValueError('wrong bounded actual CUDA parity generation observation')
    if selected:
        if (run['proposer']!='block_draft' or not integer(run['requested_depth'],DEPTH,DEPTH)
                or not integer(run['effective_depth'],DEPTH,DEPTH) or run['draft_format']!='dflash2'
                or run['draft_precision']!=precision or not integer(run['draft_forwards'],1,limit)
                or not integer(run['proposed_tokens'],1,limit*DEPTH)
                or not integer(run['accepted_tokens'],0,min(run['proposed_tokens'],limit))
                or run['verify_steps']==0):
            raise ValueError('CUDA parity diagnostic did not execute actual depth-three block draft')
    elif (run['proposer']!='none' or any(run[k] is not None for k in ('requested_depth','effective_depth','draft_format','draft_precision'))
            or any(not integer(run[k],0,0) for k in ('proposed_tokens','accepted_tokens','draft_forwards'))):
        raise ValueError('CUDA parity diagnostic ordinary control did not execute plain generation')


def verify_steps(steps, initial, generated, prompt, mode, *, selected, adapted=False):
    limit=token_limit(mode,adapted)
    exact_keys(initial, ('row','token_id','target_after','cache'), 'initial decision')
    verify_row(initial['row'],len(prompt)-1)
    if (generated[0]!=initial['row']['ordinary_argmax'] or not integer(initial['token_id'],generated[0],generated[0])
            or not integer(initial['target_after'],len(prompt),len(prompt))):
        raise ValueError('CUDA parity initial generated token differs from ordinary row selection')
    verify_cache(initial['cache'],mode,len(prompt),adapted=adapted)
    if not isinstance(steps,list) or len(steps)>limit-1:
        raise ValueError('wrong bounded CUDA parity verifier step inventory')
    history=[generated[0]]
    previous_cache=initial['cache']
    discontinuities=[]
    for index,step in enumerate(steps):
        exact_keys(step, ('base','history','draft_ids','considered_draft_ids','committed_ids','accepted','target_before','target_after','draft_before','draft_after','rows','cache_before','cache_after'), 'step')
        base=len(prompt)+len(history)-1
        proposed=step['draft_ids']; considered=step['considered_draft_ids']; committed=step['committed_ids']; accepted=step['accepted']
        if (step['history']!=history or not ids(step['history'],1,limit) or not integer(step['base'],base,base) or not integer(step['target_before'],base,base)
                or not ids(proposed,0,DEPTH if selected else 0) or not ids(committed,1,DEPTH+1)
                or not ids(considered,0,len(proposed)) or proposed[:len(considered)]!=considered
                or not integer(accepted,0,len(considered)) or not isinstance(step['rows'],list)
                or len(step['rows'])!=len(proposed)+1 or not integer(step['target_after'],base+1+accepted,base+1+accepted)):
            raise ValueError('wrong CUDA parity positions, actual proposal or committed step extent')
        if selected:
            if not integer(step['draft_before'],base,base) or not integer(step['draft_after'],step['target_after'],step['target_after']):
                raise ValueError('CUDA parity target and draft cache positions differ')
        elif step['draft_before'] is not None or step['draft_after'] is not None:
            raise ValueError('ordinary CUDA parity step has a draft cache')
        verify_cache(step['cache_before'],mode,base,adapted=adapted)
        verify_cache(step['cache_after'],mode,step['target_after'],adapted=adapted)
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
            raise ValueError('CUDA parity step emission differs from actual verifier selection')
        history.extend(committed)
        if history[:len(generated)]!=generated[:len(history)] or index+1<len(steps) and len(history)>=len(generated):
            raise ValueError('CUDA parity step history differs from streamed committed tokens')
    if history[:len(generated)]!=generated or not 0<=len(history)-len(generated)<=DEPTH:
        raise ValueError('CUDA parity did not preserve exact generation emission order')
    return discontinuities


def changed_layers(left, right):
    return [layer for layer,(a,b) in enumerate(zip(left,right,strict=True)) if a!=b]


def first_difference(baseline, selected, steps):
    for index,(ordinary,observed) in enumerate(zip(baseline,selected)):
        if ordinary!=observed:
            if index==0:
                raise ValueError('CUDA parity changed the initial prefill decision before any target block')
            for step_index,step in enumerate(steps):
                before=len(step['history'])
                if before<=index<before+len(step['committed_ids']):
                    return dict(generated_index=index,ordinary_id=ordinary,selected_id=observed,
                                step=step_index,row=index-before)
            raise ValueError('CUDA parity first mismatch has no actual verifier step')
    if baseline!=selected:
        raise ValueError('CUDA parity stopped at a different length without a matched decision row')
    return None


def raw_inventory(control):
    if control is None:
        return {}
    names={'block':'parity.block.f32le','serial':'parity.serial.f32le','ordinary':'parity.ordinary.f32le'}
    inventory={}
    for arm,name in names.items():
        rows=control[arm+'_rows']
        if control[arm+'_file']!=name or not isinstance(rows,list) or not 1<=len(rows)<=DEPTH+1:
            raise ValueError('wrong bounded CUDA parity raw matrix filename or extent')
        inventory[name]=[len(rows),draft.VOCAB]
    if sum(4*math.prod(shape) for shape in inventory.values())>LOGIT_BYTES:
        raise ValueError('CUDA parity raw logits exceed the bounded three-arm extent')
    return inventory


def verify_control(control, difference, generation, output, mode, *, adapted=False):
    exact_keys(control, ('step','cache_before','clone_before','clone_after_rollback','snapshot_bytes','mirror_bytes',
                         'block_cache','serial_cache','block_rows','serial_rows','ordinary_rows',
                         'ordinary_file','block_file','serial_file'), 'same-cache control')
    step_index=difference['step']; mismatch=difference['row']
    selected=generation['steps'][step_index]
    before=selected['base']
    if (not integer(control['step'],step_index,step_index) or control['cache_before']!=selected['cache_before']
            or control['clone_before']!=control['cache_before'] or control['clone_after_rollback']!=control['clone_before']
            or control['block_rows']!=selected['rows'] or len(control['serial_rows'])!=len(selected['rows'])
            or len(control['ordinary_rows'])!=mismatch+1):
        raise ValueError('CUDA parity did not replay actual block with identical pre-step cache and exact rollback')
    snapshot=verify_cache(control['clone_before'],mode,before,adapted=adapted)
    verify_cache(control['cache_before'],mode,before,adapted=adapted)
    verify_cache(control['clone_after_rollback'],mode,before,adapted=adapted)
    if (not integer(control['snapshot_bytes'],snapshot,snapshot)
            or not integer(control['mirror_bytes'],snapshot,CACHE_BYTES-snapshot)):
        raise ValueError('CUDA parity trial snapshot and mirror exceed their bounded geometry')
    end=before+len(control['block_rows'])
    for key in ('block_cache','serial_cache'):
        verify_cache(control[key],mode,end,adapted=adapted)
    baseline={generation['baseline_initial']['row']['position']:generation['baseline_initial']['row']}
    for ordinary in generation['baseline_steps']:
        baseline[ordinary['rows'][0]['position']]=ordinary['rows'][0]
    expected=[baseline[before+r] for r in range(mismatch+1)]
    if control['ordinary_rows']!=expected:
        raise ValueError('CUDA parity ordinary predictor is not the actual same-history row')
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
    if (geometry is None or document.get(field(request))!=geometry
            or {FIELD,W8_FIELD}.intersection(document)!={field(request)}):
        raise ValueError('wrong exact CUDA parity diagnostic plan')
    child=raw.read_json(output/'native.json')
    expected=dict(schema='glimmer-draft-native-child-v1',request=request,source=document['source'],proof=document['proof'],
                  model=document['model'],plan_sha256=plan_sha,bindings=bindings,inputs={})
    if set(child)!=set(expected)|{'rows','runtime','generation'} or any(child[k]!=v for k,v in expected.items()):
        raise ValueError('CUDA parity child does not bind exact guarded source, plan and references')
    runtime=child['runtime']
    verify_runtime(document,runtime)
    generation=child['generation']
    exact_keys(generation, ('accepted','case','prompt_token_ids','baseline_token_ids','selected_token_ids','baseline','selected','replay',
                            'baseline_initial','selected_initial','baseline_steps','steps','first_difference','control'), 'child generation')
    frozen,=[case for case in raw.cases() if case['name']==geometry['case']]
    prompt=frozen['input_ids']; mode=geometry['mode']; baseline=generation['baseline_token_ids']; selected=generation['selected_token_ids']
    if generation['accepted'] is not False or generation['case']!=geometry['case'] or generation['prompt_token_ids']!=prompt:
        raise ValueError('CUDA parity diagnostic used a different actual frozen prompt or acceptance state')
    adapted=request['policy']==ADAPTED_POLICY
    verify_run(generation['baseline'],prompt,baseline,selected=False,mode=mode,adapted=adapted)
    verify_run(generation['selected'],prompt,selected,selected=True,mode=mode,adapted=adapted)
    if mode==W8_MODE:
        verify_w8_prefix(baseline,selected,adapted=adapted)
    continuity={arm:verify_steps(generation[steps],generation[initial],generated,prompt,mode,selected=is_selected,adapted=adapted)
                for arm,steps,initial,generated,is_selected in (('ordinary','baseline_steps','baseline_initial',baseline,False),
                                                                ('selected','steps','selected_initial',selected,True))}
    diagnostic_steps=generation['steps']; run=generation['selected']
    if (run['verify_steps']!=len(diagnostic_steps) or run['proposed_tokens']!=sum(len(step['considered_draft_ids']) for step in diagnostic_steps)
            or run['accepted_tokens']!=sum(step['accepted'] for step in diagnostic_steps)):
        raise ValueError('CUDA parity proposal, acceptance and verification counts differ from actual steps')
    difference=first_difference(baseline,selected,diagnostic_steps)
    if generation['first_difference']!=difference:
        raise ValueError('CUDA parity did not identify the first actual greedy token mismatch')
    if difference is not None and any(type(value) is not int for value in generation['first_difference'].values()):
        raise ValueError('CUDA parity mismatch coordinate is not exact integer metadata')
    control=generation['control']
    if difference is None:
        if control is not None or generation['replay'] is not None:
            raise ValueError('CUDA parity supplied foreign same-cache control without mismatch')
    else:
        replay=generation['replay']; verify_run(replay,prompt,selected,selected=True,mode=mode,adapted=adapted)
        if any(replay[k]!=run[k] for k in RUN_KEYS-{'elapsed_ns'}):
            raise ValueError('CUDA parity diagnostic control changed actual selected generation')
        if not isinstance(control,dict):
            raise ValueError('CUDA parity mismatch lacks the exact same-cache trial')
    inventory=raw_inventory(control)
    if set(child['rows'])!=set(inventory) or {path.name for path in output.iterdir()}!=set(inventory)|{'native.json'}:
        raise ValueError('unexpected CUDA parity raw witness files')
    for name,shape in inventory.items():
        path=output/name
        if (native.linked(path) or not path.is_file() or path.stat().st_nlink!=1 or path.stat().st_size!=4*math.prod(shape)
                or child['rows'][name]!=dict(shape=shape,sha256=digest(path))
                or any(type(n) is not int for n in child['rows'][name]['shape'])):
            raise ValueError('CUDA parity raw matrix differs from sealed native inventory')
    comparisons=verify_control(control,difference,generation,output,mode,adapted=adapted) if control is not None else None
    ordinary_cache={step['base']:step['cache_before'] for step in generation['baseline_steps']}
    matched=[]
    for index,step in enumerate(diagnostic_steps):
        if step['history']==baseline[:len(step['history'])] and step['base'] in ordinary_cache:
            matched.append(dict(step=index,base=step['base'],
                                changed_layers=changed_layers(step['cache_before'],ordinary_cache[step['base']])))
    result=dict(accepted=False,case=geometry['case'],runtime=runtime,first_difference=difference,
                generation=dict(baseline_tokens=len(baseline),selected_tokens=len(selected),verified_steps=len(diagnostic_steps)),
                cache_discontinuities=continuity,matched_history_cache=matched,comparisons=comparisons)
    if mode==W8_MODE:
        result['first_arithmetic_difference']=first_arithmetic_difference(generation,difference)
    return result


def first_arithmetic_difference(generation,difference):
    """Compare real predictors only up to the first disagreement, never rejected draft tails."""
    ordinary=generation['baseline_steps']
    def delta(left,right,index,step,row):
        layers=changed_layers(left['layer_sha256'],right['layer_sha256'])
        if layers or left['sha256']!=right['sha256']:
            return dict(generated_index=index,step=step,row=row,first_changed_layer=layers[0] if layers else None,
                        logits_changed=left['sha256']!=right['sha256'])
        return None
    initial=delta(generation['baseline_initial']['row'],generation['selected_initial']['row'],0,None,0)
    if initial:
        return initial
    for step_index,step in enumerate(generation['steps']):
        for row in range(len(step['committed_ids'])):
            index=len(step['history'])+row
            if index>difference['generated_index']:
                return None
            changed=delta(ordinary[index-1]['rows'][0],step['rows'][row],index,step_index,row)
            if changed:
                return changed
    return None


def evidence(out, document, roots, bindings, plan_sha):
    from scripts.ci import glimmer_native as g

    if g.reference_binding(document,roots)!=bindings or (out/'plan.json').read_bytes()!=canonical(document) or digest(out/'plan.json')!=plan_sha:
        raise ValueError('CUDA parity independent inputs or exact plan changed')
    if (out/'receipt.json').exists():
        raise ValueError('CUDA parity diagnostic may never publish a native qualification receipt')
    result=verify_child(document,out/'rows',bindings,plan_sha)
    child=raw.read_json(out/'rows/native.json')
    expected=g.BASE_OUTPUTS|{'rows/'+name for name in raw_inventory(child['generation']['control'])}
    files=g.proof_files(out)
    files.pop('diagnostic.json',None)
    if set(files)!=expected or sum((out/name).stat().st_size for name in files)>ARCHIVE_BYTES:
        raise ValueError('CUDA parity diagnostic evidence exceeds raw inventory or extent')
    return dict(source=document['source'],request=document['request'],proof=document['proof'],model=document['model'],
                staged_model=document['staged_model'],draft=document['draft'],policy=document['policy'],
                plan_sha256=plan_sha,bindings=bindings,files=files,result=result)


def seal(out,document,roots,run,attempt,*,prior,bindings,plan_sha,**execution):
    from scripts.ci.sensenova_loop_assets import write

    result=evidence(out,document,roots,bindings,plan_sha)
    record=dict(schema=schema(document),accepted=False,run_id=run,run_attempt=attempt,prior_failure=prior,**result,**execution)
    path=out/'diagnostic.json'
    write(path,record)
    try:
        replay(out,document,roots,run,attempt,prior=prior)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    print(canonical(dict(accepted=False,diagnostic=schema(document),run_id=run,source=document['source']['revision'])).decode().strip())


def replay(out,document,roots,run,attempt,*,prior=None):
    from scripts.ci import glimmer_native as g

    if prior is None:
        prior=check_prior(document['request'])
    path=out/'diagnostic.json'
    if path.stat().st_size>8*1024**2 or (out/'rows/native.json').stat().st_size>8*1024**2:
        raise ValueError('CUDA parity diagnostic receipt or child metadata is oversized')
    report=raw.read_json(path)
    expected=dict(schema=schema(document),accepted=False,run_id=run,run_attempt=attempt,prior_failure=prior,
                  **evidence(out,document,roots,report['bindings'],report['plan_sha256']))
    remaining={'paths','compiled','executable_sha256','toolchain','build_preparation','discovery','discovery_argv',
               'supervision','body_argv','execution','input_assessment'}
    if (report.get('accepted') is not False or set(report)!=set(expected)|remaining or not raw.equivalent({key:report[key] for key in expected},expected)
            or sum((out/name).stat().st_size for name in report['files'])+path.stat().st_size>ARCHIVE_BYTES):
        raise ValueError('CUDA parity replay differs from exact diagnostic evidence')
    _,_,_,inputs=g.replay_execution(out,document,report)
    g.verify_loaded(document,inputs,report['paths'])
    return dict(accepted=False,source=document['source'],request=document['request'],run_id=run,run_attempt=attempt,
                receipt_sha256=digest(path),prior_failure=prior,result=expected['result'])


def fetch(coordinate,out,document,roots):
    """Authenticate the manual diagnostic producer and replay its bounded raw evidence."""
    from scripts.ci import glimmer_native as g

    g.adapter_ctrl.validate_coordinate(coordinate)
    source,run,attempt,aid=(coordinate[k] for k in ('source_sha','run_id','run_attempt','artifact_id'))
    if not active(document) or document!=g.plan('draft',document['request'],source):
        raise ValueError('wrong exact CUDA parity diagnostic source or request')
    variant='w8a16' if W8_FIELD in document else 'nvfp4'
    actual=g.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta=g.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'],actual['run_attempt'],actual['head_sha'],actual['event'],actual['path'],actual['status'],actual['conclusion'])
            != (run,attempt,source,'workflow_dispatch',g.CALLER,'completed','success')
            or actual['head_repository']['full_name'].lower()!='sceneworks/inference'
            or meta['id']!=aid or meta['expired'] is not False or meta['workflow_run']['id']!=run
            or meta['workflow_run']['head_sha']!=source or meta['name']!=f'glimmer-{variant}-draft-parity-{source}-{run}-{attempt}'
            or meta['digest']!='sha256:'+coordinate['artifact_sha256']
            or not integer(meta['size_in_bytes'],1,ARCHIVE_BYTES)):
        raise ValueError('wrong CUDA parity diagnostic artifact provenance or extent')
    data=g.archive_bytes(aid)
    if len(data)>ARCHIVE_BYTES or hashlib.sha256(data).hexdigest()!=coordinate['artifact_sha256']:
        raise ValueError('CUDA parity diagnostic archive digest or size differs')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries=archive.infolist()
        if (len(entries)!=len(set(archive.namelist())) or sum(entry.file_size for entry in entries)>ARCHIVE_BYTES
                or archive.getinfo('rows/native.json').file_size>8*1024**2 or archive.getinfo('diagnostic.json').file_size>8*1024**2):
            raise ValueError('unbounded or duplicate CUDA parity archive members')
        child=json.loads(archive.read('rows/native.json'))
        names=g.BASE_OUTPUTS|{'diagnostic.json'}|{'rows/'+name for name in raw_inventory(child['generation']['control'])}
        if set(archive.namelist())!=names:
            raise ValueError('unexpected CUDA parity diagnostic archive inventory')
        out.mkdir();(out/'rows').mkdir()
        for entry in entries:
            with (out/entry.filename).open('xb') as stream:
                stream.write(archive.read(entry))
    return replay(out,document,roots,run,attempt)
