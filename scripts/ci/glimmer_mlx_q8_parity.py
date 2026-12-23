"""Proof-only stock vs singleton verification on the exact rejected MLX Q8 video."""
import hashlib
import math
import re
import struct

from scripts.ci import glimmer_mlx_components as mlx, glimmer_mlx_q8_geometry as geometry
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

FIELD = 'mlx_q8_parity'
POLICY = 'glimmer-draft-native-mlx-q8-parity-cv-v1'
SCHEMA = 'glimmer-mlx-q8-draft-parity-v1'
SOURCES = ('scripts/ci/glimmer_mlx_q8_parity.py', mlx.SCRIPT,
           'crates/llm/mlx-llm/src/decode/block_draft.rs',
           'crates/llm/mlx-llm/src/decode/engine.rs',
           'crates/llm/mlx-llm/src/primitives/sampler.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/q8_parity.rs')
PROMPT = 176
EXTRA_BYTES = 128 << 20
SOURCE = 'f7d5b69299ab3f7affb02e34048f96c126b5f516'
FAILED = {
    False: dict(source_sha=SOURCE, run_id=51344757739, run_attempt=1, job_id=158625986181, artifact_id=17684918196,
                artifact_sha256='9b233fb37baff768022d3fdb30b54a987a4d3cb6603d2cb0d3d6b3061f7fdc19', size=20996),
    True: dict(source_sha=SOURCE, run_id=51344758149, run_attempt=1, job_id=158625926672, artifact_id=17680839904,
               artifact_sha256='3abcbd7725e968b19e9e98526c72f86dbc3dbf461487e48e0e1dadc3570d1da5', size=19921)
}
PRIOR = {
    False: dict(index=147, counts=[522, 436], off='945ede3c57691a23acde657290e0ad7098345fb65608a5c84ae8c1ed510fdeb1',
                batch='1668ddebcbc19c7b46e21f5426291bd3d1218377aa5f1f3fe3cdee907513b3a4',
                shared='2e50044ba97e6ec0db264dff46fc793d5560f6289dc6c66d2f85299028cecdc0'),
    True: dict(index=95, counts=[424, 353], off='9f94c272ab1239df32a8702eedb7f8a5dd796a513ffdc299ce5f63ccdd2652f8',
               batch='235b8c93faf68b4776a9f2990684643adf7a4ad55671be43706fb45b43d406ae',
               shared='83e6f6101d5169fe579ce9f7b173cca63539933d0715cc56572f1e4d9211a675')
}
# Canonical request and exact selected model/paired reference closure at f7d.
PINS = {
    False: ('6deccd2780b8b1977094f100e252e15a44fc2ae38fb9379c69e53679b788af1c',
            'b85636e2468cbe4ced622b75f0192221e58c014152b9a27239d29bc4a7033f79'),
    True: ('379fd4602db05f27ab2fab921a6385356bdc461e6ec7fb9dc526f5246c9dc026',
           'b43286cd8ecb676a668487de13aa0db9e4b5916db6942351724d13a3a26c967f')
}


def route(kind, request):
    if request['policy'] not in (POLICY, geometry.POLICY):
        return None
    paired = request['adapter_digest'] is not None
    prior = dict(request, source_sha=SOURCE,
                 policy='glimmer-draft-native-mlx-nax-cv-validation-q8-resident-v3')
    if kind != 'draft' or hashlib.sha256(canonical(prior)).hexdigest() != PINS[paired][0]:
        raise ValueError('expected exact MLX Q8 draft video pairing and references')
    case = dict(case='video', index=PRIOR[paired]["index"], prompt=PROMPT, depth=1, extra_bytes=EXTRA_BYTES,
                failed=FAILED[paired], prior=PRIOR[paired])
    if request['policy'] == geometry.POLICY:
        case['geometry'] = geometry.PRIOR[paired]
    return case


def bind(case, bound):
    sealed = {k: bound[k] for k in ('model', 'reference_files', 'draft', 'adapter')}
    if hashlib.sha256(canonical(sealed)).hexdigest() != PINS[bound['adapter'] is not None][1]:
        raise ValueError('wrong MLX Q8 draft v3 model or independent source closure')
    return case


def ids_hash(tokens):
    return hashlib.sha256(struct.pack(f'<{len(tokens)}i', *tokens)).hexdigest()


def authenticate_prior(document):
    paired = document['request']['adapter_digest'] is not None
    failed, prior = FAILED[paired], PRIOR[paired]
    index = prior['index']
    _, packet, logs = mlx.failed_archive(document, failed, failed['size'], 'glimmer-draft-native', sidecar=True)
    coord = f"{SOURCE}/{failed['run_id']}/1"
    if (packet.get('accepted') is not False or packet.get('coordinate') != coord
            or packet.get('kind') != 'glimmer-draft-native' or packet.get('reason') != 'child-exit'
            or packet.get('detail') != 'child exited with status 101' or packet.get('outcome') != 'failed'
            or logs.count('panicked at crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving.rs:379:9:') != 1):
        raise ValueError('wrong original MLX draft rejection')
    seq = [[int(v) for v in re.findall(r'Number\((\d+)\)', line)]
           for line in logs.splitlines() if 'Array [Number' in line]
    if (list(map(len, seq)) != prior['counts'] or seq[0][:index] != seq[1][:index] or seq[0][index] == seq[1][index]
            or (ids_hash(seq[0]), ids_hash(seq[1]), ids_hash(seq[0][:index])) != (prior['off'], prior['batch'], prior['shared'])):
        raise ValueError('wrong original MLX greedy sequence or first mismatch')
    return {n: ids_hash(seq[1][:n]) for n in (1, 2, index-1, index, index+1)}


def fields(row, keys):
    if not isinstance(row, dict) or set(row) != set(keys.split()):
        raise ValueError('unexpected MLX Q8 diagnostic fields')


def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def vector(items, n):
    return isinstance(items, list) and len(items) == n


def scalar(x):
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 7e38


def sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)


def delta(row, width):
    fields(row, 'batch serial changed max_abs rmse')
    if (not sha(row['batch']) or not sha(row['serial']) or not integer(row['changed'], 0, width)
            or not scalar(row['max_abs']) or not scalar(row['rmse']) or row['rmse'] > row['max_abs']
            or (row['changed'] == 0) != (row['max_abs'] == 0)
            or row['changed'] and row['batch'] == row['serial']):
        raise ValueError('invalid same-history comparison')


def verify_probe(probe, base, end, index):
    fields(probe, 'base input_sha256 history_sha256 kv_sha256 batch_kv serial_kv cache_bytes rows kv')
    if (not integer(probe['base'], base, base)
            or not all(sha(probe[k]) for k in ('input_sha256', 'history_sha256',
                                              'kv_sha256', 'batch_kv', 'serial_kv'))
            or not vector(probe['cache_bytes'], 3)
            or not all(integer(x, 52 * 2 * 2 * 128 * 2 * (base + (2 if i else 0)), 32 << 20)
                       for i, x in enumerate(probe['cache_bytes']))
            or not vector(probe['rows'], 2) or not vector(probe['kv'], 52)):
        raise ValueError('wrong bounded MLX Q8 cache geometry')
    for i, row in enumerate(probe['rows']):
        fields(row, 'position logits batch_margin serial_margin top_equal batch_top_off serial_top_off taps '
               'batch_at_max serial_at_max batch_first_max serial_first_max batch_emitted serial_emitted')
        if (not integer(row['position'], base+i, base+i) or any(type(row[k]) is not bool
                for k in ('top_equal','batch_top_off','serial_top_off'))
                or (row['top_equal'] and row['batch_top_off'] != row['serial_top_off'])
                or (not row['top_equal'] and row['batch_top_off'] and row['serial_top_off'])
                or not scalar(row['batch_margin']) or not scalar(row['serial_margin']) or not vector(row['taps'], 5)):
            raise ValueError('wrong MLX Q8 paired predictor positions or taps')
        for arm in ('batch','serial'):
            maximum, first, emitted = (row[arm+'_'+k] for k in ('at_max','first_max','emitted'))
            off = row[arm+'_top_off']
            pos = base+i+1-PROMPT
            if (type(maximum) is not bool or type(first) is not bool
                    or first and not maximum or maximum and not first and row[arm+'_margin'] != 0
                    or (type(emitted) is not bool if base+i < end else emitted is not None)
                    or emitted is not None and (pos < index and off != emitted or pos == index and off and emitted)):
                raise ValueError('invalid Q8 device selector, tie or emitted token evidence')
        if (row['top_equal'] and row['batch_emitted'] != row['serial_emitted']
                or not row['top_equal'] and row['batch_emitted'] and row['serial_emitted']):
            raise ValueError('inconsistent Q8 device selections')
        delta(row['logits'], 202048)
        for tap in row['taps']:
            delta(tap, 6656)
    for layer in probe['kv']:
        if not vector(layer, 4):
            raise ValueError('wrong MLX Q8 paired KV rows')
        for entry in layer:
            delta(entry, 256)


def verify_arm(arm, key, index):
    fields(arm, 'count sha256 target_forwards verify_steps pairs proposed accepted_tokens incompatible_prefix restored hit committed steps probes')
    if (not integer(arm['count'], 1, 2048) or not sha(arm['sha256'])
            or not integer(arm['target_forwards'], 1, 4097) or arm['incompatible_prefix'] is not (key != 'off')
            or not integer(arm['hit'], 0, 0) or arm['restored'] is not False
            or not all(integer(arm[k], 0, 4096) for k in ('verify_steps', 'proposed', 'pairs', 'accepted_tokens'))):
        raise ValueError('wrong Q8 draft counters or cache reuse')
    steps, probes = arm['steps'], arm['probes']
    if key == 'off':
        if (steps != [] or probes != [] or arm['committed'] is not None or arm['pairs']
                or arm['proposed'] or arm['accepted_tokens']):
            raise ValueError('speculation on Off control')
        return
    if (not isinstance(steps, list) or not 1 <= len(steps) <= 2048 or not 1 <= arm['proposed'] == arm['pairs'] <= len(steps)
            or arm['verify_steps'] != len(steps) + (arm['pairs'] if key == 'serial' else 0)):
        raise ValueError('wrong M=1/M=2 verification accounting')
    pos = PROMPT
    for step in steps:
        if (not vector(step, 4) or any(type(x) is not int for x in step) or step[:2] != step[2:]
                or step[0] != pos or step[1]-pos not in (1, 2)):
            raise ValueError('wrong target/draft commit or rollback boundary')
        pos = step[1]
    if (not pos-PROMPT <= arm['count'] <= pos-PROMPT+1 or arm['accepted_tokens'] != pos-PROMPT-len(steps)
            or not vector(arm['committed'], 3) or any(type(x) is not int for x in arm['committed'])
            or arm['committed'] != [pos, pos, min(pos, 2047)]):
        raise ValueError('inconsistent committed draft/target history')
    expected = [step for step in steps if step[0] in (PROMPT, PROMPT + index - 2, PROMPT + index - 1)] if key == 'batch' else []
    if not vector(probes, len(expected)) or key == 'batch' and len(expected) < 2:
        raise ValueError('missing first or drift verification pair')
    for probe, step in zip(probes, expected, strict=True):
        verify_probe(probe, step[0], step[1], index)


def verify_video(document, video, prefixes):
    from scripts.ci import glimmer_native as g
    fields(video, 'off batch serial prompt_sha256 media_key_sha256 shared_prefix_sha256 stock_difference serial_difference')
    case, = [c for c in raw.cases() if c['name'] == 'video']
    if (len(case['input_ids']) != PROMPT or video['prompt_sha256'] != ids_hash(case['input_ids'])
            or video['media_key_sha256'] != ids_hash(g.mlx_media_key(case, False)) or not sha(video['shared_prefix_sha256'])):
        raise ValueError('wrong frozen video prompt or actual media key')
    prior = PRIOR[document['request']['adapter_digest'] is not None]
    for key in ('off', 'batch', 'serial'):
        verify_arm(video[key], key, prior['index'])
    off = video['off']
    for key, label in (('batch', 'stock_difference'), ('serial', 'serial_difference')):
        row, diff = video[key], video[label]
        if ((diff is None) != (off['sha256'] == row['sha256'] and off['count'] == row['count'])
                or diff is not None and not integer(diff, 0, min(off['count'], row['count']))):
            raise ValueError('wrong first greedy difference')
    if ([off['count'], video['batch']['count']] != prior['counts'] or video['stock_difference'] != prior['index']
            or (off['sha256'], video['batch']['sha256'], video['shared_prefix_sha256'])
            != (prior['off'], prior['batch'], prior['shared'])):
        raise ValueError('stock MLX Q8 draft greedy mismatch did not reproduce')
    for probe in video['batch']['probes']:
        start = probe['base'] - PROMPT
        step = next(x for x in video['batch']['steps'] if x[0] == probe['base'])
        if (probe['history_sha256'] != prefixes[start+1]
                or step[1]-step[0] == 2 and probe['input_sha256'] != prefixes[start+2]):
            raise ValueError('different authenticated draft verification prefix or accepted proposal')
    # Each step emits rows [before+1, after] relative to its committed prefix.
    absolute = PROMPT + prior['index']
    before, after, _, _ = next(step for step in video['batch']['steps'] if step[0] < absolute <= step[1])
    trial = next(p for p in video['batch']['probes'] if p['base'] == before)
    row = absolute - before - 1
    selected = trial['rows'][row]
    selector = (not selected['batch_emitted'] or not selected['batch_first_max']
                or not selected['serial_first_max'] or selected['batch_top_off'])
    return dict(base=before, row=row, accepted=after-before-1, selector_discrepancy=selector,
                batch_top_off=selected['batch_top_off'], serial_top_off=selected['serial_top_off'])


def verify_runtime(document, runtime):
    from scripts.ci import glimmer_native as g
    fields(runtime, 'build mode repo revision config_sha256 device local_kv global_kv activation layer_residency '
           'offload_policy load_required_bytes working_room_bytes peak_allocated_bytes settled_load_footprint_bytes '
           'draft_revision draft_sha256 draft_precision supports_lora_adapter bf16_transfer adapter_transfer_refusal '
           'adapter_digest adapter_origin adapter_base_revision')
    g.quant_native.verify_identity(document, runtime)
    g.verify_pair(document, runtime)
    if (runtime['settled_load_footprint_bytes'] is not None
            or runtime['supports_lora_adapter'] is not (document['adapter'] is not None)
            or runtime['load_required_bytes'] + runtime['working_room_bytes'] + EXTRA_BYTES > document['policy']['childFootprintCapBytes']):
        raise ValueError('wrong Q8 draft transfer or scratch bound')


def seal(out, child, document, run, attempt, *, prefixes, bindings, plan_sha, paths, previous=None, **execution):
    from scripts.ci import glimmer_native as g
    limits = {'runtime.json': 16384, 'video.json': 512 << 10}
    enabled = 'geometry' in document[FIELD]
    if enabled != (previous is not None):
        raise ValueError('missing authenticated Q8 parity control')
    if enabled:
        limits['geometry.json'] = 2 << 20
    if (linked(child) or not child.is_dir() or {p.name for p in child.iterdir()} != set(limits)
            or any(linked(p) or not p.is_file() or p.stat().st_nlink != 1
                   or not 0 < p.stat().st_size <= limits[p.name] for p in child.iterdir())):
        raise ValueError('wrong MLX Q8 diagnostic inventory')
    runtime, video = (raw.read_json(child / name) for name in ('runtime.json', 'video.json'))
    verify_runtime(document, runtime)
    decision = verify_video(document, video, prefixes)
    g.replay_execution(out, document, execution)
    g.verify_loaded(document, execution['input_assessment'], paths)
    if g.digest(out / 'plan.json') != plan_sha or plan_sha != hashlib.sha256(canonical(document)).hexdigest():
        raise ValueError('Q8 diagnostic plan changed')
    record = dict(schema=SCHEMA, accepted=False, run_id=run, run_attempt=attempt, plan_sha256=plan_sha,
                  runtime=runtime, video=video, decision=decision, source=document['source'], prior=document[FIELD]['failed'],
                  bindings=bindings, executable_sha256=execution['executable_sha256'], supervision=execution['supervision'])
    if enabled:
        results = raw.read_json(child / 'geometry.json')
        assessment = geometry.verify(document, results, video, bindings, previous)
        record.update(schema=geometry.SCHEMA, geometry=results, assessment=assessment)
    g.write(out / 'diagnostic.json', record)
