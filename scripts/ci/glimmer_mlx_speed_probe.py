"""Nonqualifying timing of the MLX Q8, BF16 or INT4 Glimmer target and draft, sealed by glimmer_kernel_probe.

It has no limits, always records accepted=false, and cannot be read as a proof.
"""
import statistics

POLICY = 'glimmer-draft-native-mlx-q8-speed-cv-v1'
BF16_POLICY = 'glimmer-draft-native-mlx-bf16-speed-cv-v1'
INT4_POLICY = 'glimmer-draft-native-mlx-int4-speed-cv-v1'
GUARD = 'glimmer-quant-native-mlx-nax-cv-validation-q8-resident-v3'
# The BF16 route takes the memory limit of the BF16 draft proof (glimmer_native.policy_for).
BF16_GUARD = 'glimmer-quant-native-mlx-nax-cv-validation-v1'
# The limit of the INT4 draft proofs.
INT4_GUARD = 'glimmer-quant-native-mlx-nax-cv-validation-packed-resident-v1'
# Build, modes, draft and vision placement of each policy. The decoder is always resident.
BUILDS = {POLICY: ('mlx_q8', ('native-bf16kv',), 'bf16', 'resident'), BF16_POLICY: ('bf16', ('native-bf16kv',), 'bf16', 'sequential'),
          INT4_POLICY: ('int4', ('w4a8-q4kv', 'w4a8-bf16kv', 'w4a16-q4kv', 'w4a16-bf16kv'), 'int4', 'resident')}
# The guard's own labels also match a second Mac. Times are only comparable on the Mac of the earlier runs.
LABELS = ('nax',)
SAMPLES, STEPS = 15, 12
# A block holds the anchor and its drafts.
ROWS = (1, 2, 3, 4, 5, 7, 9, 13)
PROPOSALS = (1, 2, 3, 4, 6, 8, 12)
CASES = ('image', 'long')
HELD, HELD_TOKENS = ('plain', 'changing', 'changing_unchecked'), 256
# A drafted reply after a short prompt: prompt tokens, new tokens, depth. One release follows the first step,
# and one each 256 tokens.
REPLY, RELEASES = (20, 2064, 12), 9
DEPTHS = (0, 1, 2, 3, 4, 6, 8, 12)
# Plain decoding and the draft each fill their own stored prefix once.
REQUESTS = tuple((case, kind, depth) for case in CASES for depth in DEPTHS
                 for kind in (('fill', 'first', 'whole') if depth <= 1 else ('first', 'whole')))
SOURCES = ('scripts/ci/glimmer_kernel_probe.py', 'scripts/ci/glimmer_mlx_speed_probe.py',
           'crates/layers/mlx-layers/src/block_gemv.rs', 'crates/layers/mlx-layers/src/glimmer_q8.rs',
           'crates/layers/mlx-layers/src/glimmer_int4.rs', 'crates/llm/mlx-llm/src/primitives/kv_cache/glimmer_attention.rs',
           'crates/layers/mlx-layers/src/attention.rs', 'crates/llm/mlx-llm/src/decode/step_memory.rs',
           'crates/llm/mlx-llm/src/decode/mod.rs', 'crates/llm/mlx-llm/src/models/block_draft.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/record.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/speed.rs')
# The runtime fields that glimmer_proof/record.rs writes. speed_probe_record.json holds one such record.
STRINGS = {'build', 'mode', 'repo', 'revision', 'config_sha256', 'device', 'local_kv', 'global_kv', 'activation', 'layer_residency',
           'offload_policy', 'draft_precision', 'draft_sha256', 'draft_revision'}
INTEGERS = {'load_required_bytes', 'working_room_bytes', 'peak_allocated_bytes'}
# This route loads no adapter. Only BF16 measures its settled footprint after the load.
NULLS = {'bf16_transfer', 'adapter_transfer_refusal', 'adapter_digest', 'adapter_origin',
         'adapter_base_revision'}
UNCHECKED_NOTE = 'held is empty: only MLX Q8 has a check between its steps.'
NOTES = ('Decoding time is the whole request less the one that stops after its first token, with the same stored prefix.',
         'held.grown_mb is the most that MLX held before a step beyond the start of the run; limit_mb is what the check allows.',
         'held compares changing row counts with and without the check: the time between them is the whole cost of the releases.',
         'footprint holds what MLX and the process hold just before each release, beyond the start of the request. The price covers both.',
         'rows_equal compares each row of a block with the lone step at the same position.')


def route(kind, request):
    build, modes, draft, vision = BUILDS.get(request['policy'], BUILDS[POLICY])
    if (kind != 'draft' or request['backend'] != 'mlx'
            or (request['build'], request['draft_tier']) != (build, draft) or request['mode'] not in modes
            or (request['layer_residency'], request['offload_policy']) != ('resident', vision)
            or any(request[k] is not None for k in ('adapter_origin', 'adapter_digest', 'adapter_reference', 'adapted_bf16_reference'))):
        raise ValueError('the Glimmer kernel probe requires its exact resident draft build without an adapter')
    return dict(samples=SAMPLES, steps=STEPS, rows=list(ROWS), cases=list(CASES), depths=list(DEPTHS))


def verify_runtime(runtime):
    from scripts.ci.glimmer_kernel_probe import exact
    from scripts.ci.glimmer_native import BF16_DRAFT_SETTLED_MAX
    exact(runtime, STRINGS | INTEGERS | NULLS | {'supports_lora_adapter', 'settled_load_footprint_bytes'}, 'MLX runtime')
    settled = runtime['settled_load_footprint_bytes']
    if (type(settled) is not int or not 0 < settled <= BF16_DRAFT_SETTLED_MAX) if runtime['build'] == 'bf16' else settled is not None:
        raise ValueError('wrong speed probe settled footprint')
    if (any(type(runtime[key]) is not str for key in STRINGS) or any(type(runtime[key]) is not int for key in INTEGERS)
            or any(runtime[key] is not None for key in NULLS) or runtime['supports_lora_adapter'] is not False):
        raise ValueError('wrong speed probe runtime value')


def times(values, n):
    from scripts.ci.glimmer_kernel_probe import count
    if not isinstance(values, list) or len(values) != n:
        raise ValueError('wrong speed probe samples')
    return statistics.median(count(v, 1) for v in values)/1e6


def read_steps(steps):
    from scripts.ci.glimmer_kernel_probe import count, exact
    if [(s['pass'], s['rows']) for s in steps] != [(n, rows) for n, order in enumerate((ROWS, ROWS[::-1])) for rows in order]:
        raise ValueError('wrong speed probe steps')
    result = []
    for part in steps:
        exact(part, ('pass', 'rows', 'ns', 'compared', 'equal'), 'step')
        compared = (STEPS+1)*part['rows']
        if part['compared'] != compared:
            raise ValueError('wrong speed probe comparison')
        result.append(dict(run=part['pass'], rows=part['rows'], ms=round(times(part['ns'], STEPS), 3),
                           rows_equal=f"{count(part['equal'], 0, compared)}/{compared}"))
    return result


def read_held(held):
    """What stayed in MLX's cache between steps after the long prompt."""
    from scripts.ci.glimmer_kernel_probe import count, exact
    if [h.get('name') for h in held] != list(HELD):
        raise ValueError('wrong speed probe memory runs')
    result = []
    for part in held:
        exact(part, ('name', 'keys', 'steps', 'elapsed_ns', 'start_bytes', 'most_bytes', 'limit_bytes', 'releases', 'release_ns'), 'memory run')
        for key in ('keys', 'steps', 'elapsed_ns', 'start_bytes'):
            count(part[key], 1)
        count(part['most_bytes'], part['start_bytes'])
        for key in ('limit_bytes', 'releases', 'release_ns'):
            count(part[key])
        if (part['limit_bytes'] == 0) != (part['name'] == HELD[-1]):
            raise ValueError('wrong speed probe memory check')
        result.append(dict(name=part['name'], keys=part['keys'], steps=part['steps'], ms_per_token=round(part['elapsed_ns']/1e6/HELD_TOKENS, 3),
                           grown_mb=round((part['most_bytes']-part['start_bytes'])/1e6), limit_mb=round(part['limit_bytes']/1e6),
                           releases=part['releases'], release_ms=round(part['release_ns']/1e6, 3)))
    return result


def read_footprint(part):
    """What a long drafted reply leaves in memory just before each release."""
    from scripts.ci.glimmer_kernel_probe import count, exact
    exact(part, ('prompt_tokens', 'new_tokens', 'depth', 'price_bytes', 'start', 'verify_steps', 'accepted_tokens', 'samples'), 'footprint')
    if (part['prompt_tokens'], part['new_tokens'], part['depth']) != REPLY or len(part['start']) != 2 or len(part['samples']) != RELEASES:
        raise ValueError('wrong speed probe footprint')
    for value in (part['price_bytes'], part['verify_steps'], *part['start']):
        count(value, 1)
    count(part['accepted_tokens'])
    grown = []
    for i, sample in enumerate(part['samples']):
        if len(sample) != 3 or not (1 if i == 0 else 256*i) <= count(sample[0]) <= 256*i+REPLY[2]+1:
            raise ValueError('wrong speed probe footprint sample')
        grown.append(dict(tokens=sample[0], mlx_mb=round((count(sample[1], 1)-part['start'][0])/1e6),
                          process_mb=round((count(sample[2], 1)-part['start'][1])/1e6)))
    return dict(price_mb=round(part['price_bytes']/1e6), verify_steps=part['verify_steps'], accepted=part['accepted_tokens'], grown=grown)


def read_served(served):
    """Each case and depth with its decoding time and its speed against plain decoding."""
    from scripts.ci.glimmer_kernel_probe import count, exact
    fields = ('case', 'kind', 'requested_depth', 'effective_depth', 'prompt_tokens', 'prefix_hit_tokens', 'generated_tokens',
              'elapsed_ns', 'target_forwards', 'verify_steps', 'proposed_tokens', 'accepted_tokens', 'same_tokens', 'releases')
    for part in served:
        exact(part, fields, 'request')
        if type(part['same_tokens']) is not bool or part['effective_depth'] is not None and type(part['effective_depth']) is not int:
            raise ValueError('wrong speed probe request')
        for key in (*fields[4:-2], 'releases'):
            count(part[key])
        if part['generated_tokens'] < 1 or part['kind'] != 'whole' and part['generated_tokens'] != 1:
            raise ValueError('wrong speed probe request')
    if tuple((s['case'], s['kind'], s['requested_depth']) for s in served) != REQUESTS:
        raise ValueError('wrong speed probe requests')
    rows = {(s['case'], s['kind'], s['requested_depth']): s for s in served}
    result = []
    for case in CASES:
        plain = None
        for depth in DEPTHS:
            first, whole = rows[case, 'first', depth], rows[case, 'whole', depth]
            later = whole['generated_tokens']-1
            # A prefix that only one of the two reused would count its prefill as decoding.
            comparable = first['prefix_hit_tokens'] == whole['prefix_hit_tokens'] and later > 0
            ms = (whole['elapsed_ns']-first['elapsed_ns'])/1e6/later if comparable else None
            plain = ms if depth == 0 else plain
            result.append(dict(case=case, depth=depth, effective_depth=whole['effective_depth'], tokens=whole['generated_tokens'],
                               decode_ms_per_token=None if ms is None else round(ms, 3),
                               speed_against_plain=round(plain/ms, 3) if ms and plain and ms > 0 else None,
                               verify_steps=whole['verify_steps'], proposed=whole['proposed_tokens'], accepted=whole['accepted_tokens'],
                               first_token_ms=round(first['elapsed_ns']/1e6, 1), prefix_hit_tokens=whole['prefix_hit_tokens'],
                               same_tokens=whole['same_tokens'], releases=whole['releases']))
    return result


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    from scripts.ci.glimmer_kernel_probe import count, exact
    route('draft', request)
    exact(generation, ('accepted', 'steps', 'draft', 'held', 'footprint', 'served'), 'generation')
    if generation['accepted'] is not False:
        raise ValueError('wrong speed probe result')
    drafted = [*(('committed_context', n) for n in ROWS), *(('proposal', n) for n in PROPOSALS)]
    for part in generation['draft']:
        exact(part, ('name', 'rows', 'ns'), 'measurement')
    first, *rest = generation['draft']
    if first['name'] != 'prompt_context' or [(d['name'], d['rows']) for d in rest] != drafted:
        raise ValueError('wrong speed probe measurements')
    draft = [dict(name=first['name'], rows=count(first['rows'], 1), ms=round(times(first['ns'], 1), 3)),
             *(dict(name=d['name'], rows=d['rows'], ms=round(times(d['ns'], SAMPLES), 3)) for d in rest)]
    unchecked = request['policy'] != POLICY
    if unchecked and generation['held'] != []:
        raise ValueError('wrong speed probe memory runs')
    return dict(accepted=False, steps=read_steps(generation['steps']), draft=draft, held=[] if unchecked else read_held(generation['held']),
                footprint=read_footprint(generation['footprint']), served=read_served(generation['served']), notes=(*NOTES, UNCHECKED_NOTE) if unchecked else NOTES)
