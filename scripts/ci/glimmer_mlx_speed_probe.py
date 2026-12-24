"""Nonqualifying timing of the MLX Q8 Glimmer target and draft, sealed by glimmer_kernel_probe.

It has no limits, always records accepted=false, and cannot be read as a proof.
"""
import statistics

POLICY = 'glimmer-draft-native-mlx-q8-speed-cv-v1'
GUARD = 'glimmer-quant-native-mlx-nax-cv-validation-q8-resident-v3'
# The guard's own labels also match a second Mac. Times are only comparable on the Mac of the earlier runs.
LABELS = ('nax',)
SAMPLES, STEPS, LONG, SERVED = 15, 12, 2560, 96
ROWS = (1, 2, 4)
BLOCKS = (1, 2, 4, 16, 128)
PRODUCTS = ('packed_product', 'packed_kept_tables', 'packed_mlx_block', 'dense_by_row', 'dense_block')
ARMS = ('product', 'kept_tables', 'submit', 'submit_kept_tables', 'lazy_kept_tables', 'split')
LONG_ARMS = ('product', 'submit_kept_tables', 'split')
PHASES = {'between', 'packed', 'dense', 'attention'}
REQUESTS = (('product', 1, 0), *((arm, SERVED, depth) for arm in ('product', 'submit_kept_tables') for depth in (0, 1, 3)))
SOURCES = ('scripts/ci/glimmer_kernel_probe.py', 'scripts/ci/glimmer_mlx_speed_probe.py',
           'crates/layers/mlx-layers/src/proof_timing.rs', 'crates/layers/mlx-layers/src/glimmer_q8.rs',
           'crates/layers/mlx-layers/src/attention.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/record.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/speed.rs')
# The runtime fields that glimmer_proof/record.rs writes. speed_probe_record.json holds one such record.
STRINGS = {'build', 'mode', 'repo', 'revision', 'config_sha256', 'device', 'local_kv', 'global_kv', 'activation', 'layer_residency',
           'offload_policy', 'draft_precision', 'draft_sha256', 'draft_revision'}
INTEGERS = {'load_required_bytes', 'working_room_bytes', 'peak_allocated_bytes'}
# This route loads no adapter and measures no settled BF16 footprint.
NULLS = {'settled_load_footprint_bytes', 'bf16_transfer', 'adapter_transfer_refusal', 'adapter_digest', 'adapter_origin',
         'adapter_base_revision'}
NOTES = ('The split arm waits before and after every phase, so its total is longer than the product.',
         'between is the work the phase inputs still needed: norms, rotation, activations and KV updates. The final norm, '
         'the head and the graph building outside a phase are the step time that no phase holds.',
         'packed_mlx_block rounds differently from the product. It only shows the cost of one weight read for a block.')


def route(kind, request):
    if (kind != 'draft' or request['backend'] != 'mlx'
            or (request['build'], request['mode'], request['draft_tier']) != ('mlx_q8', 'native-bf16kv', 'bf16')
            or (request['layer_residency'], request['offload_policy']) != ('resident', 'resident')
            or any(request[k] is not None for k in ('adapter_origin', 'adapter_digest', 'adapter_reference', 'adapted_bf16_reference'))):
        raise ValueError('the Glimmer kernel probe requires its exact resident draft build without an adapter')
    return dict(samples=SAMPLES, steps=STEPS, long_prompt=LONG, served_tokens=SERVED)


def verify_runtime(runtime):
    from scripts.ci.glimmer_kernel_probe import exact
    exact(runtime, STRINGS | INTEGERS | NULLS | {'supports_lora_adapter'}, 'MLX runtime')
    if (any(type(runtime[key]) is not str for key in STRINGS) or any(type(runtime[key]) is not int for key in INTEGERS)
            or any(runtime[key] is not None for key in NULLS) or runtime['supports_lora_adapter'] is not False):
        raise ValueError('wrong speed probe runtime value')


def times(values, n):
    from scripts.ci.glimmer_kernel_probe import count
    if not isinstance(values, list) or len(values) != n:
        raise ValueError('wrong speed probe samples')
    return statistics.median(count(v, 1) for v in values)/1e6


def phases(value, split):
    from scripts.ci.glimmer_kernel_probe import count, exact
    exact(value, ('waits', 'phases'), 'report')
    count(value['waits'])
    if set(value['phases']) != (PHASES if split else set()):
        raise ValueError('wrong speed probe phases')
    result = {}
    for name, part in value['phases'].items():
        exact(part, ('calls', 'rows', 'ns'), 'phase')
        result[name] = dict(calls=count(part['calls'], 1), ms=round(count(part['ns'], 1)/1e6, 3))
    return result


def read_prompt(value, case, arms):
    from scripts.ci.glimmer_kernel_probe import count, exact
    exact(value, ('case', 'tokens', 'prefill', 'steps'), 'prompt')
    tokens = count(value['tokens'], 1)
    if value['case'] != case or case == 'long' and tokens != LONG or [p['arm'] for p in value['prefill']] != list(arms):
        raise ValueError('wrong speed probe prompt')
    prefill, steps = [], []
    for part in value['prefill']:
        exact(part, ('arm', 'ns', 'report'), 'prefill')
        prefill.append(dict(arm=part['arm'], ms_per_token=round(count(part['ns'], 1)/1e6/tokens, 3), waits=part['report']['waits'],
                            phases=phases(part['report'], part['arm'] == 'split')))
    order = [(arm, n, rows) for n, names in enumerate((arms, arms[::-1])) for arm in names for rows in ROWS]
    if [(s['arm'], s['pass'], s['rows']) for s in value['steps']] != order:
        raise ValueError('wrong speed probe steps')
    for part in value['steps']:
        exact(part, ('arm', 'pass', 'rows', 'ns', 'compared', 'equal', 'report'), 'step')
        compared = (STEPS+1)*part['rows']
        if part['compared'] != compared:
            raise ValueError('wrong speed probe comparison')
        steps.append(dict(arm=part['arm'], run=part['pass'], rows=part['rows'], ms=round(times(part['ns'], STEPS), 3),
                          rows_equal=f"{count(part['equal'], 0, compared)}/{compared}",
                          waits_per_step=round(count(part['report']['waits'])/(STEPS+1), 1),
                          phase_ms_per_step={k: round(v['ms']/(STEPS+1), 3)
                                             for k, v in phases(part['report'], part['arm'] == 'split').items()}))
    return dict(case=case, tokens=tokens, prefill=prefill, steps=steps)


def summarize(request, generation):
    """Check every measured value and reduce it. This never decides anything."""
    from scripts.ci.glimmer_kernel_probe import count, exact
    route('draft', request)
    exact(generation, ('accepted', 'matrices', 'prompts', 'draft', 'served'), 'generation')
    if generation['accepted'] is not False:
        raise ValueError('wrong speed probe result')
    names = [('empty_wait', 1), ('widen_tables', 1), *((name, rows) for rows in BLOCKS for name in PRODUCTS)]
    drafted = [('committed_context', n) for n in ROWS]+[('proposal', 1), ('proposal', 3)]
    for part in (*generation['matrices'], *generation['draft']):
        exact(part, ('name', 'rows', 'ns'), 'measurement')
    first, *rest = generation['draft']
    if ([(m['name'], m['rows']) for m in generation['matrices']] != names or first['name'] != 'prompt_context'
            or [(d['name'], d['rows']) for d in rest] != drafted):
        raise ValueError('wrong speed probe measurements')
    median = [dict(name=m['name'], rows=m['rows'], ms=round(times(m['ns'], SAMPLES), 4)) for m in generation['matrices']]
    draft = [dict(name=first['name'], rows=count(first['rows'], 1), ms=round(times(first['ns'], 1), 3)),
             *(dict(name=d['name'], rows=d['rows'], ms=round(times(d['ns'], SAMPLES), 3)) for d in rest)]
    prompts = [read_prompt(value, case, arms)
               for value, (case, arms) in zip(generation['prompts'], (('short', ARMS), ('long', LONG_ARMS)), strict=True)]
    served = generation['served']
    fields = ('arm', 'limit', 'requested_depth', 'effective_depth', 'prompt_tokens', 'generated_tokens', 'elapsed_ns',
              'target_forwards', 'verify_steps', 'proposed_tokens', 'accepted_tokens', 'same_tokens')
    for part in served:
        exact(part, fields, 'request')
        if (type(part['same_tokens']) is not bool or part['effective_depth'] is not None and type(part['effective_depth']) is not int
                or not count(part['generated_tokens'], 1) <= part['limit']):
            raise ValueError('wrong speed probe request')
        for key in ('prompt_tokens', 'elapsed_ns', 'target_forwards', 'verify_steps', 'proposed_tokens', 'accepted_tokens'):
            count(part[key])
    if tuple((s['arm'], s['limit'], s['requested_depth']) for s in served) != REQUESTS:
        raise ValueError('wrong speed probe requests')
    return dict(accepted=False, matrices=median, prompts=prompts, draft=draft, served=served, notes=NOTES)
