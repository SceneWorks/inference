"""Proof-only MLX Q8 two-row geometry comparisons. Never qualifies a provider."""
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-draft-native-mlx-q8-geometry-cv-v1'
SCHEMA = 'glimmer-mlx-q8-draft-geometry-v1'
SOURCES = ('scripts/ci/glimmer_mlx_q8_geometry.py',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/serving/q8_parity/geometry.rs',
           'crates/llm/mlx-llm/src/models/llama.rs',
           'crates/llm/mlx-llm/src/primitives/attention.rs',
           'crates/llm/mlx-llm/src/primitives/packed_metal.rs',
           'crates/layers/mlx-layers/src/attention.rs',
           'crates/layers/mlx-layers/src/adapters.rs',
           'crates/layers/mlx-layers/src/llm_projection.rs')
SOURCE = 'c01e6709acbb49106641bcda3d69f59c20caaf73'
PRIOR = {
    False: dict(source_sha=SOURCE, run_id=51389347526, run_attempt=1, job_id=158780668240,
                artifact_id=17689845052, size=70601, focus=321,
                artifact_sha256='d93a4e716678e971f6f689d26a5f3790ccbea35d6214135b8f6c79e019233ac1',
                plan_sha256='aff4370a0641c39ef2ac0283376dbb13a98002a8c80cb576627d1fdb26830d83',
                diagnostic_sha256='d66bcb51ce1ebd3d3ab85aa44809926d9908d771c563964ec6a07450e8c979be'),
    True: dict(source_sha=SOURCE, run_id=51389355574, run_attempt=1, job_id=158780775620,
               artifact_id=17689112974, size=91921, focus=270,
               artifact_sha256='8a23d0e918cd164b8765d07c1908ebe0e702b89e8998f50086544aef57664f42',
               plan_sha256='bf24246d95f5151d1d33b55ad3dea11ffdfcc773f6297e3a615ea2b0ad92c901',
               diagnostic_sha256='a518cf9b1ca53aaf7e203902518ffd1cadb72030fde3a38a906baf0b861c8aa6'),
}
ARMS = ('packed', 'dense', 'projections', 'attention', 'all')
# Ordered Q/K/V, attention, gate, O, MLP gate/up/down, then vocabulary head.
WIDTHS = (4096, 256, 256, 4096, 4096, 6656, 19968, 19968, 6656) * 52 + (202048,)


def authenticate(document, prefixes):
    from scripts.ci import glimmer_mlx_q8_parity as q, glimmer_native as g
    paired = document['request']['adapter_digest'] is not None
    pin = PRIOR[paired]
    diag, prior = q.mlx.diagnostic_archive(document, pin, pin['size'], 'glimmer-mlx-q8-draft-parity')
    if (document[q.FIELD]['geometry'] != pin or diag['schema'] != q.SCHEMA or diag['accepted'] is not False
            or diag['plan_sha256'] != pin['plan_sha256'] or diag['source'] != prior['source']
            or diag['run_id'] != pin['run_id'] or diag['run_attempt'] != 1 or diag['prior'] != q.FAILED[paired]
            or prior['request'] != dict(document['request'], source_sha=SOURCE, policy=q.POLICY)
            or any(canonical(prior[k]) != canonical(document[k]) for k in
                   ('model', 'staged_model', 'runner', 'policy', 'proof', 'reference_files', 'draft', 'adapter'))
            or q.verify_video(prior, diag['video'], prefixes) != diag['decision']
            or diag['decision']['base'] != pin['focus'] or diag['video']['serial_difference'] is not None):
        raise ValueError('wrong original Q8 video or single-row control')
    q.verify_runtime(prior, diag['runtime'])
    g.quant_native.verify_supervision(prior, diag['supervision'], [])
    return diag


def verify_calls(calls, arm, paired, *, stock):
    from scripts.ci import glimmer_mlx_q8_parity as q
    q.fields(calls, 'pairs sites adapted records')
    n, records = arm['pairs'], calls['records']
    if (not all(q.integer(calls[k], count, count) for k, count in
                [('pairs', n), ('sites', n * len(WIDTHS)), ('adapted', n * (8 if paired else 0))])
            or not q.vector(records, len(WIDTHS) * 2 if stock else 0)):
        raise ValueError('wrong Q8 paired forward site count')
    if not stock:
        return
    # Exact frozen BF16-origin LoRA targets from the sealed model row.
    adapted = {0, 1, 4, *(51*9+i for i in (2, 5, 6, 7, 8))} if paired else set()
    for index, item in enumerate(records):
        pos, site = divmod(index, len(WIDTHS))
        base = PRIOR[paired]['focus'] if pos else q.PROMPT
        attention = site % 9 == 3
        q.fields(item, 'base site peft input_sha256 stock vector' + (' kv_sha256' if attention else ''))
        if (not q.integer(item['base'], base, base) or not q.integer(item['site'], site, site)
                or type(item['peft']) is not bool or not q.sha(item['input_sha256'])
                or attention and (not q.vector(item['kv_sha256'], 2) or not all(map(q.sha, item['kv_sha256'])))
                or item['peft'] != (site in adapted)):
            raise ValueError('wrong Q8 paired site geometry')
        for mode in ('stock', 'vector'):
            q.delta(item[mode], 2 * WIDTHS[site])
        if item['stock']['serial'] != item['vector']['serial']:
            raise ValueError('different singleton geometry control')
        # Q/K/V/gate and the two MLP input projections share activations.
        distance = {1: 1, 2: 2, 4: 4, 7: 1}.get(site % 9, 0)
        if records[index-distance]['input_sha256'] != item['input_sha256']:
            raise ValueError('changed shared Q8 projection input')


def verify(document, results, video, bindings, previous):
    from scripts.ci import glimmer_mlx_q8_parity as q
    if canonical(previous['video']) != canonical(video) or canonical(previous['bindings']) != canonical(bindings):
        raise ValueError('Q8 stock sequence, singleton replay, cache probes or independent references changed')
    q.fields(results, 'metal_generation stock arms')
    q.fields(results['arms'], ' '.join(ARMS))
    if not q.integer(results['metal_generation'], 17, 99):
        raise ValueError('unexpected Metal generation for Q8 controls')
    paired = document['request']['adapter_digest'] is not None
    verify_calls(results['stock'], video['batch'], paired, stock=True)
    off = video['off']
    assessment = {}
    for key, row in results['arms'].items():
        q.fields(row, 'off_ns elapsed_ns arm calls difference')
        arm, diff = row['arm'], row['difference']
        q.verify_arm(arm, key, q.PRIOR[paired]['index'])
        verify_calls(row['calls'], arm, paired, stock=False)
        matches = (off['count'], off['sha256']) == (arm['count'], arm['sha256'])
        if ((diff is None) != matches or diff is not None and not q.integer(diff, 0, min(off['count'], arm['count']))
                or arm['target_forwards'] != arm['verify_steps'] + 1
                or not all(q.integer(row[k], 1, 7200 * 10**9) for k in ('off_ns', 'elapsed_ns'))):
            raise ValueError('wrong Q8 geometry greedy, time or forward counts')
        assessment[key] = dict(exact=matches, fewer_forwards=arm['target_forwards'] < off['target_forwards'],
                               elapsed_ratio=row['elapsed_ns'] / row['off_ns'])
    return assessment
