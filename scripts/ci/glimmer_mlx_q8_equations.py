"""Manual 2x2 Q8 control on two original predictor cases. Never qualifies a runtime."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_mlx_q8_components as q8, glimmer_quant_reference_artifact as artifact
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-q8-equations-mlx-cv-v1'
SCHEMA = 'glimmer-mlx-q8-equations-v1'
SCRIPT = 'scripts/ci/glimmer_mlx_q8_equations.py'
SOURCES = (*q8.SOURCES, SCRIPT, 'scripts/ci/glimmer_native.py',
           'crates/llm/mlx-llm/src/models/llama/glimmer_q8_equations.rs',
           'crates/llm/mlx-llm/src/models/llama/glimmer_training_attention.rs',
           'crates/llm/mlx-llm/src/models/llama/glimmer_rms_diagnostic.rs',
           'crates/llm/mlx-llm/src/primitives/nn.rs', 'crates/llm/mlx-llm/src/primitives/kv_cache.rs')
EARLIER = dict(source_sha='0341150d16f0c23040eb17d0c77e7d942d798a34', run_id=51359984695,
               run_attempt=1, job_id=158678657490, artifact_id=17686353970,
               artifact_sha256='dbc7f41837bc097ebb6258ff9598fc6946b82920fc20ed8b7bd374883e0c0b5d',
               plan_sha256='455beca50458f411644ad1b9cf01299834d5aed5ef21a7e60d5de1844bd91b62',
               diagnostic_sha256='8e6369a949544c9aa7d9ff942e037d0e37b76a2dc57866986e5f7c2304fe3e2d',
               matrices_sha256='359d8effb11c013ad9d0d111174986cb8087d7c321744d94e87cfcf64b010414')
# Serial arms. <= 12 score planes x 32 heads x 128 queries x 2367 keys x 4 B
# (<445 MiB), or one 512 x 6656 FP32 weight tile, 2048 FP32 input rows
# and two BF16 outputs (<230 MiB), or two host embedding copies (<105 MiB)
# plus their gathered device rows. Materialize and release each tile.
CONTROL = dict(environment=q8.CONTROL['environment'], extra_bytes=q8.EXTRA_BYTES, earlier=EARLIER)
ARMS = ('wide', 'decoded', 'attention', 'both')
LAYERS, WIDTH = 52, 6656
MEASURE = struct.Struct('<QQQdd32s')
MAX_REPORT = 2 << 20


def validate_request(request):
    if request['policy'] != POLICY:
        raise ValueError('wrong Q8 equations policy')
    q8.validate_request(dict(request, policy=q8.POLICY))


def bind(model, reference_files):
    q8.bind(model, reference_files)
    return CONTROL


def require_control(digests):
    # Bind all logits and all five tapped layer matrices in each case.
    if len(digests) != 12 or hashlib.sha256(canonical(digests)).hexdigest() != EARLIER['matrices_sha256']:
        raise ValueError('Q8 did not reproduce all twelve earlier wide matrices')


def verify_prior(plan):
    from scripts.ci import glimmer_quant_native as n, glimmer_native as g
    source, rid, aid = (EARLIER[k] for k in ('source_sha', 'run_id', 'artifact_id'))
    run = n.bf16.api(f'runs/{rid}/attempts/1')
    job = n.bf16.api(f'jobs/{EARLIER["job_id"]}')
    item = n.bf16.api(f'artifacts/{aid}')
    if (run['id'] != rid or run['event'] != 'workflow_dispatch' or run['path'] != n.CALLER
            or run['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or any((a['head_sha'], a['run_attempt'], a['status'], a['conclusion']) != (source, 1, 'completed', 'success')
                   for a in (run, job)) or job['id'] != EARLIER['job_id'] or job['run_id'] != rid
            or job['labels'] != plan['runner'] or item['id'] != aid or item['expired'] is not False
            or item['name'] != f'glimmer-mlx-q8-components-{source}-{rid}-1'
            or item['workflow_run']['id'] != rid or item['workflow_run']['head_sha'] != source
            or item['size_in_bytes'] != 50804 or item['digest'] != 'sha256:' + EARLIER['artifact_sha256']):
        raise ValueError('wrong prior Q8 affine diagnostic job or artifact')
    raw = g.archive_bytes(aid, limit=50804)
    if len(raw) != 50804 or hashlib.sha256(raw).hexdigest() != EARLIER['artifact_sha256']:
        raise ValueError('wrong prior Q8 affine archive')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if (sorted(z.namelist()) != ['diagnostic.json', 'plan.json']
                or sum(f.file_size for f in z.infolist()) > 2 << 20):
            raise ValueError('wrong Q8 affine archive inventory')
        body, original = z.read('diagnostic.json'), z.read('plan.json')
    if (hashlib.sha256(body).hexdigest() != EARLIER['diagnostic_sha256']
            or hashlib.sha256(original).hexdigest() != EARLIER['plan_sha256']):
        raise ValueError('wrong prior Q8 affine bytes')
    diag, prior = json.loads(body), json.loads(original)
    report = diag['comparison']
    req = dict(plan['request'], source_sha=source, policy=q8.POLICY)
    if (plan['q8_control'] != CONTROL or prior['q8_control'] != q8.CONTROL
            or any(canonical(prior[k]) != canonical(plan[k]) for k in
                   ('model', 'staged_model', 'runner', 'policy', 'proof', 'reference_files'))
            or prior['request'] != req or diag['request'] != req or diag['source'] != prior['source']
            or diag['run_id'] != rid or diag['run_attempt'] != 1 or diag['execution']['actual_devices'] != ['mlx-metal']
            or any(a['accepted'] is not False or a['schema'] != q8.SCHEMA or a['plan_sha256'] != EARLIER['plan_sha256']
                   for a in (diag, report)) or report['original_failure_reproduced'] is not True):
        raise ValueError('Q8 prior source, execution contract or references changed')
    n.verify_identity(prior, diag['runtime'])
    n.verify_process(diag['discovery'], n.metadata_policy_payload(prior['policy']))
    n.verify_supervision(prior, diag['supervision'], diag['body_argv'])
    n.verify_supervision(prior, diag['independent_supervision'], diag['independent_argv'])
    n.verify_loaded_shards(prior, diag['input_assessment'], diag['independent_argv'][4])
    require_control({k: m['arms']['wide']['sha256'] for k, m in report['matrices'].items()})


def measures(name):
    chunks = q8.CHUNKS[name]
    n = sum(t > 1 for t in chunks)
    return dict(gather=(len(chunks), sum(chunks)*WIDTH), embed=(n, n*WIDTH),
                block=(4*n*LAYERS, 4*n*LAYERS*WIDTH), query=(n*LAYERS, n*LAYERS*128), key=(n*LAYERS, n*LAYERS*128))


def inventory():
    files = {}
    for name, case in q8.cases().items():
        n = sum(t > 1 for t in q8.CHUNKS[name])
        for arm in ARMS:
            files[f'{arm}/{name}.trace'] = 2*n*LAYERS*WIDTH*4 + len(measures(name))*MEASURE.size
            for key, (rows, width) in artifact.matrix_shapes(case).items():
                files[f'{arm}/{name}.{key}.native.f32le'] = rows*width*4
    return files


def verify_scratch(root):
    q8.shared.verify_arm_files(root, inventory(), ARMS, 96 << 20)
    q8.shared.verify_runtime_fields(root)


def read_measures(stream, name):
    results = {}
    for site, shape in measures(name).items():
        data = stream.read(MEASURE.size)
        if len(data) != MEASURE.size:
            raise ValueError('short Q8 control record')
        calls, count, changed, maximum, rmse, sha = MEASURE.unpack(data)
        if ((calls, count) != shape or not any(sha) or changed > count or not 0 <= rmse <= maximum <= 7e38
                or (changed == 0) != (maximum == 0) or (changed == 0) != (rmse == 0)):
            raise ValueError('wrong Q8 gather or RMS witness')
        results[site] = dict(calls=calls, elements=count, changed=changed, max_abs=maximum, rmse=rmse,
                             paired_sha256=sha.hex())
    if stream.read(1):
        raise ValueError('trailing Q8 control data')
    return results


def trace(root, name):
    # Compare the last query of each real prefill piece. No row values are published.
    prefix = [n for n in q8.CHUNKS[name] if n > 1]
    rows = []
    with ExitStack() as stack:
        streams = {a: stack.enter_context((root/a/f'{name}.trace').open('rb')) for a in ARMS}
        for i in range(len(prefix)):
            for layer in range(LAYERS):
                for site in ('attention', 'mlp'):
                    values = {a: artifact.row(f, WIDTH) for a, f in streams.items()}
                    if site == 'mlp' and i == len(prefix)-1 and layer in q8.formats.TAP_LAYERS:
                        for a, row in values.items():
                            with (root/a/f'{name}.tap{layer}.native.f32le').open('rb') as tap:
                                if tap.read(WIDTH*4) != row.tobytes():
                                    raise ValueError('Q8 residual differs from original predictor row')
                    rows.append(dict(position=sum(prefix[:i+1])-1, layer=layer, site=site,
                                     sha256={a: hashlib.sha256(v).hexdigest() for a, v in values.items()},
                                     vs_wide={a: q8.delta(values['wide'], values[a]) for a in ARMS[1:]}))
        controls = {a: read_measures(f, name) for a, f in streams.items()}
    return dict(rows=rows, controls=controls)


def comparison(plan, plan_sha, quant_root, scratch):
    validate_request(plan['request'])
    if plan.get('q8_control') != CONTROL or sys.byteorder != 'little':
        raise ValueError('wrong Q8 arithmetic or platform')
    verify_scratch(scratch)
    cases = q8.cases()
    require_control({f'{name}.{k}': artifact.file_digest(scratch/'wide'/f'{name}.{k}.native.f32le')
                     for name, case in cases.items() for k in artifact.matrix_shapes(case)})
    matrices = {}
    for name, case in cases.items():
        for key, shape in artifact.matrix_shapes(case).items():
            item = q8.compare_arms(quant_root, case, key, shape, scratch, ARMS)
            matrices[f'{name}.{key}'] = item
    require_control({k: m['arms']['wide']['sha256'] for k, m in matrices.items()})
    tap = matrices['window.tap37']
    row = tap['arms']['wide']['rows'][0]
    if row['within_frozen_limits'] or row['errors']['max_abs'] != 6.5 or tap['limits']['max_abs'] != 5.60888671875:
        raise ValueError('original wide tap37 failure did not reproduce')
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, control=CONTROL, chunks=q8.CHUNKS,
                  wide_reproduced=True, traces={name: trace(scratch, name) for name in cases},
                  bf16_fidelity_limits=q8.formats.Q8_FIDELITY,
                  runtime_sha256=artifact.file_digest(scratch/'runtime.json'), matrices=matrices)
    if len(canonical(report)) > MAX_REPORT:
        raise ValueError('Q8 equations report exceeds cap')
    return report


def verify_report(plan, report, plan_sha, quant_root, scratch):
    if canonical(report) != canonical(comparison(plan, plan_sha, quant_root, scratch)):
        raise ValueError('Q8 equation report differs from verified private scratch')


if __name__ == '__main__':
    q8.shared.guarded_comparison(*map(Path, sys.argv[1:]), comparison)
