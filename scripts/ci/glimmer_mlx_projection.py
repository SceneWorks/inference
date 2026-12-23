"""Nonqualifying W4A8 image control. Only the two projected rows may change."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_mlx_components as shared, glimmer_mlx_rms_components as rms
from scripts.ci import glimmer_mlx_rope_components as paired, glimmer_quant_reference_artifact as artifact
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-w4a8-image-mlx-v1'
SCHEMA = 'glimmer-mlx-w4a8-image-v1'
SCRIPT = 'scripts/ci/glimmer_mlx_projection.py'
SOURCES = (SCRIPT, *rms.SOURCES, 'crates/llm/mlx-llm/src/models/llama/glimmer_components.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/image.rs',
           'crates/llm/mlx-llm/src/models/glimmer_vision.rs', 'crates/layers/mlx-layers/src/attention.rs',
           'crates/layers/mlx-layers/src/glimmer_int4.rs')
ARMS = ('stock', 'teacher')
METRICS = shared.METRICS | {f'layer0.{position}.q.{key}': n for position in (150, 151, 158)
                            for key, n in (('codes', shared.WIDTH), ('scale', 1))}
INJECTED = 'teacher/teacher.6656.f32le'
MAX_SCRATCH = 12 * 1024**2
MAX_REPORT = 256 * 1024
# The unaccepted run identifies the exact seven baseline matrices only.
# Every target, limit and injected feature comes from the pinned teacher.
OWNER = dict(run_id=51363566357, run_attempt=1, job_id=158691016329,
             source_sha='dd6c655dc1cdf168fc0b33a5dcb415b7d295b36f')
EARLIER = dict(max_abs=11., limit=7.039306640625,
               plan_sha256='60c5ad05c5aa3e0ec68e4b7681711f0059ffec9e3e5ce00f9fc0be517b15e961',
               matrices_sha256='c297931ac2ec40ffd535aa61d3b42c0cfa03d9c9c81456fe63d128b6edecdf46')


def validate_request(request, policy=POLICY):
    prior = dict(request, policy='glimmer-quant-native-mlx-nax-packed-resident-v1',
                 source_sha=OWNER['source_sha'])
    failure = prior.pop('prior_failure', None)
    if (not isinstance(failure, dict) or set(failure) != OWNER.keys() | {'artifact_id', 'artifact_sha256', 'archive_bytes'}
            or canonical({key: failure[key] for key in OWNER}) != canonical(OWNER)
            or type(failure['artifact_id']) is not int or not 0 < failure['artifact_id'] < 2**63
            or type(failure['archive_bytes']) is not int or not 0 < failure['archive_bytes'] <= 4 * 1024**2
            or not isinstance(failure['artifact_sha256'], str) or not re.fullmatch('[0-9a-f]{64}', failure['artifact_sha256'])):
        raise ValueError('wrong W4A8 prior failure coordinate')
    if (request['policy'] != policy or hashlib.sha256(canonical(prior)).hexdigest() !=
            '7710ac6535032d760bad1fca6918eab79f2bd961d21b4093c7d166f9c2a6dd35'):
        raise ValueError('wrong original W4A8 image request or references')
    return dict(EARLIER, **failure)


def bind(request, model, reference_files, policy=POLICY):
    if (hashlib.sha256(canonical(model)).hexdigest() != '4950abe78910b04c7d3a9b9ba1c0cf3769f177de9161bec8fb7d4882a4f13c30'
            or hashlib.sha256(canonical(reference_files)).hexdigest() != 'a43dcd6e476f886ba7eac4b0cbbb4543d9dd640ca5133412367b8712f4aaf8e7'):
        raise ValueError('wrong original W4A8 image model or oracle closure')
    return validate_request(request, policy)


def verify_prior(plan, policy=POLICY):
    # Both online stages authenticate the original refusal. The independent
    # comparison remains offline and receives the same sealed plan.
    from scripts.ci import glimmer_quant_native as native
    earlier = bind(plan['request'], plan['model'], plan['reference_files'], policy)
    if canonical(plan['projection_control']) != canonical(earlier):
        raise ValueError('wrong original W4A8 image coordinate')
    job, text, logs = shared.verify_failed_run(plan, earlier, earlier['archive_bytes'], 'image.tap25')
    steps = {step['name']: step['conclusion'] for step in job['steps']}
    if (steps.get('Execute exact MLX proof with independent oracle') != 'failure'
            or steps.get("Remove only this attempt's private INT4 snapshot after evidence upload") != 'success'
            or text.count('Glimmer MLX FP32 vector RMS reduction and BF16 rounding verified') != 1):
        raise ValueError('wrong original W4A8 image execution or cleanup')
    # Bind the artifact to this exact job and attempt, even if a later
    # workflow retry were to replace an identically named artifact.
    if (f"GLIMMER_QUANT_NATIVE_PLAN_SHA256: {earlier['plan_sha256']}".encode() not in logs
            or logs.count(f"SHA256 digest of uploaded artifact is {earlier['artifact_sha256']}".encode()) != 1
            or logs.count(f"Final size is {earlier['archive_bytes']} bytes. Artifact ID is {earlier['artifact_id']}".encode()) != 1):
        raise ValueError('wrong original W4A8 plan or artifact upload')
    name = native.local_int4.owner_name(earlier['run_id'], earlier['run_attempt'])
    # dev-host: allow-path historical verified-local reader receipt on the primary Mac
    snapshot = f"/Volumes/DevHost/dev-host/t/{name}/{plan['staged_model']['revision']}"
    native.verify_loaded_shards(plan, native.assess_inputs(plan['proof'], text), snapshot)


def case():
    image = rms.cases()['image']
    if len(image['media']) != 1 or image['media'][0]['token_ranges'] != [[150, 152]]:
        raise ValueError('wrong frozen image span')
    return image


def inventory():
    sizes = {INJECTED: 2 * shared.WIDTH * 4}
    for arm in ARMS:
        for key, (rows, width) in artifact.matrix_shapes(case()).items():
            sizes[f'{arm}/image.{key}.native.f32le'] = rows * width * 4
        sizes[f'{arm}/{shared.ADDS}'] = len(shared.RESIDUALS) * shared.WIDTH * 4
    return sizes


def verify_scratch(root):
    sizes = inventory()
    for arm in ARMS:
        name = f'{arm}/components.json'
        size = (root / name).lstat().st_size
        if not 0 < size <= 65536:
            raise ValueError('unbounded image component trace')
        sizes[name] = size
    shared.verify_arm_files(root, sizes, ARMS, MAX_SCRATCH)
    shared.verify_runtime_fields(root)
    traces = {arm: shared.verify_trace(root / arm, 'image.tap25.native.f32le',
                                       ('image', 25, 158, 159), METRICS) for arm in ARMS}
    check_text_control(traces)
    return traces


def check_text_control(traces):
    for operand in ('codes', 'scale'):
        key = f'layer0.158.q.{operand}'
        if traces['stock']['metrics'][key] != traces['teacher']['metrics'][key]:
            raise ValueError('unchanged pre-attention text row differs across projection arms')


def require_stock(matrices):
    digests = {f'{name}.native.f32le': item['arms']['stock']['sha256'] for name, item in matrices.items()}
    if hashlib.sha256(canonical(digests)).hexdigest() != EARLIER['matrices_sha256']:
        raise ValueError('W4A8 stock arm differs from the observed seven image matrices')
    failure = matrices['image.tap25']['arms']['stock']['rows'][0]
    if (failure['within_frozen_limits'] or failure['errors']['max_abs'] != EARLIER['max_abs']
            or matrices['image.tap25']['limits']['max_abs'] != EARLIER['limit']):
        raise ValueError('W4A8 image control did not reproduce the observed error')


def require_control(matrices, injected):
    require_stock(matrices)
    projection = matrices['image.projection']
    if (injected != projection['reference_sha256']
            or projection['arms']['stock']['sha256'] != projection['arms']['teacher']['sha256']):
        raise ValueError('changed native tower or wrong teacher injection')


def comparison(plan, plan_sha, quant_root, scratch):
    earlier = validate_request(plan['request'])
    if canonical(plan['projection_control']) != canonical(earlier):
        raise ValueError('wrong bound W4A8 image failure')
    traces = verify_scratch(scratch)
    image = case()
    matrices = {f'image.{key}': paired.compare_matrix(quant_root, image, key, shape, scratch, ARMS)
                for key, shape in artifact.matrix_shapes(image).items()}
    injected = artifact.file_digest(scratch / INJECTED)
    require_control(matrices, injected)
    result = dict(schema=SCHEMA, accepted=False, earlier=earlier, plan_sha256=plan_sha,
                  case_sha256=hashlib.sha256(canonical(image)).hexdigest(), chunks=[159, 1, 1, 1, 1, 1],
                  runtime_sha256=artifact.file_digest(scratch / 'runtime.json'),
                  injected_sha256=injected, same_input=traces, matrices=matrices)
    if len(canonical(result)) > MAX_REPORT:
        raise ValueError('unbounded W4A8 image report')
    return result


def verify_report(plan, report, plan_sha, quant_root, scratch):
    if canonical(report) != canonical(comparison(plan, plan_sha, quant_root, scratch)):
        raise ValueError('W4A8 image report differs from sealed rows or independent reference')


if __name__ == '__main__':
    shared.guarded_comparison(*map(Path, sys.argv[1:]), comparison)
