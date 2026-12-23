"""Nonqualifying W4A8 image control. Only the two projected rows may change."""
from __future__ import annotations

import hashlib
from pathlib import Path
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
EARLIER = dict(run_id=51363566357, source='dd6c655dc1cdf168fc0b33a5dcb415b7d295b36f',
               matrices_sha256='c297931ac2ec40ffd535aa61d3b42c0cfa03d9c9c81456fe63d128b6edecdf46')


def validate_request(request):
    if request['policy'] != POLICY:
        raise ValueError('wrong W4A8 image policy')
    rms.validate_request(dict(request, policy=rms.POLICY))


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


def require_control(matrices, injected):
    digests = {f'{name}.native.f32le': item['arms']['stock']['sha256'] for name, item in matrices.items()}
    if hashlib.sha256(canonical(digests)).hexdigest() != EARLIER['matrices_sha256']:
        raise ValueError('W4A8 stock arm differs from the observed seven image matrices')
    projection = matrices['image.projection']
    if (injected != projection['reference_sha256']
            or projection['arms']['stock']['sha256'] != projection['arms']['teacher']['sha256']):
        raise ValueError('changed native tower or wrong teacher injection')
    failure = matrices['image.tap25']['arms']['stock']['rows'][0]
    if (failure['within_frozen_limits'] or failure['errors']['max_abs'] != 11.
            or failure['errors']['max_abs'] <= matrices['image.tap25']['limits']['max_abs']):
        raise ValueError('W4A8 image control did not reproduce the observed error')


def comparison(plan, plan_sha, quant_root, scratch):
    validate_request(plan['request'])
    traces = verify_scratch(scratch)
    image = case()
    matrices = {f'image.{key}': paired.compare_matrix(quant_root, image, key, shape, scratch, ARMS)
                for key, shape in artifact.matrix_shapes(image).items()}
    injected = artifact.file_digest(scratch / INJECTED)
    require_control(matrices, injected)
    result = dict(schema=SCHEMA, accepted=False, earlier=EARLIER, plan_sha256=plan_sha,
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
