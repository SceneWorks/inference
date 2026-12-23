"""Nonqualifying W4A8 image replay. Each arm changes only one vision operation.

Run the same resident model three times serially, each with a fresh text cache.
Private files include 516 bounded stage records per arm and all seven original
image matrices. Only counts, differences, digests and gate metrics leave
the runner. Each stage is read one arm at a time with <= 13,312 FP32 elements
per arm. The alternate norm uses 32 bytes of threadgroup statistics per row.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_mlx_components as shared, glimmer_mlx_projection as image
from scripts.ci import glimmer_mlx_rope_components as paired, glimmer_quant_reference_artifact as artifact
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-w4a8-vision-mlx-v1'
SCHEMA = 'glimmer-mlx-w4a8-vision-v1'
SCRIPT = 'scripts/ci/glimmer_mlx_vision_components.py'
SOURCES = (SCRIPT, *image.SOURCES, 'crates/llm/mlx-llm/src/models/glimmer_vision/probe.rs',
           'crates/llm/mlx-llm/src/models/qwen35_vision.rs', 'crates/llm/mlx-llm/src/primitives/decode_kernels.rs',
           'crates/llm/mlx-llm/src/primitives/decode_kernels/vision_welford.rs')
ARMS = ('stock', 'device', 'welford')
MAX_SCRATCH = 96 * 1024**2
MAX_REPORT = 512 * 1024
HEADER = struct.Struct('<16sI')
# Invocation counters for actual Welford kernels and device frequency tables.
COUNTS = {'stock': (0, 0), 'device': (0, 1), 'welford': (102, 0)}
TRAILER = struct.Struct('<II')


def validate_request(request):
    return image.validate_request(request, POLICY)


def bind(request, model, reference_files):
    return image.bind(request, model, reference_files, POLICY)


def verify_prior(plan):
    image.verify_prior(plan, POLICY)


def stages():
    # One 2x4 patch grid, 16 heads of dimension 96, 50 vision blocks.
    hidden = 8 * 1536
    yield 'input', 8 * 1176
    for name in ('patch', 'position', 'sum', 'pre'):
        yield name, hidden
    yield 'frequencies', 24
    yield 'cos', 8 * 96
    yield 'sin', 8 * 96
    for i in range(50):
        for name in ('norm1', 'q', 'k', 'v', 'q_rope', 'k_rope', 'attention', 'residual', 'norm2', 'block'):
            yield f'layer{i}.{name}', hidden
    for name in ('post', 'merge'):
        yield name, hidden
    for name in ('fc1', 'gelu1', 'fc2', 'gelu2'):
        yield name, 2 * 4096
    for name in ('project', 'features'):
        yield name, 2 * shared.WIDTH


def inventory():
    trace_bytes = sum(HEADER.size + n*4 for _, n in stages()) + TRAILER.size
    sizes = {}
    for arm in ARMS:
        sizes[f'{arm}/vision.bin'] = trace_bytes
        for key, (rows, width) in artifact.matrix_shapes(image.case()).items():
            sizes[f'{arm}/image.{key}.native.f32le'] = rows * width * 4
    return sizes


def verify_scratch(root):
    shared.verify_arm_files(root, inventory(), ARMS, MAX_SCRATCH)
    shared.verify_runtime_fields(root)


def stage_comparison(streams):
    if sys.byteorder != 'little':
        raise ValueError('wrong MLX vision comparison byte order')
    first = {arm: None for arm in ARMS[1:]}
    results = {}
    for name, n in stages():
        expected = HEADER.pack(name.split('.')[-1].encode(), n)
        digests, changes = {}, {}
        for arm in ARMS:
            stream = streams[arm]
            if stream.read(HEADER.size) != expected:
                raise ValueError('wrong observed vision stage order or width')
            values = artifact.row(stream, n)  # finite FP32, logical row-major
            digests[arm] = hashlib.sha256(values.tobytes()).hexdigest()
            if arm == 'stock':
                stock = values
                continue
            if (name in ('input', 'patch', 'position', 'sum')
                    or arm == 'device' and name in ('pre', 'layer0.norm1', 'layer0.q', 'layer0.k', 'layer0.v')
                    or arm == 'welford' and name in ('frequencies', 'cos', 'sin')):
                if digests[arm] != digests['stock']:
                    raise ValueError('mismatched same-input vision controls')
            count = sum(a != b for a, b in zip(stock, values, strict=True))
            if count and first[arm] is None:
                first[arm] = name
            changes[arm] = dict(different=count, max_abs=max(abs(a-b) for a, b in zip(stock, values, strict=True)))
        results[name] = dict(elements=n, sha256=digests, vs_stock=changes)
    for arm in ARMS:
        if streams[arm].read(TRAILER.size + 1) != TRAILER.pack(*COUNTS[arm]):
            raise ValueError('wrong vision operator count or extra data')
    return dict(first_change=first, stages=results, operator_counts=COUNTS)


def comparison(plan, plan_sha, quant_root, scratch):
    earlier = validate_request(plan['request'])
    if canonical(plan['projection_control']) != canonical(earlier):
        raise ValueError('wrong bound vision control')
    verify_scratch(scratch)
    with ExitStack() as stack:
        trace = stage_comparison({a: stack.enter_context((scratch / a / 'vision.bin').open('rb')) for a in ARMS})
    geometry = image.case()
    comparisons = {}
    for candidate in ARMS[1:]:
        arms = ('stock', candidate)
        matrices = {f'image.{key}': paired.compare_matrix(quant_root, geometry, key, shape, scratch, arms)
                    for key, shape in artifact.matrix_shapes(geometry).items()}
        image.require_stock(matrices)
        failures = [(name, i) for name, matrix in matrices.items()
                    for i, row in enumerate(matrix['arms']['stock']['rows']) if not row['within_frozen_limits']]
        if failures != [('image.tap25', 0)]:
            raise ValueError('wrong stock vision failure set')
        for arm in arms:
            if matrices['image.projection']['arms'][arm]['sha256'] != trace['stages']['features']['sha256'][arm]:
                raise ValueError('vision features differ from the observed native projection')
        comparisons[candidate] = matrices
    report = dict(schema=SCHEMA, accepted=False, earlier=earlier, plan_sha256=plan_sha,
                  case_sha256=hashlib.sha256(canonical(geometry)).hexdigest(), chunks=[159, 1, 1, 1, 1, 1],
                  runtime_sha256=artifact.file_digest(scratch / 'runtime.json'), trace=trace, comparisons=comparisons)
    if len(canonical(report)) > MAX_REPORT:
        raise ValueError('unbounded W4A8 vision report')
    return report


def verify_report(plan, report, plan_sha, quant_root, scratch):
    if canonical(report) != canonical(comparison(plan, plan_sha, quant_root, scratch)):
        raise ValueError('W4A8 vision report differs from the recorded stages or independent reference')


if __name__ == '__main__':
    shared.guarded_comparison(*map(Path, sys.argv[1:]), comparison)
