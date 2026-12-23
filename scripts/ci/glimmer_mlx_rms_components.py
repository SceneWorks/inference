"""Manual, never-qualifying MLX RMS comparison on the observed W4A8 regression."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_local_int4, glimmer_mlx_components as shared
from scripts.ci import glimmer_mlx_rope_components as paired
from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-w4a8-rms-mlx-v1'
SCHEMA = 'glimmer-mlx-w4a8-rms-v1'
SCRIPT = 'scripts/ci/glimmer_mlx_rms_components.py'
SOURCES = (SCRIPT, *paired.SOURCES, 'crates/llm/mlx-llm/src/models/llama/glimmer_rms_diagnostic.rs',
           'crates/llm/mlx-llm/src/primitives/nn.rs', 'crates/layers/mlx-layers/src/norm.rs')
ARMS = ('stock', 'vector')
PROMPTS = {'short': 156, 'image': 159, 'tool': 724}
MAX_SCRATCH = 48 * 1024**2
MAX_REPORT = 512 * 1024
# Bind the control to the actual 19 closed files, including image projection.
# Earlier unaccepted rows supply no target values or tolerances.
EARLIER = dict(run_id=51318407478, source='b0a1c6f86b881f08295404794858455d9abc97c3',
               matrices_sha256='3b54087c4018a2cffd702dd4d4d21c15994f30a52b86ebcb53bc813e0d56e544')
REFERENCE = {'quant_reference': (51236014013, 'e4b5263caa5bc6022b51999f8eb47acf9147ab8b3fe161c256129061ecb58d63'),
             'bf16_reference': (51218531251, '514acfe85f7710fb7de0cff2d810ecc099db6842194e04c2994722734c5ecfe5')}


def validate_request(request):
    if request['policy'] != POLICY or request.get('materialization') != glimmer_local_int4.POLICY:
        raise ValueError('RMS comparison requires verified local MLX INT4')
    shared.validate_request(dict(request, policy=shared.POLICY))
    for key, (run, digest) in REFERENCE.items():
        ref = request.get(key)
        if not isinstance(ref, dict) or ref.get('run_id') != run or ref.get('artifact_sha256') != digest:
            raise ValueError('RMS comparison requires the original references')


def cases():
    selected = {c['name']: c for c in artifact.cases() if c['name'] in PROMPTS}
    for name, n in PROMPTS.items():
        c = selected.get(name)
        if (not c or len(c['input_ids']) != n or len(c['forced_ids']) != 5
                or c['position_ids'] != list(range(n+5))
                or artifact.matrix_shapes(c).get('projection') != ([2, 6656] if name == 'image' else None)):
            raise ValueError('wrong frozen MLX RMS geometry')
    return selected


def sites():
    # Order matches the Rust trace's (predictor, site, call within site).
    for step in (0, 1):
        yield step, 'embedding', 6656, 1.e-5, False
        for layer in (0, 25, 37):
            for stage in ('pre_attn', 'post_attn', 'pre_ffn', 'post_ffn'):
                yield step, f'{layer}.{stage}', 6656, (1.e-8 if stage.startswith('post') else 1.e-5), True
        for head in ('query', 'key'):
            for layer in (0, 25, 37):
                yield step, f'{layer}.{head}', 128, 1.e-5, False


def inventory():
    size = sum(4 * (2 + (3 + affine) * width) for _, _, width, _, affine in sites())
    result = {f'{name}.rms.f32le': size for name in PROMPTS}
    for name, case in cases().items():
        for key, (rows, width) in artifact.matrix_shapes(case).items():
            for arm in ARMS:
                result[f'{arm}/{name}.{key}.native.f32le'] = rows * width * 4
    return result


def verify_scratch(root):
    files = inventory()
    names = {'runtime.json'} | {name.split('/')[0] for name in files}
    for folder in ('', *ARMS):
        path = root / folder
        expected = names if not folder else {n.split('/')[1] for n in files if n.startswith(folder + '/')}
        if linked(path) or not path.is_dir() or {p.name for p in path.iterdir()} != expected:
            raise ValueError('wrong MLX RMS diagnostic inventory')
    for name, size in (files | {'runtime.json': None}).items():
        p = root / name
        if (linked(p) or not p.is_file() or p.stat().st_nlink != 1
                or not (0 < p.stat().st_size <= 16384 if size is None else p.stat().st_size == size)):
            raise ValueError('wrong MLX RMS diagnostic file or size')
    if sum(files.values()) + 16384 > MAX_SCRATCH:
        raise ValueError('MLX RMS diagnostic scratch exceeds cap')


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def vector_mean(x):
    """Independent scalar reconstruction of PyTorch 2.11's FP32 full-row mean."""
    if len(x) not in (6656, 128):
        raise ValueError('unsupported RMS row width')
    partial = [0.] * 128
    for i, value in enumerate(x):
        j = i % 128
        partial[j] = f32(partial[j] + f32(value * value))
    lanes = []
    for j in range(0, 128, 4):
        a, b, c, d = partial[j:j+4]
        lanes.append(f32(f32(f32(a+b)+c)+d))
    while len(lanes) > 1:
        half = len(lanes) // 2
        lanes = [f32(a+b) for a, b in zip(lanes[:half], lanes[half:], strict=True)]
    return f32(lanes[0] * f32(1./len(x)))


def bf16(value):
    word, = struct.unpack('<I', struct.pack('<f', value))
    return struct.unpack('<f', struct.pack('<I', (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000))[0]


def controls(path):
    result = []
    with path.open('rb') as stream:
        for step, site, width, eps, affine in sites():
            actual_eps, mean = artifact.row(stream, 2)
            x = artifact.row(stream, width)
            scale = artifact.row(stream, width) if affine else [1.] * width
            stock, vector = (artifact.row(stream, width) for _ in range(2))
            if actual_eps != f32(eps) or mean != vector_mean(x):
                raise ValueError(f'wrong MLX vector mean or epsilon at {step}/{site}')
            if any(v != bf16(v) for plane in (x, stock, vector) for v in plane):
                raise ValueError('wrong MLX RMS BF16 input or output')
            # Count rather than assume identical Metal and host reciprocal sqrt.
            inv = f32(1./math.sqrt(f32(mean+actual_eps)))
            expected = [bf16(f32(v*inv)*w) for v, w in zip(x, scale, strict=True)]
            result.append(dict(predictor=step, site=site, width=width, mean=mean,
                               input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                               changed=sum(a != b for a, b in zip(stock, vector, strict=True)),
                               max_abs=max(abs(a-b) for a, b in zip(stock, vector, strict=True)),
                               **{f'{arm}_vs_host': sum(a != b for a, b in zip(y, expected, strict=True))
                                  for arm, y in zip(ARMS, (stock, vector), strict=True)}))
        if stream.read(1):
            raise ValueError('trailing RMS controls')
    return dict(sha256=artifact.file_digest(path), rows=result)


def require_baseline(digests):
    if len(digests) != 19 or hashlib.sha256(canonical(digests)).hexdigest() != EARLIER['matrices_sha256']:
        raise ValueError('stock RMS arm differs from the closed original MLX native matrices')


def comparison(plan, plan_sha, quant_root, scratch):
    validate_request(plan['request'])
    verify_scratch(scratch)
    if sys.byteorder != 'little':
        raise ValueError('expected little-endian Metal host')
    matrices, baseline, probes = {}, {}, {}
    for name, case in cases().items():
        probes[name] = controls(scratch / f'{name}.rms.f32le')
        for key, shape in artifact.matrix_shapes(case).items():
            item = paired.compare_matrix(quant_root, case, key, shape, scratch, ARMS)
            baseline[f'{name}.{key}.native.f32le'] = item['arms']['stock']['sha256']
            if key == 'projection' and item['arms']['stock']['sha256'] != item['arms']['vector']['sha256']:
                raise ValueError('MLX RMS arms changed the vision projection')
            matrices[f'{name}.{key}'] = item
    require_baseline(baseline)
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, earlier=EARLIER,
                  comparison='MLX-stock-vs-full-teacher-FP32-mean-text-embedding-block-and-QK',
                  cases_sha256=hashlib.sha256(canonical(cases())).hexdigest(),
                  chunks={name: [n, 1, 1, 1, 1, 1] for name, n in PROMPTS.items()},
                  runtime_sha256=artifact.file_digest(scratch / 'runtime.json'),
                  controls=probes, matrices=matrices)
    if len(canonical(report)) > MAX_REPORT:
        raise ValueError('MLX RMS report exceeds cap')
    return report


def verify_report(plan, report, plan_sha, quant_root, scratch):
    if canonical(report) != canonical(comparison(plan, plan_sha, quant_root, scratch)):
        raise ValueError('MLX RMS diagnostic differs from verified scratch or original reference')


if __name__ == '__main__':
    shared.guarded_comparison(*map(Path, sys.argv[1:]), comparison)
