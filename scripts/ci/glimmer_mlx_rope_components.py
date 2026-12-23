"""Manual Glimmer W4A8 regression comparison of legacy host and production Metal RoPE."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_mlx_components as shared
from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-w4a8-rope-mlx-v1'
SCHEMA = 'glimmer-mlx-w4a8-tool-rope-v2'
SCRIPT = 'scripts/ci/glimmer_mlx_rope_components.py'
SOURCES = (SCRIPT, shared.SCRIPT, 'scripts/ci/glimmer_w4a8_components.py',
           'crates/llm/mlx-llm/src/models/llama.rs',
           'crates/llm/mlx-llm/src/models/llama/glimmer_rope_diagnostic.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/packed.rs',
           'crates/llm/mlx-llm/src/provider/glimmer.rs', 'crates/llm/mlx-llm/src/models/qwen35/qwen4.rs',
           'crates/llm/mlx-llm/src/config.rs', 'crates/llm/mlx-llm/src/primitives/rope.rs',
           'crates/layers/mlx-layers/src/rope.rs', 'crates/contracts/gen-core/src/layer_kit.rs')
CHUNKS = (724, 1, 1, 1, 1, 1)
ARMS = ('host', 'device')
WIDTHS = {'logits': 202048, **{f'tap{i}': 6656 for i in (1, 13, 25, 37, 49)}}
ROWS = len(CHUNKS)
DIM = 128
MAX_SCRATCH = 12 * 1024**2
MAX_REPORT = 256 * 1024
# Earlier unaccepted diagnostic, used only to establish whether the ordinary
# arm reproduces the observed failing predictor. It defines no tolerance.
EARLIER = dict(run_id=51303321052, artifact_id=17651195416,
               artifact_sha256='07d29950bfdbb6347d73f7d81f40a73e43058efd63bc0d1646531397b200fdbc',
               tap37_sha256='31b22f9433b94e428b81db507f3e81f163295bdb1ae289f99364eea58b6fc7c3')


def validate_request(request):
    if request['policy'] != POLICY:
        raise ValueError('wrong MLX RoPE diagnostic policy')
    shared.validate_request(dict(request, policy=shared.POLICY))


def frequency_float(bits):
    if type(bits) is not int or not 0 <= bits <= 0xffffffff:
        raise ValueError('wrong FP32 frequency bits')
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def verify_frequencies(value):
    if set(value) != {'host_bits', 'device_bits', 'cos', 'sin'}:
        raise ValueError('wrong RoPE frequency inventory')
    for arm in ARMS:
        bits = value[f'{arm}_bits']
        if not isinstance(bits, list) or len(bits) != DIM // 2:
            raise ValueError('wrong RoPE frequency count')
        freqs = [frequency_float(x) for x in bits]
        if freqs[0] != 1. or any(not math.isfinite(x) or x <= 0 for x in freqs) or any(
                a <= b for a, b in zip(freqs, freqs[1:])):
            raise ValueError('wrong positive decreasing RoPE schedule')
    for table in ('cos', 'sin'):
        row = value[table]
        if (set(row) != {'host_sha256', 'device_sha256', 'changed', 'max_abs', 'first'}
                or not all(shared.digest(row[f'{a}_sha256']) for a in ARMS)
                or type(row['changed']) is not int or not 0 <= row['changed'] <= sum(CHUNKS) * DIM
                or type(row['max_abs']) not in (int, float) or not 0 <= row['max_abs'] <= 2.
                or (row['first'] is None) != (row['changed'] == 0)
                or (row['host_sha256'] == row['device_sha256']) != (row['changed'] == 0)):
            raise ValueError('wrong RoPE trigonometric comparison')
        witness = row['first']
        if witness is not None:
            if (set(witness) != {'position', 'lane', 'host_bits', 'device_bits'}
                    or type(witness['position']) is not int or not 0 <= witness['position'] < sum(CHUNKS)
                    or type(witness['lane']) is not int or not 0 <= witness['lane'] < DIM
                    or witness['host_bits'] == witness['device_bits']):
                raise ValueError('wrong first RoPE table difference')
            a, b = (frequency_float(witness[f'{arm}_bits']) for arm in ARMS)
            if not all(-1. <= v <= 1. for v in (a, b)) or abs(a-b) > row['max_abs']:
                raise ValueError('wrong RoPE table witness values')
        elif row['max_abs'] != 0:
            raise ValueError('identical RoPE tables have nonzero numerical error')


def inventory():
    return {f'{arm}/tool.{key}.native.f32le': ROWS * width * 4
            for arm in ARMS for key, width in WIDTHS.items()}


def verify_scratch(root):
    metadata = {'runtime.json': 16384, 'frequencies.json': 16384}
    if (linked(root) or not root.is_dir() or {p.name for p in root.iterdir()} != set(metadata) | set(ARMS)):
        raise ValueError('wrong MLX RoPE diagnostic directory')
    total = 0
    for name, limit in metadata.items():
        p = root / name
        if linked(p) or not p.is_file() or p.stat().st_nlink != 1 or not 0 < p.stat().st_size <= limit:
            raise ValueError('wrong MLX RoPE metadata size')
        total += p.stat().st_size
    paths = inventory()
    for arm in ARMS:
        folder = root / arm
        if linked(folder) or not folder.is_dir() or {f'{arm}/{p.name}' for p in folder.iterdir()} != {
                name for name in paths if name.startswith(arm + '/')}:
            raise ValueError('wrong MLX RoPE arm inventory')
    for name, size in paths.items():
        p = root / name
        if linked(p) or not p.is_file() or p.stat().st_nlink != 1 or p.stat().st_size != size:
            raise ValueError('wrong MLX RoPE diagnostic matrix size')
        total += size
    if total > MAX_SCRATCH:
        raise ValueError('MLX RoPE diagnostic scratch exceeds cap')
    value = artifact.read_json(root / 'frequencies.json')
    verify_frequencies(value)
    return value


def row_comparison(a, b):
    errors = dict(zip(artifact.METRICS, artifact.distances(a, b)[0], strict=True))
    channel = max(range(len(a)), key=lambda i: abs(a[i] - b[i]))
    return dict(errors=errors, worst_channel=channel, expected=a[channel], actual=b[channel],
                expected_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                actual_sha256=hashlib.sha256(b.tobytes()).hexdigest())


def compare_matrix(quant_root, geometry, key, shape, scratch, names):
    """Compare two observed arms against the same frozen reference and each other."""
    first, second = names
    count, width = shape
    reference = artifact.matrix_record(quant_root, geometry, key, [count, width], quant_root.parent / 'bf16-reference')
    paths = {a: scratch / a / f"{geometry['name']}.{key}.native.f32le" for a in names}
    arms = {a: dict(sha256=artifact.file_digest(paths[a]), rows=[]) for a in names}
    delta = []
    with (quant_root / reference['file']).open('rb') as f, paths[first].open('rb') as h, paths[second].open('rb') as d:
        for i in range(count):
            expected, baseline, candidate = (artifact.row(s, width) for s in (f, h, d))
            for a, observed in [(first, baseline), (second, candidate)]:
                row = row_comparison(expected, observed)
                stable = key != 'logits' or reference['margins'][i] <= 2 * reference['limits']['max_abs'] or (
                    max(range(width), key=lambda j: (observed[j], -j)) == reference['top_ids'][i])
                row['within_frozen_limits'] = bool(stable and all(
                    metric <= reference['limits'][name] for name, metric in row['errors'].items()))
                arms[a]['rows'].append(row)
            delta.append(row_comparison(baseline, candidate))
    return dict(reference_sha256=reference['sha256'], limits=reference['limits'], arms=arms, delta=delta)


def comparison(plan, plan_sha, quant_root, scratch):
    validate_request(plan['request'])
    geometry = shared.case()
    if sys.byteorder != 'little' or len(geometry['position_ids']) != sum(CHUNKS):
        raise ValueError('wrong MLX RoPE diagnostic platform or frozen geometry')
    frequencies = verify_scratch(scratch)
    records = {}
    for key, width in WIDTHS.items():
        records[key] = compare_matrix(quant_root, geometry, key, [ROWS, width], scratch, ARMS)
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, case_sha256=hashlib.sha256(canonical(geometry)).hexdigest(),
                  comparison='MLX-legacy-host-versus-production-Metal-FP32-positive-power-reciprocal', chunks=CHUNKS,
                  earlier=EARLIER, earlier_tap37_reproduced=records['tap37']['arms']['host']['sha256'] == EARLIER['tap37_sha256'],
                  runtime_sha256=artifact.file_digest(scratch / 'runtime.json'),
                  frequencies_sha256=artifact.file_digest(scratch / 'frequencies.json'), frequencies=frequencies, matrices=records)
    if len(canonical(report)) > MAX_REPORT:
        raise ValueError('MLX RoPE diagnostic report exceeds cap')
    return report


def verify_report(plan, report, plan_sha, quant_root, scratch):
    if canonical(report) != canonical(comparison(plan, plan_sha, quant_root, scratch)):
        raise ValueError('MLX RoPE diagnostic differs from exact guarded scratch or frozen reference')


if __name__ == '__main__':
    shared.guarded_comparison(*map(Path, sys.argv[1:]), comparison)
