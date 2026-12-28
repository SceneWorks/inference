"""Manual MLX Q8 v3 diagnostic. Neither arm is qualification evidence."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_mlx_components as shared
from scripts.ci import glimmer_mlx_rope_components as paired
from scripts.ci import glimmer_quant_reference_artifact as artifact, glimmer_quant_reference_formats as formats
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-q8-affine-mlx-cv-v1'
SCHEMA = 'glimmer-mlx-q8-affine-v1'
SCRIPT = 'scripts/ci/glimmer_mlx_q8_components.py'
SOURCES = (SCRIPT, shared.SCRIPT, paired.SCRIPT, 'scripts/ci/glimmer_w4a8_components.py',
           'crates/llm/mlx-llm/src/models/llama.rs',
           'crates/llm/mlx-llm/src/models/llama/glimmer_q8_diagnostic.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/packed.rs',
           'crates/llm/mlx-llm/src/provider/glimmer.rs',
           'crates/llm/mlx-llm/src/models/qwen35/qwen4.rs',
           'crates/layers/mlx-layers/src/llm_projection.rs',
           'crates/layers/mlx-layers/src/glimmer_q8.rs', 'crates/layers/mlx-layers/src/exec_policy.rs')
EARLIER = dict(source_sha='f7d5b69299ab3f7affb02e34048f96c126b5f516', run_id=51344757944,
               run_attempt=1, job_id=158626012446, artifact_id=17671488147,
               artifact_sha256='1ca6abc557b8f5350ce0678e465092cdf27c699eb9e32183506eaa19642e7a96',
               max_abs=2.933556079864502, limit=2.846834182739258)
# A single live FP32 activation, affine metadata and output cost < 256 MiB
# at [2048, 6656] x [19968, 6656]. Allow for materialization, both BF16
# outputs, reduction scratch and two independent 64-channel decoded strips.
EXTRA_BYTES = 1024**3
CONTROL = dict(environment={'MLX_ENABLE_TF32': '0'}, extra_bytes=EXTRA_BYTES, earlier=EARLIER)
MAX_REPORT = 512 * 1024
ARMS = ('stock', 'wide')
CHUNKS = {'short': [156, 1, 1, 1, 1, 1], 'window': [2048, 313, 1, 1, 1, 1, 1, 1]}
LAYERS = (0, 1, 13, 25, 37, 49)
SITES = ('q', 'k', 'v', 'attention_gate', 'mlp_gate', 'up')
PROBE = struct.Struct('<32s256f')


def validate_request(request):
    # Bind every field including both full source and archive coordinates.
    prior = dict(request, source_sha=EARLIER['source_sha'],
                 policy='glimmer-quant-native-mlx-nax-cv-validation-q8-resident-v3')
    if (request['policy'] != POLICY or hashlib.sha256(canonical(prior)).hexdigest() !=
            'd4af0715109c6e356d601897c2d66a0f9689fb2f07eaabbd7cebd13cdb85e4a2'):
        raise ValueError('expected exact earlier resident Q8 case, mode and references')


def bind(model, reference_files):
    if (hashlib.sha256(canonical(model)).hexdigest() != '410bded65b8d6cd0ed5d737bfb6f14d29efceee4c691f6f9a7176453deb86e0e'
            or hashlib.sha256(canonical(reference_files)).hexdigest() != '9d6e193776d73d2152aa66791f67236d53e495cdbcf4c5554e606f99f5a75b6a'):
        raise ValueError('wrong MLX Q8 v3 model or oracle closure')
    return CONTROL


def verify_prior(plan):
    shared.verify_failed_run(plan, EARLIER, 18120, 'window.logits')


def cases():
    selected = {c['name']: c for c in artifact.cases() if c['name'] in CHUNKS}
    for name, chunks in CHUNKS.items():
        case = selected[name]
        if (len(case['input_ids']) != sum(n for n in chunks if n > 1)
                or len(case['forced_ids']) != chunks.count(1) or case['media']
                or case['position_ids'] != list(range(sum(chunks)))):
            raise ValueError('wrong frozen MLX Q8 geometry')
    return selected


def sites(name):
    # All real prefill pieces and the first singleton, in native call order.
    for rows in CHUNKS[name]:
        for layer in LAYERS:
            for site in SITES:
                yield rows, layer, site
        if rows == 1:
            break


def inventory():
    files = {f'{name}.projections': PROBE.size * len(list(sites(name))) for name in CHUNKS}
    for name, case in cases().items():
        for key, (rows, width) in artifact.matrix_shapes(case).items():
            for arm in ARMS:
                files[f'{arm}/{name}.{key}.native.f32le'] = rows * width * 4
    return files


def verify_scratch(root):
    shared.verify_arm_files(root, inventory(), ARMS, 24 * 1024**2)
    shared.verify_runtime_fields(root)


def delta(a, b):
    diff = [x-y for x, y in zip(a, b, strict=True)]
    return dict(changed=sum(x != 0 for x in diff), max_abs=max(map(abs, diff)),
                rmse=math.sqrt(math.fsum(x*x for x in diff)/len(diff)))


def probes(path, name):
    rows = []
    data = path.read_bytes()
    for (n, layer, site), (digest, *values) in zip(sites(name), PROBE.iter_unpack(data), strict=True):
        if site in ('q', 'mlp_gate'):
            common = digest
        if (not any(digest) or digest != common or any(not math.isfinite(x) or struct.pack('<f', x)[:2] != b'\0\0'
                                                       for x in values)):
            raise ValueError('wrong MLX Q8 projection input or BF16 output')
        stock, wide, decoded, rounded = (values[i:i+64] for i in range(0, 256, 64))
        rows.append(dict(tokens=n, layer=layer, site=site, input_sha256=digest.hex(),
                         stock_vs_wide=delta(stock, wide), stock_vs_decoded=delta(stock, decoded),
                         stock_vs_rounded=delta(stock, rounded), wide_vs_decoded=delta(wide, decoded),
                         rounded_vs_decoded=delta(rounded, decoded)))
    return dict(sha256=hashlib.sha256(data).hexdigest(), rows=rows)


def compare_arms(quant_root, case, key, shape, scratch, arms):
    """Use the frozen two-arm comparator for each contrast with the first arm."""
    name = case['name']
    base, *alternatives = arms
    pairs = {a: paired.compare_matrix(quant_root, case, key, shape, scratch, (base, a)) for a in alternatives}
    for item in pairs.values():
        for group in (item['delta'], *(a['rows'] for a in item['arms'].values())):
            for row in group:
                del row['actual'], row['expected']
    item = pairs[alternatives[0]]
    if len(pairs) > 1:
        if any(p['arms'][base] != item['arms'][base] or p['limits'] != item['limits']
               or p['reference_sha256'] != item['reference_sha256'] for p in pairs.values()):
            raise ValueError('Q8 control or independent matrices changed between comparisons')
        item['delta'] = {a: p['delta'] for a, p in pairs.items()}
        item['arms'].update({a: p['arms'][a] for a, p in pairs.items()})
    if key == 'logits':
        # As in verify_native_rows, compare each actual arm directly with BF16.
        # Retain even losing arms so this cannot turn into qualification.
        for arm, result in item['arms'].items():
            _, _, _, result['bf16_fidelity'] = artifact.analyze_matrix(
                scratch / arm / f'{name}.logits.native.f32le', quant_root / f'{name}.logits.shadow.f32le',
                shape, quant_root.parent / 'bf16-reference' / f'{name}.logits.bf16.f32le', case['forced_ids'])
    return item


def comparison(plan, plan_sha, quant_root, scratch):
    validate_request(plan['request'])
    if plan.get('q8_control') != CONTROL or sys.byteorder != 'little':
        raise ValueError('wrong Q8 arithmetic or platform')
    verify_scratch(scratch)
    matrices, controls = {}, {}
    for name, case in cases().items():
        controls[name] = probes(scratch / f'{name}.projections', name)
        for key, shape in artifact.matrix_shapes(case).items():
            item = compare_arms(quant_root, case, key, shape, scratch, ARMS)
            matrices[f'{name}.{key}'] = item
    window = matrices['window.logits']
    first = window['arms']['stock']['rows'][0]
    short_ok = all(row['within_frozen_limits'] for k, m in matrices.items() if k.startswith('short.')
                   for row in m['arms']['stock']['rows'])
    observed, limit = first['errors']['max_abs'], window['limits']['max_abs']
    if not short_ok or first['within_frozen_limits'] or observed != EARLIER['max_abs'] or limit != EARLIER['limit']:
        raise ValueError(f'MLX Q8 stock did not reproduce the original failure: short_ok={short_ok}, '
                         f'window.logits row 0 max_abs={observed}, limit={limit}')
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, control=CONTROL,
                  original_failure_reproduced=True, chunks=CHUNKS, controls=controls,
                  bf16_fidelity_limits=formats.Q8_FIDELITY,
                  runtime_sha256=artifact.file_digest(scratch / 'runtime.json'), matrices=matrices)
    if len(canonical(report)) > MAX_REPORT:
        raise ValueError('MLX Q8 diagnostic exceeds report bound')
    return report


def verify_report(plan, report, plan_sha, quant_root, scratch):
    if canonical(report) != canonical(comparison(plan, plan_sha, quant_root, scratch)):
        raise ValueError('MLX Q8 diagnostic differs from scratch or frozen reference')


if __name__ == '__main__':
    shared.guarded_comparison(*map(Path, sys.argv[1:]), comparison)
