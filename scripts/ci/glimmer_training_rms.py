"""Manual CUDA and MLX training RMS experiments. No result is a qualification."""
import json
import math
from pathlib import Path
import re

from scripts.ci import glimmer_training_artifact as artifact, model_inference_proofs as native

MODE = 'rms-diagnostic'
POLICIES = {'candle-cuda': 'gpu1', 'mlx': 'mlx-nax-cv-validation-bf16-512-v1'}
SCHEMA = 'glimmer-training-rms-diagnostic-v1'
REFERENCE = dict(source_sha='bdac9ad52ce2cbd41e899c333a10598292b0b593', gpu=1,
                 run_id=51250600832, run_attempt=1, artifact_id=17630019384,
                 artifact_sha256='6fd428c29733986cc32c982802352daca27dd4ea1b3d5b48d4c23238f419f3f4')
RECEIPT = '17325e2222e1f8ee082b6d7ab72365e41422606297e6b419e821daae7dacb553'
SCRIPT = 'scripts/ci/glimmer_training_rms.py'
SOURCES = {
    'candle-cuda': [
        SCRIPT,
        *('crates/kernels/candle-quant-kernels/src/'+path for path in
          ('glimmer_rms.cu', 'glimmer_rms.rs', 'glimmer_rms_diagnostic.cu')),
        *('crates/llm/candle-llm/src/models/llama/'+path for path in
          ('glimmer_rms.rs', 'glimmer_rms/diagnostic.rs', 'glimmer_training.rs',
           'glimmer_training/graph.rs', 'glimmer_training/objective.rs'))],
    'mlx': [
        SCRIPT, 'crates/layers/mlx-layers/src/strict_training.rs', 'crates/layers/mlx-layers/src/norm.rs',
        'crates/layers/mlx-layers/src/strict_training/diagnostic_rms.rs',
        'crates/llm/mlx-llm/src/models/llama.rs', 'crates/llm/mlx-llm/src/models/qwen35/training.rs'],
}


# Only the guarded MLX RMS experiment emits these fixed --nocapture markers.
# A failed process can stop after any prefix of either legitimate arm sequence.
_MLX_ARM = (
    'numerical', 'session', 'sft-plan', 'sft-stash', 'sft-head', 'sft-backward',
    'sft-optimizer', 'sft-digest', 'grpo-base', 'grpo-adapted', 'grpo-backward',
    'grpo-consistency', 'grpo-optimizer', 'grpo-digest', 'write', 'arm-release',
)
_START = ('metal', 'precision', 'allocation', 'vector', *_MLX_ARM)
_END = ('controls', 'final-release', 'device-witness')
_MLX_PATHS = (_START + _END, _START + ('saved', *_MLX_ARM) + _END)
_MARKER = b'GLIMMER_MLX_RMS_STAGE'
_NUMBER = rb'(0|[1-9][0-9]{0,14})'
_PEAK = re.compile(rb'MLX training peak=' + _NUMBER + rb' active_after_release=' + _NUMBER + rb' budget=' + _NUMBER)
_DROP = re.compile(rb'MLX post-drop process footprint=' + _NUMBER + rb' limit=' + _NUMBER)


def mlx_progress(raw, budget):
    """Report the last complete proof marker, never a panic or inferred failure."""
    seen = []
    arm = None
    release = None
    if not raw.endswith(b'\n'):
        return None
    for line in raw.split(b'\n'):
        if _MARKER in line:
            # Compare bytes against the next literal. No child-provided text
            # is decoded, interpolated or included in the public projection.
            step = next((path[len(seen)] for path in _MLX_PATHS
                         if len(seen) < len(path) and path[:len(seen)] == tuple(seen)
                         and line == _MARKER + b' ' + path[len(seen)].encode()), None)
            if step is None or (release is not None and
                                not 0 < release.get('footprint_bytes', 0) <= release['limit_bytes']):
                return None
            seen.append(step)
            if step in ('vector', 'saved'):
                arm = step
            elif step == 'controls':
                arm = None
            release = {} if step in ('arm-release', 'final-release') else None
        elif b'MLX training peak' in line:
            match = _PEAK.fullmatch(line)
            if release != {} or not match or int(match[3]) != budget:
                return None
            release.update(peak_bytes=int(match[1]), active_bytes=int(match[2]))
        elif b'MLX post-drop process footprint' in line:
            match = _DROP.fullmatch(line)
            # release() reaches the post-drop check only after its peak
            # and 128 MiB active-allocation assertions both passed.
            if (not release or 'footprint_bytes' in release or not match or not 0 < int(match[2]) <= budget
                    or not 0 < release['peak_bytes'] <= budget or release['active_bytes'] > 128 << 20):
                return None
            release.update(footprint_bytes=int(match[1]), limit_bytes=int(match[2]))
    if seen:
        return dict(stage=seen[-1], arm=arm, release=release or None)
    return None


def mlx_estimate(short, policy):
    # Six RMS sites in a single recomputed layer. Price 32 additional live
    # FP32 arrays per site at the widest shape, plus reductions and alignment.
    # The second pass also pays the entire first pass post-drop allowance.
    workspace = 3 << 30
    activation = 6 * 32 * short['max_seq_len'] * 6656 * 4
    peak = short['training_bytes'] + short['post_drop_allowance_bytes'] + workspace
    if activation > workspace or peak > policy['childFootprintCapBytes']:
        raise ValueError('MLX RMS workspace exceeds the bounded training policy')
    return dict(activation_bytes=activation, workspace_bytes=workspace, estimated_peak_bytes=peak)


def read(path: Path, root, cap):
    native.unlinked_path(path, root)
    if not path.is_file() or path.stat().st_nlink != 1 or not 0 < path.stat().st_size <= cap:
        raise ValueError('unsafe RMS diagnostic member')
    return path.read_bytes()


# The original 169-token SFT and 159-token GRPO history each backpropagate
# through four sandwich norms plus 32 query and two key heads per layer. The
# SFT probe makes two embedding passes. The positive-KL GRPO probe makes four
# (reference and adapted logits, then the same pair in the loss).
BLOCK_ROWS = 52 * (169 + 159)
MLX_ROWS = {
    # (width, actual comparison rows, rows with cotangents)
    'hidden32': (6656, 4 * BLOCK_ROWS + 2 * 169 + 4 * 159, 4 * BLOCK_ROWS),
    'head32': (128, 34 * BLOCK_ROWS, 34 * BLOCK_ROWS),
    'hidden64': (6656, 15, 15),
    'hidden512': (6656, 1, 1),
}


def valid_counts(backend, site, row):
    fields = {'rows', 'outputs_changed', 'backward_rows', 'cotangents_changed'}
    if backend == 'candle-cuda':
        fields.add('scales_changed')
    if not isinstance(row, dict) or row.keys() != fields or any(type(value) is not int for value in row.values()):
        return False
    if backend == 'mlx':
        # The fused MLX op exposes BF16 outputs and input derivatives.
        # Compare elements in those two tensors.
        width, rows, backward = MLX_ROWS[site]
        return (row['rows'] == rows and row['backward_rows'] == backward
                and 0 <= row['outputs_changed'] <= width * rows
                and 0 <= row['cotangents_changed'] <= width * backward)
    width = 6656 if site == 'hidden' else 128
    return (52 <= row['backward_rows'] <= row['rows'] <= 64 << 20
            and 0 <= row['scales_changed'] <= row['rows']
            and 0 <= row['outputs_changed'] <= width * row['scales_changed']
            and 0 <= row['cotangents_changed'] <= row['backward_rows'])


def controls(out, backend):
    arms = artifact.document(read(out / 'controls.json', out, 4096))
    if backend not in POLICIES or not isinstance(arms, list) or len(arms) not in (1, 2):
        raise ValueError('missing RMS control')
    sites = set(MLX_ROWS) if backend == 'mlx' else {'hidden', 'head'}
    for index, arm in enumerate(arms):
        if not isinstance(arm, dict) or set(arm) != {'saved', *sites} or arm['saved'] is not bool(index):
            raise ValueError('unexpected RMS arm')
        for site in sites:
            row = arm[site]
            if (not valid_counts(backend, site, row)
                    or any(row[k] != arms[0][site][k] for k in row.keys() - {'cotangents_changed'})):
                raise ValueError('incomplete or divergent RMS controls')
    changed = any(arms[0][site]['cotangents_changed'] for site in sites)
    names = ['vector', 'saved'] if changed else ['vector']
    if len(arms) != len(names) or {p.name for p in out.iterdir()} != {'controls.json', *names}:
        raise ValueError('saved arm required if and only if the actual cotangent changed')
    return dict(zip(names, arms, strict=True))


def rejected_metrics(error, name):
    # The sealed comparator returns these same metrics on pass, and raises
    # with a tuple and a list on failure. Never export its raw error text.
    prefix = name + ': max abs, RMSE, cosine distance '
    text = str(error)
    match = re.fullmatch(r'\(([0-9.eE+, -]+)\) exceed (\[[0-9.eE+, -]+\])', text[len(prefix):])
    if not text.startswith(prefix) or not match:
        raise ValueError('unexpected comparison failure')
    return dict(observed=json.loads('[' + match[1] + ']'), limits=json.loads(match[2]))


def ratios(metrics):
    observed, limits = metrics['observed'], metrics['limits']
    if (len(observed) != 3 or len(limits) != 3 or any(
            not math.isfinite(x) or x < 0 or not math.isfinite(limit) or limit <= 0
            or not math.isfinite(x/limit) for x, limit in zip(observed, limits, strict=True))):
        raise ValueError('invalid RMS comparison metrics')
    return [round(x/limit, 8) for x, limit in zip(observed, limits, strict=True)]


def result(out, context, reference, expected, matrix_failures, backend):
    if expected != RECEIPT or context.get('rms_diagnostic') is not True:
        raise ValueError('wrong RMS oracle or child context')
    ref = REFERENCE
    check = (reference, ref['source_sha'], ref['run_id'], ref['run_attempt'], ref['gpu'])
    if (artifact.verify_directory(*check) != expected
            or artifact.sha((reference / 'manifest.json').read_bytes()) != context['manifest']):
        raise ValueError('RMS training reference changed')
    arms = {}
    for name, counts in controls(out, backend).items():
        directory = out / name
        native.unlinked_path(directory, out)
        if {p.name for p in directory.iterdir()} != {'receipt.json', 'native.f32le'}:
            raise ValueError('unexpected RMS child inventory')
        data = read(directory / 'native.f32le', out, artifact.WIDTH)
        child = artifact.document(read(directory / 'receipt.json', out, 4096))
        sha = artifact.sha(data)
        if len(data) != artifact.WIDTH or child != dict(
                schema='native-glimmer-training-v1', mode='numerical', source=context['source'],
                manifest=context['manifest'], details=dict(native=sha)):
            raise ValueError('RMS child source or numerical inventory mismatch')
        rows = artifact.decode(data)
        forward = {k: artifact.sha(rows[k].tobytes()) for k in ('sft.logits', 'grpo.base', 'grpo.logits')}
        if arms and forward != arms['vector']['forward_sha256']:
            raise ValueError('the two backward controls changed the forward logits')
        first = None
        try:
            report = artifact.checked_result(*check, native=data)
        except ValueError as error:
            # Only a numerical bound rejection is an experimental result.
            for index, key in enumerate(artifact.spec.layout()):
                if str(error).startswith((key+': max abs, RMSE, cosine distance ', key+': scalar error ')):
                    first = index
                    break
            if first is None:
                raise
        else:
            if report['receipt_sha256'] != expected or report['native_sha256'] != sha:
                raise ValueError('unexpected RMS comparison identity')
        summary = matrix_failures(reference, expected, data, include_ratios=True)
        if (summary['matrix_rows'] != 145 or len(summary['ratios']) != 145
                or (first is None and summary['failed_rows'])):
            raise ValueError('incomplete RMS matrix projection')
        arms[name] = dict(controls=counts, native_sha256=sha, first_failed_field=first,
                          forward_sha256=forward, **summary)
    return dict(arms=arms, accepted=False)
