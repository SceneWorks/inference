"""Manual CUDA training RMS experiment. No result is a qualification."""
import json
import math
from pathlib import Path
import re

from scripts.ci import glimmer_training_artifact as artifact, model_inference_proofs as native

MODE = 'rms-diagnostic'
SCHEMA = 'glimmer-training-rms-diagnostic-v1'
REFERENCE = dict(source_sha='bdac9ad52ce2cbd41e899c333a10598292b0b593', gpu=1,
                 run_id=51250600832, run_attempt=1, artifact_id=17630019384,
                 artifact_sha256='6fd428c29733986cc32c982802352daca27dd4ea1b3d5b48d4c23238f419f3f4')
RECEIPT = '17325e2222e1f8ee082b6d7ab72365e41422606297e6b419e821daae7dacb553'
SOURCES = ['scripts/ci/glimmer_training_rms.py',
           *('crates/kernels/candle-quant-kernels/src/'+path for path in
             ('glimmer_rms.cu', 'glimmer_rms.rs', 'glimmer_rms_diagnostic.cu')),
           *('crates/llm/candle-llm/src/models/llama/'+path for path in
             ('glimmer_rms.rs', 'glimmer_rms/diagnostic.rs', 'glimmer_training.rs',
              'glimmer_training/graph.rs', 'glimmer_training/objective.rs'))]


def read(path: Path, root, cap):
    native.unlinked_path(path, root)
    if not path.is_file() or path.stat().st_nlink != 1 or not 0 < path.stat().st_size <= cap:
        raise ValueError('unsafe RMS diagnostic member')
    return path.read_bytes()


def controls(out):
    arms = artifact.document(read(out / 'controls.json', out, 4096))
    if not isinstance(arms, list) or len(arms) not in (1, 2):
        raise ValueError('missing RMS control')
    for index, arm in enumerate(arms):
        if set(arm) != {'saved', 'hidden', 'head'} or arm['saved'] is not bool(index):
            raise ValueError('unexpected RMS arm')
        for width, columns in (('hidden', 6656), ('head', 128)):
            row = arm[width]
            if (set(row) != {'rows', 'scales_changed', 'outputs_changed', 'backward_rows', 'cotangents_changed'}
                    or any(type(value) is not int for value in row.values())
                    or not 52 <= row['backward_rows'] <= row['rows'] <= 64 << 20
                    or not 0 <= row['scales_changed'] <= row['rows']
                    or not 0 <= row['outputs_changed'] <= columns * row['scales_changed']
                    or not 0 <= row['cotangents_changed'] <= row['backward_rows']
                    or any(row[k] != arms[0][width][k] for k in ('rows', 'scales_changed', 'outputs_changed', 'backward_rows'))):
                raise ValueError('incomplete or divergent RMS controls')
    changed = any(arms[0][width]['cotangents_changed'] for width in ('hidden', 'head'))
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


def result(out, context, reference, expected, matrix_failures):
    if expected != RECEIPT or context.get('rms_diagnostic') is not True:
        raise ValueError('wrong RMS oracle or child context')
    ref = REFERENCE
    check = (reference, ref['source_sha'], ref['run_id'], ref['run_attempt'], ref['gpu'])
    if (artifact.verify_directory(*check) != expected
            or artifact.sha((reference / 'manifest.json').read_bytes()) != context['manifest']):
        raise ValueError('RMS training reference changed')
    arms = {}
    for name, counts in controls(out).items():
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
