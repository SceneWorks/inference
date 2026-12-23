"""Bounded diagnostic of the two image failures. No acceptance path or raw matrix publication."""
from __future__ import annotations

import hashlib
import math

from scripts.ci import glimmer_adapter_reference_artifact as adapter, glimmer_adapter_reference_formats as formats
from scripts.ci import glimmer_mlx_components as components, glimmer_quant_reference_artifact as artifact
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

POLICY = 'glimmer-adapter-native-mlx-nax-cv-validation-image-v1'
SCHEMA = 'glimmer-mlx-adapted-image-components-v1'
SOURCES = ('scripts/ci/glimmer_mlx_image.py', components.SCRIPT, components.shared.SCRIPT,
           'crates/llm/mlx-llm/src/models/llama/glimmer_components.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/image.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_draft_proof/body.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/packed.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof.rs')
ARMS = ('native', 'teacher')
POSITIONS = (150, 151, 158)
TAPS = ('tap1', 'tap13', 'tap25')
METRICS = {key: components.METRICS[key] for key in (
    'norm', 'q_rope', 'k_rope', 'attention', 'post_attn', 'residual', 'pre_ff', 'post_ff', 'tap')}


def inventory():
    sizes = {'runtime.json': 16384, 'tiny.projection.f32le': 2*96*4,
             'teacher.96.f32le': 2*96*4, 'teacher.6656.f32le': 2*6656*4}
    for arm in ARMS:
        sizes.update({f'tiny.{arm}.f32le': 4*256*4, f'{arm}/components.json': 65536,
                      f'{arm}/projection.f32le': 2*6656*4, f'{arm}/residuals.f32le': 4*6656*4})
        sizes.update({f'{arm}/{key}.f32le': 6*6656*4 for key in TAPS})
        sizes.update({f'{arm}/{pos}/'+adapter.witness_file(target, plane): math.prod(shape)*4
                      for pos in POSITIONS for target, planes in formats.witness_shapes().items()
                      for plane, shape in planes.items()})
    return sizes


def check_files(root):
    sizes = inventory()
    if linked(root) or not root.is_dir() or sum(sizes.values()) > 8*1024**2:
        raise ValueError('invalid image scratch root or bounds')
    folders = set(ARMS) | {f'{arm}/{pos}' for arm in ARMS for pos in POSITIONS}
    for path in root.rglob('*'):
        name = path.relative_to(root).as_posix()
        if linked(path):
            raise ValueError('linked image evidence')
        if name in folders and path.is_dir():
            folders.remove(name)
            continue
        size = sizes.pop(name, 0)
        if (not path.is_file() or path.stat().st_nlink != 1 or not 0 < path.stat().st_size <= size
                or (not name.endswith('.json') and path.stat().st_size != size)):
            raise ValueError('wrong image evidence extent or name')
    if sizes or folders:
        raise ValueError('missing image evidence')


def matrix(path, root, entry, shape):
    ref = root/entry['file']
    if (entry['shape'] != shape or entry['dtype'] != 'f32le' or artifact.file_digest(ref) != entry['sha256']
            or path.stat().st_size != math.prod(shape)*4 or ref.stat().st_size != path.stat().st_size):
        raise ValueError('wrong frozen image matrix')
    rows = []
    with ref.open('rb') as a, path.open('rb') as b:
        for _ in range(shape[0]):
            expected, observed = artifact.row(a, shape[1]), artifact.row(b, shape[1])
            errors = dict(zip(artifact.METRICS, artifact.distances(expected, observed)[0], strict=True))
            channel = max(range(shape[1]), key=lambda i: abs(expected[i]-observed[i]))
            rows.append(dict(errors=errors, channel=channel, expected=expected[channel], actual=observed[channel]))
    return dict(reference_sha256=entry['sha256'], sha256=artifact.file_digest(path), rows=rows, limits=entry['limits'])


def frozen(root, count):
    case, = [row for row in artifact.read_json(root/'manifest.json')['cases'] if row['name']=='image']
    if (len(case['input_ids']) != 159 or len(case['forced_ids']) != count or case['position_ids'] != list(range(159+count))
            or len(case['media']) != 1 or case['media'][0]['token_ranges'] != [[150, 152]]):
        raise ValueError('wrong frozen image geometry')
    return case


def compare(document, roots, scratch):
    check_files(scratch)
    tiny = roots['bf16_reference']/'tiny'
    teacher = roots['adapter_reference']
    small, image = frozen(tiny, 3), frozen(teacher, 5)
    for case, width in ((small, 96), (image, 6656)):
        if artifact.file_digest(scratch/f'teacher.{width}.f32le') != case['projection']['sha256']:
            raise ValueError('image swap differs from independent projected rows')
    result = {'tiny': {'projection': matrix(scratch/'tiny.projection.f32le', tiny, small['projection'], [2, 96])}}
    for name in ARMS:
        result['tiny'][name] = matrix(scratch/f'tiny.{name}.f32le', tiny, small['logits'], [4, 256])
        folder = scratch/name
        rows = {tap: matrix(folder/f'{tap}.f32le', teacher, image[tap], [6, 6656]) for tap in TAPS}
        rows['projection'] = matrix(folder/'projection.f32le', teacher, image['projection'], [2, 6656])
        rows['same_input'] = components.verify_trace(folder, 'tap25.f32le', ('image', 25, 158, 159), METRICS)
        channel = rows['tap25']['rows'][0]['channel']
        with (folder/components.ADDS).open('rb') as stream:
            rows['residual'] = {op: artifact.row(stream, 6656)[channel] for op in components.RESIDUALS}
        rows['peft'] = {}
        for pos in POSITIONS:
            witness = adapter.verify_witnesses(folder/str(pos), document['adapter'], formats.DATA/'peft'/'bf16')
            rows['peft'][str(pos)] = {target: dict(max_residual_error=row['max_residual_error'],
                                                 changed_outputs=row['changed_outputs'],
                                                 digest=hashlib.sha256(canonical(row['planes'])).hexdigest())
                                      for target, row in witness.items()}
        result[name] = rows
    if result['native']['projection']['sha256'] != result['teacher']['projection']['sha256']:
        raise ValueError('native vision results changed between fresh image arms')
    # The last prompt token is text. Its L0 adapter planes precede all attention,
    # so they must remain bit-identical when only the two earlier media rows change.
    for target in formats.witness_shapes():
        if '.layers.0.' in target and result['native']['peft']['158'][target] != result['teacher']['peft']['158'][target]:
            raise ValueError('non-media layer-zero adapter input changed during swap')
    if len(canonical(result)) > 128*1024:
        raise ValueError('unbounded image summary')
    return result
