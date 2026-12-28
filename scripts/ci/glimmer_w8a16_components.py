"""Manual W8A16 window diagnostic. Only bounded comparisons leave the guarded job."""
from __future__ import annotations

from array import array
import hashlib
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_nvfp4_components as metrics
from scripts.ci import glimmer_nvfp4_schedule as schedule
from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci import glimmer_w4a8_components as shared
from scripts.ci import glimmer_w8a16_blas as blas, glimmer_w8a16_workspace as workspace
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-w8a16-components-v3'
SCRIPT = 'scripts/ci/glimmer_w8a16_components.py'
SOURCES = (*shared.SOURCES, *workspace.SOURCES, SCRIPT, blas.SCRIPT, metrics.SCRIPT, 'scripts/ci/glimmer_nvfp4_schedule.py',
           'crates/layers/candle-layers/src/glimmer_q8.rs',
           'crates/layers/candle-layers/src/glimmer_q8/weight_only.rs',
           'crates/layers/candle-layers/src/attention.rs',
           'crates/llm/candle-llm/src/device.rs', 'crates/llm/candle-llm/src/models/glimmer_source.rs',
           'crates/llm/candle-llm/src/models/llama/glimmer_rms.rs',
           'crates/llm/candle-llm/src/primitives/attention.rs',
           'crates/llm/candle-llm/src/primitives/kv_cache.rs',
           'crates/llm/candle-llm/src/primitives/rope.rs',
           'crates/kernels/candle-quant-kernels/src/glimmer_rms.cu',
           *(f'crates/kernels/candle-quant-kernels/src/{name}.{kind}' for name in ('block_gemv', 'decode_attention') for kind in ('cu', 'rs')),
           'crates/llm/candle-llm/src/models/llama/glimmer_sigmoid.rs',
           'crates/media/candle-gen/vendor/candle-core/src/cuda_backend/mod.rs',
           'crates/media/candle-gen/vendor/candle-core/src/cuda_backend/device.rs',
           'crates/media/candle-gen/vendor/candle-core/src/cuda_backend/proof_pool.rs',
           'crates/media/candle-gen/vendor/candle-nn/src/linear.rs',
           'crates/media/candle-gen/vendor/candle-core/src/quantized/cuda.rs',
           'crates/media/candle-gen/vendor/candle-kernels/src/quantized.cu')
POLICY = 'glimmer-w8a16-components-gpu1-v3'
POLICIES = {POLICY: shared.POLICIES['glimmer-w4a8-components-gpu1-v1']}
CHUNKS = [256] * 9 + [57] + [1] * 6
ROWS, PREDICTORS = sum(CHUNKS), 7
LAYERS = (0, 1)
TEXT_LAYERS, HIDDEN, MLP, VOCAB = 52, 6656, 19968, 202048
WIDTHS = metrics.WIDTHS
PACKED = ('mlp_gate', 'up')
TILES = [1024] * 19 + [512]
CAPTURE = [CHUNKS[0], *CHUNKS[9:]]
DIRECT = sum(CAPTURE)
MAX_SCRATCH = 1536 << 20

# Source, exact reference coordinates and all 104 captured raw file hashes
# from the diagnostic-only GPU1 run 51322152381/1 (artifact 17661721640).
BASELINE = '11f59063a1c19841ea31ecbf359cb47937a811b19dc4e093bc23820d18d7d7cb'
REFERENCES = {
    'bf16_reference': dict(source_sha='b8025f7f5ead38930859bd1f0ae575ce833af110', run_id=51218531251,
                           run_attempt=1, artifact_id=17614912489,
                           artifact_sha256='514acfe85f7710fb7de0cff2d810ecc099db6842194e04c2994722734c5ecfe5'),
    'quant_reference': dict(source_sha='5f0d71480ea49515ab3dafd0852c673e16a7c143', run_id=51310186123,
                            run_attempt=1, artifact_id=17653910369,
                            artifact_sha256='64a29cc9e190ed53ab9f46311fc8346158306ec664616af79fcb28643cde87b1'),
}


def baseline(hashes):
    raw = {name: digest for name, digest in hashes.items() if name.startswith('window.current/')}
    if hashlib.sha256(canonical(raw)).hexdigest() != BASELINE:
        raise ValueError('native W8A16 stock trace differs from GPU1 baseline')


def validate_request(request):
    if (request['policy'] != POLICY or request['backend'] != 'candle-cuda'
            or request['build'] != 'candle_q8' or request['mode'] != 'w8a16-bf16kv'
            or request['layer_residency'] != 'resident' or request['offload_policy'] != 'resident'):
        raise ValueError('W8A16 components require resident Candle Q8 and registered GPU1')
    if any(request.get(key) != value for key, value in REFERENCES.items()):
        raise ValueError('wrong GPU1 W8A16 reference coordinate')
    inventory()


def case():
    value, = [row for row in artifact.cases() if row['name'] == 'window']
    if (len(value['input_ids']) != ROWS - PREDICTORS + 1 or len(value['forced_ids']) != PREDICTORS - 1
            or value['media'] or value['position_ids'] != list(range(ROWS))):
        raise ValueError('unexpected frozen window request')
    return value


def inventory():
    files = {'chunks.u32le': 4 * TEXT_LAYERS * len(CHUNKS), 'logits.f32le': 4 * VOCAB * PREDICTORS}
    files.update({f'predictor.{i}': 2 * HIDDEN * PREDICTORS for i in range(TEXT_LAYERS)})
    files.update({f'{i}.{key}': 2 * ROWS * width for i in LAYERS for key, width in WIDTHS.items()})
    for name in PACKED:
        files.update({name + '.sha256': 32 * len(TILES), name + '.tiles': 4 * MLP * DIRECT,
                      name + '.gemv': 4 * MLP * (PREDICTORS - 1)})
    if sum(files.values()) + sum(workspace.inventory().values()) + 3 * 1024 + 16384 > MAX_SCRATCH:
        raise ValueError('W8A16 component scratch exceeds the fixed diagnostic cap')
    return files


def verify_scratch(root):
    runtime, rows = root / 'runtime.json', root / 'window.current'
    files = inventory()
    if (linked(root) or linked(runtime) or linked(rows) or not runtime.is_file() or not rows.is_dir()
            or runtime.stat().st_nlink != 1 or not 0 < runtime.stat().st_size <= 16384
            or {p.name for p in rows.iterdir()} != set(files)):
        raise ValueError('wrong W8A16 scratch inventory')
    for name, size in files.items():
        path = rows / name
        if linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size != size:
            raise ValueError('linked or wrong-sized W8A16 component')
    if (rows / 'chunks.u32le').read_bytes() != struct.pack(f'<{len(CHUNKS)}I', *CHUNKS) * TEXT_LAYERS:
        raise ValueError('wrong W8A16 decoder chunk schedule')
    return [runtime, *(rows / name for name in files), *workspace.verify_root(root)]


def scratch_hashes(root):
    hashes = {p.relative_to(root).as_posix(): artifact.file_digest(p) for p in verify_scratch(root)}
    workspace.verify_baseline(hashes)
    return hashes


def handle(root):
    states = [artifact.read_json(root / f'{case}.handle.json') for case in workspace.CASES]
    for state in states:
        workspace.verify_handle(state)
        if state != states[0]:
            raise ValueError('workspace changes across cases')
    return states[0]


def widened(raw):
    # The stored BF16 bits are the high half of the exact FP32LE widening.
    data = bytearray(len(raw) * 2)
    data[2::4], data[3::4] = raw[::2], raw[1::2]
    return data


def bf16_hashes(path, width):
    # Bound the verifier independently of the number of captured tokens.
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2 << 20), b''):
            digest.update(widened(block))
        stream.seek(-PREDICTORS * width * 2, 2)
        return digest.hexdigest(), hashlib.sha256(widened(stream.read())).hexdigest()


def round_bf16(raw):
    # Native GEMV and the tiled comparison both round to nearest, ties to
    # even. An exact widened result has its low sixteen bits cleared.
    words = array('I', raw)
    if sys.byteorder != 'little':
        words.byteswap()
    result = array('I', ((v + 0x7fff + ((v >> 16) & 1)) & 0xffff0000 for v in words))
    if sys.byteorder != 'little':
        result.byteswap()
    return result.tobytes()


def packed_hashes(folder, name):
    # Stream at most one launch. Native tiles are contiguous within an
    # output-column slice, while report hashes use row-major FP32LE.
    hashes = {arm: (hashlib.sha256(), hashlib.sha256())
              for arm in ('native', 'tiled', 'rounded_native', 'rounded_tiled')}
    pitch = MLP * 4
    with ((folder / f'{name}.tiles').open('rb') as tiles,
          (folder / f'{name}.gemv').open('rb') as gemv,
          (folder / f'0.{name}').open('rb') as bf16):
        for i, n in enumerate(CAPTURE):
            tiled = bytearray(n * pitch)
            col = 0
            for width in TILES:
                size = width * 4
                for row in range(n):
                    start = row * pitch + col
                    tiled[start:start + size] = tiles.read(size)
                col += size
            # The last prefill row and all forced steps are predictors.
            start = 0 if i == 0 else (ROWS - sum(CAPTURE[i:]))
            tail = min(n, max(0, ROWS - PREDICTORS - start)) * pitch
            native = gemv.read(pitch) if n == 1 else tiled
            rounded = round_bf16(native)
            bf16.seek(start * MLP * 2)
            if rounded != widened(bf16.read(n * MLP * 2)):
                raise ValueError('native W8A16 FP32 capture does not round to the actual BF16 rows')
            for arm, block in [('native', native), ('tiled', tiled), ('rounded_native', rounded),
                               ('rounded_tiled', round_bf16(tiled) if n == 1 else rounded)]:
                hashes[arm][0].update(block)
                hashes[arm][1].update(memoryview(block)[tail:])
    return {arm: (a.hexdigest(), b.hexdigest()) for arm, (a, b) in hashes.items()}


def verify_side(value, side, hashes):
    if (value[f'{side}_sha256'], value[f'{side}_predictor_sha256']) != hashes:
        raise ValueError('substituted W8A16 operand or predictor digest')


def blas_settings():
    return {name: {label: list(setting) for label, setting in blas.settings(packed).items()}
            for name, packed in (('bf16', False), ('fp32', True))}


def verify_blas(report):
    replay = report['blas']
    if (not isinstance(replay, dict) or set(replay) != {'version', 'settings', 'results'}
            or type(replay['version']) != int or replay['version'] <= 0
            or replay['settings'] != blas_settings() or set(replay['results']) != set(shared.PROJECTIONS)):
        raise ValueError('wrong cuBLAS control settings')
    layer = report['layers']['0']
    for key, rows in replay['results'].items():
        if key in PACKED:
            pack = report['packed'][key]
            if set(rows) != {'fp32', 'bf16'}:
                raise ValueError('wrong W8A16 control planes')
            blas.verify_controls(rows['fp32'], blas.settings(True), (DIRECT, MLP), PREDICTORS,
                                 pack['tiled_vs_chunked'], pack['chunked'], pack['full'])
            # The packed captures cover only two prefill chunks plus the
            # six singletons. Bind the predictor tail to the complete replay.
            start = rows['bf16'].get('strided', {})
            if not {'matched', 'full'} <= start.keys():
                raise ValueError('missing rounded cuBLAS controls')
            blas.verify_controls(rows['bf16'], blas.settings(True), (DIRECT, MLP), PREDICTORS,
                                 pack['rounded'], start['matched'], start['full'], initial_side='expected')
            for label, group in [('matched', 'same_input_chunked'), ('full', 'same_input')]:
                if start[label]['expected_predictor_sha256'] != layer[group][key]['expected_predictor_sha256']:
                    raise ValueError('substituted rounded cuBLAS predictors')
        else:
            if set(rows) != {'bf16'}:
                raise ValueError('wrong BF16 control planes')
            blas.verify_controls(rows['bf16'], blas.settings(False), (ROWS, WIDTHS[key]), PREDICTORS,
                                 layer['observed'][key], layer['same_input_chunked'][key], layer['same_input'][key])


def verify_report(plan, report, plan_sha, quant_root, scratch):
    validate_request(plan['request'])
    fields = {'schema', 'accepted', 'plan_sha256', 'device_uuid', 'torch', 'peak_allocated_bytes',
              'peak_reserved_bytes', 'case_sha256', 'quant_reference_receipt_sha256', 'producer',
              'scratch', 'chunks', 'predictors', 'logits', 'layers', 'packed', 'blas', 'handle', 'workspace'}
    if (not isinstance(report, dict) or set(report) != fields or len(canonical(report)) > metrics.MAX_REPORT
            or report['schema'] != SCHEMA or report['accepted'] is not False or report['plan_sha256'] != plan_sha
            or report['device_uuid'] != plan['policy']['cudaDeviceUuid'] or report['torch'] != '2.11.0+cu130'
            or any(type(report[k]) is not int for k in ('peak_allocated_bytes', 'peak_reserved_bytes'))
            or not 0 < report['peak_allocated_bytes'] <= report['peak_reserved_bytes'] <= plan['policy']['childGpuCapBytes']
            or report['case_sha256'] != hashlib.sha256(canonical(case())).hexdigest()
            or report['quant_reference_receipt_sha256'] != artifact.file_digest(quant_root / 'receipt.json')
            or report['producer'] != artifact.read_json(quant_root / 'manifest.json')['q8_producer_identity']
            or canonical(report['handle']) != canonical(handle(scratch))
            or report['scratch'] != scratch_hashes(scratch) or report['chunks'] != CHUNKS
            or set(report['predictors']) != {str(i) for i in range(TEXT_LAYERS)}
            or set(report['layers']) != {str(i) for i in LAYERS} or set(report['packed']) != set(PACKED)):
        raise ValueError('wrong W8A16 diagnostic identity or inventory')
    baseline(report['scratch'])
    folder = scratch / 'window.current'
    for i, value in report['predictors'].items():
        metrics.verify_metrics(value, PREDICTORS, HIDDEN, PREDICTORS)
        verify_side(value, 'actual', bf16_hashes(folder / f'predictor.{i}', HIDDEN))
    metrics.verify_metrics(report['logits'], PREDICTORS, VOCAB, PREDICTORS)
    if report['logits']['actual_sha256'] != artifact.file_digest(folder / 'logits.f32le'):
        raise ValueError('substituted native logits')
    for key in metrics.SEALED:
        value = report['logits'] if key == 'logits' else report['predictors'][key[3:]]
        if value['expected_sha256'] != artifact.file_digest(quant_root / f'window.{key}.primary.f32le'):
            raise ValueError('instrumented W8A16 teacher differs from sealed primary')
    for i, layer in report['layers'].items():
        if set(layer) != {'observed', 'same_input', 'same_input_chunked', 'chunk_effect'}:
            raise ValueError('missing W8A16 operator controls')
        for group, items in layer.items():
            if set(items) != (set(WIDTHS) if group == 'observed' else set(WIDTHS) - {'input'}):
                raise ValueError('incomplete W8A16 operands')
            for key, value in items.items():
                metrics.verify_metrics(value, ROWS, WIDTHS[key], PREDICTORS)
                if group == 'observed':
                    verify_side(value, 'actual', bf16_hashes(folder / f'{i}.{key}', WIDTHS[key]))
                if group == 'same_input' and not metrics.same_native(value, layer['observed'][key]):
                    raise ValueError('W8A16 local comparison substituted native input')
        for key, effect in layer['chunk_effect'].items():
            metrics.verify_chunk_effect(layer['same_input'][key], layer['same_input_chunked'][key], effect)
        if any(layer['observed']['tap'][side + '_predictor_sha256'] != report['predictors'][i][side + '_sha256']
               for side in ('actual', 'expected')):
            raise ValueError('W8A16 layer and predictor rows differ')
    for name, pack in report['packed'].items():
        if (set(pack) != {'tiles', 'full', 'chunked', 'effect', 'gemv_vs_tiled', 'tiled_vs_chunked', 'rounded'}
                or pack['tiles'] != (folder / f'{name}.sha256').read_bytes().hex()):
            raise ValueError('wrong W8A16 native scale and code witness')
        for key in ('full', 'chunked', 'effect', 'gemv_vs_tiled', 'tiled_vs_chunked'):
            metrics.verify_metrics(pack[key], DIRECT, MLP, PREDICTORS)
        metrics.verify_chunk_effect(pack['full'], pack['chunked'], pack['effect'])
        metrics.verify_chunk_effect(pack['chunked'], pack['gemv_vs_tiled'], pack['tiled_vs_chunked'])
        metrics.verify_metrics(pack['rounded'], DIRECT, MLP, PREDICTORS)
        hashes = packed_hashes(folder, name)
        verify_side(pack['full'], 'actual', hashes['native'])
        verify_side(pack['gemv_vs_tiled'], 'expected', hashes['tiled'])
        verify_side(pack['rounded'], 'actual', hashes['rounded_native'])
        verify_side(pack['rounded'], 'expected', hashes['rounded_tiled'])
        if (pack['rounded']['actual_predictor_sha256']
                != report['layers']['0']['observed'][name]['actual_predictor_sha256']):
            raise ValueError('substituted rounded W8A16 predictor')
        for key in ('gemv_vs_tiled', 'rounded'):
            if (pack[key]['predictor_errors'][0] != 0
                    or sum(pack[key]['predictor_errors']) != pack[key]['mismatched_values']):
                raise ValueError('singleton replay changed W8A16 prefill rows')
    verify_blas(report)
    workspace.verify_projections(scratch, report['workspace'], widened, round_bf16)


def projection(q, ref, folder, name, actual, full, chunked, owned, native):
    """Replay the captured FP32 tiles and the independent full and chunked geometries."""
    torch = q.torch
    prefix = 'model.language_model.layers.0.' + shared.PROJECTIONS[name][0]
    raw = ref.weight(prefix + '.weight')
    inputs = actual['pre_ff'].float()
    def selected(x):
        return torch.cat((x[:CHUNKS[0]], x[sum(CHUNKS[:9]):]))

    source = bytearray()
    teacher = torch.empty((DIRECT, MLP), dtype=torch.float32, device=q.DEVICE)
    blocked = torch.empty_like(teacher)
    controls = {label: torch.empty_like(teacher) for label in blas.settings(True)}
    first = 0
    for width in TILES:
        rows = slice(first, first + width)
        # SHA covers every interleaved little-endian FP16 scale and signed
        # code byte from the original and the corresponding CUDA QTensor.
        source.extend(hashlib.sha256(raw[rows].contiguous().cpu().numpy().tobytes()).digest())
        weight = ref.matrix(prefix, rows)
        teacher[:, rows] = selected(q.F.linear(inputs, weight))
        blocked[:, rows] = selected(torch.cat([q.F.linear(part, weight) for part in inputs.split(CHUNKS)]))
        for label, values in blas.project(q, owned, inputs, weight, CHUNKS, True).items():
            controls[label][:, rows] = selected(values)
        first += width
    if source != (folder / f'{name}.sha256').read_bytes():
        raise ValueError('resident Q8_0 tiles differ from sealed FP16 scales or signed codes')
    tiles = metrics.read_tensor(q, folder / f'{name}.tiles', torch.float32, 1).flatten()
    tiled = torch.cat([torch.cat([tile.view(n, -1) for tile in part.split([n * w for w in TILES])], dim=1)
                       for n, part in zip(CAPTURE, tiles.split([m * MLP for m in CAPTURE]), strict=True)])
    gemv = metrics.read_tensor(q, folder / f'{name}.gemv', torch.float32, MLP)
    original = torch.cat((tiled[:1 - PREDICTORS], gemv))
    direct = metrics.read_tensor(q, folder.parent / f'stock.{name}.f32', torch.float32, MLP)
    if not torch.equal(direct.view(torch.int32), original[workspace.TAIL].view(torch.int32)):
        raise ValueError('stock FP32 workspace replay differs from actual native prefill')
    for before, after in ((original, actual), (teacher, full), (blocked, chunked)):
        if not torch.equal(before.bfloat16().view(torch.int16), selected(after[name]).view(torch.int16)):
            raise ValueError('W8A16 pre-cast witness differs from observed BF16 result')

    def compare(a, b):
        return metrics.compare(torch, a, b, DIRECT, MLP, PREDICTORS)

    native[name + '.f32'] = workspace.compare(q, folder.parent, name + '.f32', teacher, blocked)
    result = dict(fp32=blas.comparisons(torch, tiled, blocked, teacher, controls, PREDICTORS),
                  bf16=blas.comparisons(torch, tiled.bfloat16(), blocked.bfloat16(), teacher.bfloat16(),
                                        {k: v.bfloat16() for k, v in controls.items()}, PREDICTORS))
    return result, dict(tiles=source.hex(), full=compare(original, teacher), chunked=compare(original, blocked),
                        effect=compare(blocked, teacher), gemv_vs_tiled=compare(original, tiled),
                        tiled_vs_chunked=compare(tiled, blocked),
                        rounded=compare(original.bfloat16(), tiled.bfloat16()))


def main(plan_path, snapshot, quant_root, scratch, report_path):
    plan, plan_sha, q, uuid, checkpoint = shared.guarded_reference(
        plan_path, snapshot, scratch, POLICIES, validate_request, verify_scratch, min_cuda_cap=(8, 0))
    torch = q.torch
    cfg, weights, scalars, _, producer = checkpoint
    ref = q.QuantReference(cfg, weights, torch.bfloat16, 'candle_q8', 'w8a16-bf16kv', scalars)
    folder, frozen = scratch / 'window.current', case()
    hashes = scratch_hashes(scratch)
    baseline(hashes)
    with torch.inference_mode():
        teacher, predictors, result = shared.capture_teacher(q, ref, frozen, LAYERS)
        if any(result[key].tobytes() != (quant_root / f'window.{key}.primary.f32le').read_bytes()
               for key in metrics.SEALED):
            raise ValueError('W8A16 teacher failed sealed primary replay')
        compared = {str(i): metrics.compare(torch, metrics.read_tensor(q, folder / f'predictor.{i}',
                        torch.bfloat16, HIDDEN), expected, PREDICTORS, HIDDEN, PREDICTORS)
                    for i, expected in predictors.items()}
        logits = metrics.compare(torch, metrics.read_tensor(q, folder / 'logits.f32le', torch.float32, VOCAB),
                                 torch.from_numpy(result['logits']).to(q.DEVICE), PREDICTORS, VOCAB, PREDICTORS)
        layers, packed, native = {}, {}, {}
        for i, expected in teacher.items():
            actual = {k: metrics.read_tensor(q, folder / f'{i}.{k}', torch.bfloat16, width)
                      for k, width in WIDTHS.items()}
            full = shared.replay(q, ref, actual, frozen, i, w4a8=False)
            with schedule.chunked_reference(q, CHUNKS, PREDICTORS, static_attention=True):
                chunked = shared.replay(q, ref, actual, frozen, i, w4a8=False)
            layers[str(i)] = {
                group: {key: metrics.compare(torch, inputs[key], target, ROWS, WIDTHS[key], PREDICTORS)
                        for key, target in rows.items()}
                for group, inputs, rows in [('observed', actual, expected), ('same_input', actual, full),
                                            ('same_input_chunked', actual, chunked), ('chunk_effect', chunked, full)]}
            if i == 0:
                with blas.handles(q) as (owned, version):
                    results = {}
                    for name, (suffix, source) in shared.PROJECTIONS.items():
                        native[name + '.bf16'] = workspace.compare(q, scratch, name + '.bf16',
                                                                     full[name], chunked[name])
                        if name in PACKED:
                            results[name], packed[name] = projection(q, ref, folder, name, actual, full, chunked, owned, native)
                        else:
                            weight = ref.weight(f'model.language_model.layers.0.{suffix}.weight')
                            fixed = actual[source].reshape(ROWS, -1).contiguous()
                            outputs = blas.project(q, owned, fixed, weight, CHUNKS, False)
                            results[name] = dict(bf16=blas.comparisons(torch, actual[name], chunked[name], full[name],
                                                                      outputs, PREDICTORS))
                            del outputs
            del actual, full, chunked
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, device_uuid=uuid,
                  torch=str(torch.__version__), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  case_sha256=hashlib.sha256(canonical(frozen)).hexdigest(),
                  quant_reference_receipt_sha256=artifact.file_digest(quant_root / 'receipt.json'),
                  producer=producer, scratch=hashes, chunks=CHUNKS, layers=layers,
                  blas=dict(version=version, settings=blas_settings(), results=results),
                  predictors=compared, packed=packed, logits=logits, handle=handle(scratch), workspace=native)
    verify_report(plan, report, plan_sha, quant_root, scratch)
    report_path.write_bytes(canonical(report))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
